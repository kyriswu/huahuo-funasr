from collections import Counter
from contextlib import nullcontext
import copy
import logging
import time

import numpy as np

from app.audio import AudioClip, AudioError, SAMPLE_RATE
from app.checkpoints import mapped_checkpoints
from app.model_files import verify_models
from app.noise_review import load_noise_reviewer
from app.settings import Settings
from app.transcript import transcript_parts
from app.voiceprints import match_voiceprint, normalize

logger = logging.getLogger(__name__)


class SpeechEngine:
    noise_reviewer = None

    def __init__(self, settings: Settings, *, verified_models: tuple[dict, str] | None = None):
        # Keep model imports in initialization so API tests need no model dependencies.
        import torch
        from funasr import AutoModel

        self.settings = settings
        self.torch = torch
        if settings.device.startswith("cuda"):
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA is unavailable. Attach an NVIDIA GPU or run the CPU image.")
            device = torch.device(settings.device)
            torch.cuda.set_device(device)
            # Check kernel execution as well as driver/device visibility.
            torch.ones(1, device=device).sum().item()
            logger.info("Using GPU: %s; torch=%s CUDA=%s", torch.cuda.get_device_name(device), torch.__version__, torch.version.cuda)
        # An engine pool can share verification for the same model paths.
        if verified_models is None:
            verified_models = verify_models(settings.model_root, settings.model_lock)
        self.lock, self.model_id = verified_models
        # Silero's package initializer changes PyTorch's thread count.
        # Load it before applying the engine's configured thread budget.
        if settings.noise_review:
            self.noise_reviewer = load_noise_reviewer()
        self._apply_cpu_threads()
        checkpoint_loading = mapped_checkpoints(settings.model_root) if settings.model_checkpoint_mmap else nullcontext()
        with checkpoint_loading:
            self.pipeline = AutoModel(
                model=str(settings.model_root / "asr"),
                # A shared RNG makes Nano's dither depend on concurrent requests and model loads.
                frontend_conf={"dither": 0.0} if settings.device.startswith("cuda") else {},
                vad_model=str(settings.model_root / "vad"),
                spk_model=str(settings.model_root / "speaker"),
                spk_kwargs={"cb_kwargs": {"merge_thr": settings.speaker_merge_threshold}},
                vad_kwargs={"max_single_segment_time": min(30, settings.batch_size_s) * 1000},
                device=settings.device, ncpu=settings.cpu_threads,
                max_num_spks=settings.max_speakers,
                disable_update=True,
                trust_remote_code=False, disable_pbar=True, disable_log=True,
            )
        if any(getattr(self.pipeline.model, name, None) is None for name in ("ctc", "ctc_decoder", "ctc_tokenizer")):
            raise RuntimeError("Nano CTC timing components are required")
        for name in ("kwargs", "vad_kwargs", "spk_kwargs"):
            actual = getattr(self.pipeline, name)["device"]
            if settings.device.startswith("cuda") and not actual.startswith("cuda"):
                raise RuntimeError(f"{name} unexpectedly loaded on {actual}")
        logger.info("CAM++ cluster merge threshold %.5f", self.pipeline.cb_model.model_config["merge_thr"])
        logger.info("Configured %d CPU inference threads for %s", settings.cpu_threads, settings.device)
        logger.info("Nano, VAD and speaker models loaded from verified local files")

    def _apply_cpu_threads(self):
        if self.torch.get_num_threads() != self.settings.cpu_threads:
            self.torch.set_num_threads(self.settings.cpu_threads)

    def _speech_intervals(self, clip: AudioClip):
        vad = self.pipeline.inference(
            clip.samples, model=self.pipeline.vad_model,
            kwargs=copy.deepcopy(self.pipeline.vad_kwargs),
            fs=SAMPLE_RATE, is_final=True,
        )
        limit = round(clip.duration_seconds * 1000)
        for left, right in vad[0].get("value", []) if vad else []:
            start, end = max(0, int(left)), min(limit, int(right))
            if start < end:
                yield start, end, clip.samples[start * SAMPLE_RATE // 1000:end * SAMPLE_RATE // 1000]

    def embedding(self, clip: AudioClip) -> tuple[np.ndarray, float]:
        """Remove silence and average short CAM++ windows from single-speaker audio."""
        with self.torch.inference_mode():
            parts = [samples for _, _, samples in self._speech_intervals(clip)]
            speech_seconds = sum(part.size for part in parts) / SAMPLE_RATE
            if speech_seconds < self.settings.min_voice_seconds:
                raise AudioError(f"Need at least {self.settings.min_voice_seconds:g} seconds of detected speech from one speaker")
            speech = np.concatenate(parts)
            # 3-second windows prevent long enrollment clips from consuming unbounded GPU memory.
            window = SAMPLE_RATE * 3
            vectors, weights = [], []
            for offset in range(0, speech.size, window):
                samples = speech[offset:offset + window]
                if samples.size < SAMPLE_RATE:
                    continue
                result = self.pipeline.inference(
                    samples, model=self.pipeline.spk_model,
                    kwargs=copy.deepcopy(self.pipeline.spk_kwargs), fs=SAMPLE_RATE,
                )
                vector = result[0]["spk_embedding"].detach().cpu().numpy().reshape(-1)
                vectors.append(vector)
                weights.append(samples.size)
            return normalize(np.average(vectors, axis=0, weights=weights)), speech_seconds

    def _recognize(self, samples):
        pipe = self.pipeline
        results = pipe.inference(
            self.torch.from_numpy(samples), model=pipe.model, kwargs=dict(pipe.kwargs),
            fs=SAMPLE_RATE, batch_size=1, language="zh", itn=True,
            output_timestamp=True, output_ctc_timestamps=False, llm_kwargs={"do_sample": False},
        )
        if len(results) != 1:
            raise RuntimeError("Expected one Nano result per speech interval")
        raw = results[0]
        return {"text": raw["text"], "timestamps": raw.get("timestamps"),
                "timestamp_alignment_failure": raw.get("timestamp_alignment_failure"),
                "ctc_text": raw.get("ctc_text")}

    def _infer(self, clip, speaker_count, return_centers):
        # AutoModel.generate merges Nano's relative CTC times across VAD cuts
        # and collapses speaker changes inside a cut. Keep both timelines here.
        from funasr.models.campplus.utils import postprocess, sv_chunk

        pipe = self.pipeline
        chunks, window_times, embeddings = [], [], []
        for start, end, samples in self._speech_intervals(clip):
            chunks.append((start, end, self._recognize(samples)))
            windows = sv_chunk([[start / 1000, end / 1000, samples]])
            items = pipe.inference(
                [window[2] for window in windows], model=pipe.spk_model,
                kwargs=dict(pipe.spk_kwargs), fs=SAMPLE_RATE,
            )
            window_times.extend(w[:2] for w in windows)
            embeddings.extend(item["spk_embedding"].detach().cpu() for item in items)

        if not window_times:
            return chunks, [], None
        vectors = self.torch.cat(embeddings, dim=0)
        if len(vectors) != len(window_times):
            raise RuntimeError("Missing CAM++ embeddings")
        labels = pipe.cb_model(vectors, oracle_num=speaker_count)
        output = postprocess(window_times, None, labels, vectors.numpy(), return_spk_center=return_centers)
        turns, centers = output if return_centers else (output, None)
        return chunks, turns, centers

    def transcribe(self, clip: AudioClip, speaker_count: int | None, records: list[dict] | None, threshold: float,
                   *, include_token_timestamps: bool = True) -> dict:
        started = time.perf_counter()
        if self.noise_reviewer is not None:
            self._apply_cpu_threads()
        with self.torch.inference_mode():
            chunks, turns, centers = self._infer(clip, speaker_count, records is not None)
            if self.noise_reviewer is not None:
                # Speaker clustering can change the inference thread's OpenMP setting.
                self._apply_cpu_threads()
                first_pass_s = time.perf_counter() - started
                chunks = self.noise_reviewer.review(chunks, clip, first_pass_s=first_pass_s)
        alignment_failures = Counter()
        text, parts = transcript_parts(chunks, turns, self.pipeline.model.ctc_tokenizer, alignment_failures)
        if alignment_failures:
            model = self.lock["models"]["asr"]
            missing_ms = sum(part.end - part.start for part in parts if part.interval is not None)
            logger.warning("Nano CTC fallback model=%s revision=%s missing=%d intervals=%d missing_ms=%d audio_ms=%d reasons=%s",
                           model["repo"], model["revision"], sum(alignment_failures.values()), len(chunks),
                           missing_ms, round(clip.duration_seconds * 1000), dict(alignment_failures))
        speaker_ids = sorted({part.speaker for part in parts if part.speaker is not None})
        speakers = []
        for index in speaker_ids:
            speaker = {"speaker_id": f"speaker_{index}"}
            if records is not None:
                if centers is None or index < 0 or index >= len(centers):
                    raise RuntimeError("FunASR returned speaker labels without matching embeddings")
                speaker["voiceprint"] = match_voiceprint(centers[index], records, threshold)
            speakers.append(speaker)
        segments = [{
            "start_ms": int(part.start), "end_ms": int(part.end),
            "text": part.text,
            "speaker_id": f"speaker_{part.speaker}" if part.speaker is not None else None,
        } for part in parts]
        result = {
            "text": text, "language": "zh",
            "duration_seconds": round(clip.duration_seconds, 3),
            "segments": segments, "speakers": speakers,
        }
        if include_token_timestamps:
            for segment, part in zip(segments, parts):
                segment["timestamps_ms"] = part.stamps
            result["timestamps_ms"] = [stamp for part in parts for stamp in part.stamps]
        result["processing_seconds"] = round(time.perf_counter() - started, 3)
        return result
