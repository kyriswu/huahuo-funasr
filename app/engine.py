from contextlib import nullcontext
import copy
import logging
import time

import numpy as np

from app.audio import AudioClip, AudioError, SAMPLE_RATE
from app.checkpoints import mapped_checkpoints
from app.model_files import verify_models
from app.settings import Settings
from app.transcript import transcript_parts
from app.voiceprints import match_voiceprint, normalize

logger = logging.getLogger(__name__)


class SpeechEngine:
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
        if torch.get_num_threads() != settings.cpu_threads:
            torch.set_num_threads(settings.cpu_threads)
        checkpoint_loading = mapped_checkpoints(settings.model_root) if settings.model_checkpoint_mmap else nullcontext()
        with checkpoint_loading:
            self.pipeline = AutoModel(
                model=str(settings.model_root / "asr"),
                vad_model=str(settings.model_root / "vad"),
                punc_model=str(settings.model_root / "punc"),
                spk_model=str(settings.model_root / "speaker"),
                vad_kwargs={"max_single_segment_time": 30000},
                device=settings.device, ncpu=settings.cpu_threads,
                max_num_spks=settings.max_speakers,
                spk_mode="punc_segment", disable_update=True,
                trust_remote_code=False, disable_pbar=True, disable_log=True,
            )
        for name in ("kwargs", "vad_kwargs", "punc_kwargs", "spk_kwargs"):
            actual = getattr(self.pipeline, name)["device"]
            if settings.device.startswith("cuda") and not actual.startswith("cuda"):
                raise RuntimeError(f"{name} unexpectedly loaded on {actual}")
        logger.info("Configured %d CPU inference threads for %s", settings.cpu_threads, settings.device)
        logger.info("ASR, VAD, punctuation and speaker models loaded from verified local files")

    def embedding(self, clip: AudioClip) -> tuple[np.ndarray, float]:
        """Remove silence and average short CAM++ windows from single-speaker audio."""
        with self.torch.inference_mode():
            vad = self.pipeline.inference(
                clip.samples, model=self.pipeline.vad_model,
                kwargs=copy.deepcopy(self.pipeline.vad_kwargs),
                fs=SAMPLE_RATE, is_final=True,
            )
            intervals = vad[0].get("value", []) if vad else []
            parts = []
            for start, end in intervals:
                left = max(0, int(start * SAMPLE_RATE / 1000))
                right = min(clip.samples.size, int(end * SAMPLE_RATE / 1000))
                if right > left:
                    parts.append(clip.samples[left:right])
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

    def transcribe(self, clip: AudioClip, speaker_count: int | None, records: list[dict] | None, threshold: float) -> dict:
        started = time.perf_counter()
        # Supply all request-specific options on every call; never reuse an earlier speaker count.
        with self.torch.inference_mode():
            results = self.pipeline.generate(
                input=clip.samples, fs=SAMPLE_RATE,
                batch_size_s=self.settings.batch_size_s,
                preset_spk_num=speaker_count,
                return_spk_res=True, return_spk_center=records is not None,
                sentence_timestamp=True, output_timestamp=True, language="zh", use_itn=True,
                return_raw_text=True,
            )
        raw = results[0] if results else {}
        centers = raw.get("spk_embedding_center")
        text, parts = transcript_parts(raw)
        speaker_ids = sorted({int(part.speaker) for part in parts if part.speaker is not None})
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
            "speaker_id": f"speaker_{int(part.speaker)}" if part.speaker is not None else None,
            "timestamps_ms": [[int(a), int(b)] for a, b in part.stamps],
        } for part in parts]
        elapsed = time.perf_counter() - started
        return {
            "text": text, "language": "zh",
            "duration_seconds": round(clip.duration_seconds, 3),
            "processing_seconds": round(elapsed, 3),
            "timestamps_ms": [[int(a), int(b)] for a, b in raw.get("timestamp", [])],
            "segments": segments, "speakers": speakers,
        }
