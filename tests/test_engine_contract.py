from contextlib import nullcontext
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from app.audio import AudioClip
from app.engine import SpeechEngine
from app.settings import Settings


def test_sdk_request_options_reset_and_center_label_alignment(vector):
    calls = []
    raw = {"text": "你好。", "timestamps": [
        {"token": token, "start_time": a, "end_time": b}
        for token, a, b in [("你", .01, .1), ("好", .1, .2), ("。", .2, .24)]
    ]}

    def infer(clip, speaker_count, return_centers):
        calls.append((speaker_count, return_centers))
        return [(0, 1000, raw)], [[0, 1, 1]], np.stack([np.roll(vector, 1), vector])

    engine = SpeechEngine.__new__(SpeechEngine)
    engine.settings = Settings()
    engine.torch = SimpleNamespace(inference_mode=nullcontext)
    engine.pipeline = SimpleNamespace(model=SimpleNamespace(ctc_tokenizer=None))
    engine._infer = infer
    clip = AudioClip(np.zeros(16000, dtype=np.float32))
    record = {"speaker_id": "alice", "name": "Alice", "embedding": vector}
    first = engine.transcribe(clip, 2, [record], 0.5)
    engine.transcribe(clip, None, None, 0.5)
    assert calls == [(2, True), (None, False)]
    assert first["text"] == "你好。"
    assert first["timestamps_ms"] == [[10, 100], [100, 200], [200, 240]]
    assert first["segments"][0]["text"] == "你好。"
    assert first["speakers"][0]["voiceprint"]["speaker_id"] == "alice"
    assert first["segments"][0]["speaker_id"] == "speaker_1"
    assert first["segments"][0]["start_ms"] == 10
    compact = engine.transcribe(clip, 2, [record], 0.5, include_token_timestamps=False)
    first.pop("timestamps_ms")
    assert first["segments"][0].pop("timestamps_ms") == [[10, 100], [100, 200], [200, 240]]
    for result in (first, compact):
        result.pop("processing_seconds")
    assert first == compact


def test_gpu_mode_refuses_missing_cuda(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False)))
    monkeypatch.setitem(sys.modules, "funasr", SimpleNamespace(AutoModel=lambda **kwargs: None))
    with pytest.raises(RuntimeError, match="CUDA is unavailable"):
        SpeechEngine(Settings())


@pytest.fixture
def startup_models(monkeypatch, tmp_path):
    calls = []

    def load(path, **kwargs):
        calls.append((path.parent.name, kwargs, loader.torch is not torch))
        if path.read_bytes().endswith(b"corrupt"):
            raise RuntimeError("Broken checkpoint")

    torch = SimpleNamespace(load=load, get_num_threads=lambda: 4, set_num_threads=lambda value: None)
    loader = SimpleNamespace(torch=torch)

    class AutoModel:
        def __init__(self, **kwargs):
            assert "punc_model" not in kwargs
            self.cb_model = SimpleNamespace(model_config=kwargs["spk_kwargs"]["cb_kwargs"])
            self.model = SimpleNamespace(ctc=True, ctc_tokenizer=True, ctc_decoder=True)
            for name, field in (("kwargs", "model"), ("vad_kwargs", "vad_model"),
                                ("spk_kwargs", "spk_model")):
                setattr(self, name, self.build_model(model=kwargs[field], device=kwargs["device"])[1])

        @staticmethod
        def build_model(**kwargs):
            model_path = Path(kwargs["model"])
            checkpoint = "campplus_cn_common.bin" if model_path.name == "speaker" else "model.pt"
            loader.torch.load(model_path / checkpoint, map_location="cpu")
            return None, kwargs

    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "funasr", SimpleNamespace(AutoModel=AutoModel))
    monkeypatch.setitem(sys.modules, "funasr.train_utils.load_pretrained_model", loader)
    monkeypatch.setattr("app.engine.verify_models", lambda *_: ({}, "test-model"))
    for role in ("asr", "vad", "speaker"):
        root = tmp_path / role
        root.mkdir()
        checkpoint = "campplus_cn_common.bin" if role == "speaker" else "model.pt"
        contents = b"PK\x03\x04"
        (root / checkpoint).write_bytes(contents)
    return torch, loader, calls


def test_startup_reuses_verified_models_but_loads_independent_pipelines(tmp_path, startup_models, monkeypatch):
    _, _, load_calls = startup_models
    verification_calls = []
    model_lock = {"models": "test-models"}

    def verify(root, lock_path):
        verification_calls.append((root, lock_path))
        return model_lock, "test-model"

    monkeypatch.setattr("app.engine.verify_models", verify)
    settings = Settings(model_root=tmp_path, model_lock=tmp_path / "lock.json", device="cpu", speaker_merge_threshold=0.67767)
    first = SpeechEngine(settings)
    second = SpeechEngine(settings, verified_models=(first.lock, first.model_id))

    assert verification_calls == [(settings.model_root, settings.model_lock)]
    assert first.lock is second.lock is model_lock
    assert first.model_id == second.model_id == "test-model"
    assert first.pipeline is not second.pipeline
    assert first.pipeline.cb_model.model_config == second.pipeline.cb_model.model_config == {"merge_thr": 0.67767}
    assert [role for role, _, _ in load_calls] == ["asr", "vad", "speaker"] * 2


def test_silero_import_cannot_change_configured_inference_threads(monkeypatch, tmp_path, startup_models):
    torch, _, _ = startup_models
    threads = [4]
    torch.get_num_threads = lambda: threads[0]
    torch.set_num_threads = lambda count: threads.__setitem__(0, count)
    torch.cuda = SimpleNamespace(
        is_available=lambda: True, set_device=lambda _: None, get_device_name=lambda _: "A10",
    )
    torch.device = lambda device: device
    torch.ones = lambda *args, **kwargs: SimpleNamespace(sum=lambda: SimpleNamespace(item=lambda: 1))
    torch.__version__ = "test"
    torch.version = SimpleNamespace(cuda="test")
    reviewer = object()

    def load_silero():
        torch.set_num_threads(1)
        return reviewer

    monkeypatch.setattr("app.engine.load_noise_reviewer", load_silero)
    engine = SpeechEngine(Settings(model_root=tmp_path, cpu_threads=2, noise_review=True))
    assert engine.noise_reviewer is reviewer
    assert torch.get_num_threads() == 2


def test_review_uses_the_configured_thread_count_after_clustering():
    thread_count = 4

    def set_threads(count):
        nonlocal thread_count
        thread_count = count

    def infer(*_):
        assert thread_count == 2
        set_threads(4)
        return [], [], None

    def review(chunks, *_args, **_kwargs):
        assert thread_count == 2
        return chunks

    engine = SpeechEngine.__new__(SpeechEngine)
    engine.settings = Settings(cpu_threads=2, noise_review=True)
    engine.torch = SimpleNamespace(inference_mode=nullcontext, get_num_threads=lambda: thread_count,
                                   set_num_threads=set_threads)
    engine.pipeline = SimpleNamespace(model=SimpleNamespace(ctc_tokenizer=None))
    engine.noise_reviewer = SimpleNamespace(review=review)
    engine._infer = infer

    engine.transcribe(AudioClip(np.zeros(16000, dtype=np.float32)), None, None, .5)
    assert thread_count == 2


@pytest.mark.parametrize(("mmap", "asr_zip"), [(False, True), (True, True), (True, False)])
def test_startup_only_maps_eligible_weights_when_enabled(tmp_path, startup_models, mmap, asr_zip):
    torch, loader, calls = startup_models
    if not asr_zip:
        (tmp_path / "asr" / "model.pt").write_bytes(b"legacy")
    SpeechEngine(Settings(model_root=tmp_path, device="cpu", model_checkpoint_mmap=mmap))
    for role, options, hooked in calls:
        assert hooked == mmap
        mapped = mmap and role == "asr" and asr_zip
        assert options == ({"map_location": "cpu", "mmap": True} if mapped else {"map_location": "cpu"})
    assert len(calls) == 3
    assert loader.torch is torch


def test_startup_restores_checkpoint_loader_after_failure(tmp_path, startup_models):
    torch, loader, calls = startup_models
    (tmp_path / "asr" / "model.pt").write_bytes(b"PK\x03\x04corrupt")
    with pytest.raises(RuntimeError, match="Broken checkpoint"):
        SpeechEngine(Settings(model_root=tmp_path, device="cpu", model_checkpoint_mmap=True))
    assert calls == [("asr", {"map_location": "cpu", "mmap": True}, True)]
    assert loader.torch is torch


def test_missing_ctc_fails_before_readiness(monkeypatch, tmp_path, startup_models):
    auto = sys.modules["funasr"].AutoModel

    def without_ctc(**kwargs):
        pipeline = auto(**kwargs)
        pipeline.model.ctc_decoder = None
        return pipeline

    monkeypatch.setattr(sys.modules["funasr"], "AutoModel", without_ctc)
    with pytest.raises(RuntimeError, match="CTC"):
        SpeechEngine(Settings(model_root=tmp_path, device="cpu"))


def test_engine_offsets_each_vad_and_clusters_all_windows_once(monkeypatch):
    clip = AudioClip(np.zeros(16000 * 3, dtype=np.float32))
    pipe = SimpleNamespace(model=SimpleNamespace(ctc_tokenizer=None), vad_model=object(), spk_model=object(),
                           kwargs={}, vad_kwargs={}, spk_kwargs={})
    calls = []

    def inference(samples, *, model, kwargs, **options):
        assert options["fs"] == 16000
        if model is pipe.vad_model:
            return [{"value": [[300, 900], [1200, 2000]]}]
        if model is pipe.model:
            assert options["batch_size"] == 1 and options["output_timestamp"]
            assert options["output_ctc_timestamps"] is False
            assert options["language"] == "zh" and options["itn"]
            calls.append(len(samples))
            return [{"text": "好。", "timestamps": [
                {"token": "好", "start_time": .06, "end_time": .36},
                {"token": "。", "start_time": .36, "end_time": .36},
            ]}]
        assert model is pipe.spk_model
        return [{"spk_embedding": SimpleNamespace(detach=lambda: SimpleNamespace(cpu=lambda: np.zeros((1, 2))))}]

    def cluster(vectors, oracle_num):
        assert vectors.shape == (2, 2) and oracle_num == 2
        return [0, 1]

    def postprocess(intervals, vad, labels, arrays, return_spk_center):
        assert intervals == [[.3, .9], [1.2, 2.]]
        assert not return_spk_center
        return [[a, b, speaker] for (a, b), speaker in zip(intervals, labels)]

    class Vectors(np.ndarray):
        def numpy(self):
            return np.asarray(self)

    pipe.inference = inference
    pipe.cb_model = cluster
    monkeypatch.setitem(sys.modules, "funasr.models.campplus.utils",
                        SimpleNamespace(sv_chunk=lambda windows: windows, postprocess=postprocess))
    engine = SpeechEngine.__new__(SpeechEngine)
    engine.pipeline = pipe
    engine.torch = SimpleNamespace(inference_mode=nullcontext, from_numpy=lambda x: x,
                                   cat=lambda xs, dim: np.concatenate(xs, axis=dim).view(Vectors))
    result = engine.transcribe(clip, 2, None, .5)
    assert calls == [9600, 12800]
    assert [row["speaker_id"] for row in result["segments"]] == ["speaker_0", "speaker_1"]
    assert result["timestamps_ms"] == [[360, 660], [660, 660], [1260, 1560], [1560, 1560]]


def test_engine_serializes_missing_ctc_with_vad_bounds_and_no_guessed_speaker(caplog):
    engine = SpeechEngine.__new__(SpeechEngine)
    engine.lock = {"models": {"asr": {"repo": "Fun-ASR-Nano-2512", "revision": "test-revision"}}}
    engine.pipeline = SimpleNamespace(model=SimpleNamespace(ctc_tokenizer=None))
    engine.torch = SimpleNamespace(inference_mode=nullcontext)
    raw = {"text": "继续。", "timestamps": [], "timestamp_alignment_failure": {
        "reason": "insufficient_ctc_frames", "error_type": "RuntimeError",
    }}
    engine._infer = lambda *_: ([(200, 900, raw)],
                                [(.2, .5, 0), (.5, .9, 1)], None)
    result = engine.transcribe(AudioClip(np.zeros(16000, dtype=np.float32)), None, None, .5)

    assert result["text"] == "继续。"
    assert result["segments"] == [{"start_ms": 200, "end_ms": 900, "text": "继续。",
                                   "speaker_id": None, "timestamps_ms": []}]
    assert result["timestamps_ms"] == result["speakers"] == []
    compact = engine.transcribe(AudioClip(np.zeros(16000, dtype=np.float32)), None, None, .5,
                                include_token_timestamps=False)
    assert compact["segments"] == [{"start_ms": 200, "end_ms": 900, "text": "继续。", "speaker_id": None}]
    assert "revision=test-revision missing=1 intervals=1" in caplog.text
    assert "missing_ms=700 audio_ms=1000" in caplog.text
    assert "insufficient_ctc_frames:RuntimeError" in caplog.text
    assert "继续。" not in caplog.text
