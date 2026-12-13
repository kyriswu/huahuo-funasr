from concurrent.futures import ThreadPoolExecutor
import threading
import time

from fastapi.testclient import TestClient
import numpy as np
import pytest

from app.audio import AudioError, decode_audio
from app.main import create_app
from app.settings import Settings
from app.tasks import TaskManager
from conftest import wav_bytes


class FakeEngine:
    model_id = "test-cam++"

    def __init__(self, settings):
        self.entered = threading.Event()
        self.unblock = threading.Event()
        self.block = False
        self.counts = []

    def embedding(self, clip):
        if clip.duration_seconds < 3:
            raise AudioError("Need at least 3 seconds of detected speech")
        result = np.zeros(192, dtype=np.float32)
        result[0] = 1
        return result, clip.duration_seconds

    def transcribe(self, clip, speaker_count, records, threshold, *, include_token_timestamps=True):
        self.counts.append(speaker_count)
        if self.block:
            self.entered.set()
            assert self.unblock.wait(10)
        return {"text": "测试", "segments": [], "speakers": []}


@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(Settings(data_dir=tmp_path), FakeEngine)) as instance:
        yield instance


@pytest.fixture
def callback_client(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("DEVICE", "cuda:0")
    monkeypatch.setenv("GPU_WORKERS", "1")
    monkeypatch.setenv("CALLBACK_ALLOWED_ORIGINS", "https://receiver.example")
    monkeypatch.setenv("CALLBACK_SECRET", "callback-test-secret")
    with TestClient(create_app(engine_factory=FakeEngine)) as instance:
        yield instance


def test_probe_and_enrollment_lifecycle(client, audio_bytes):
    ready = client.get("/readyz")
    assert ready.status_code == 200
    assert ready.json()["max_concurrency"] == 1
    assert ready.json()["asr_model"] == "Fun-ASR-Nano-2512"
    registered = client.post("/v1/voiceprints/alice", files={"file": ("audio.wav", audio_bytes)}, data={"name": "Alice"})
    assert registered.status_code == 201
    assert "embedding" not in registered.json()
    assert client.post("/v1/voiceprints/alice", files={"file": ("audio.wav", audio_bytes)}).status_code == 409
    gallery = client.get("/v1/voiceprints").json()["voiceprints"]
    assert len(gallery) == 1 and "embedding" not in gallery[0]
    identified = client.post("/v1/voiceprints/identify", files={"file": ("audio.wav", audio_bytes)})
    assert identified.status_code == 200 and identified.json()["speaker_id"] == "alice"
    verified = client.post("/v1/voiceprints/verify", files={"reference": ("a.wav", audio_bytes), "query": ("b.wav", audio_bytes)})
    assert verified.status_code == 200 and verified.json()["same_speaker"]
    assert client.delete("/v1/voiceprints/alice").status_code == 200
    assert client.delete("/v1/voiceprints/alice").status_code == 404


def test_broken_legacy_gallery_only_affects_gallery_requests(tmp_path, audio_bytes):
    gallery = tmp_path / "voiceprints"
    gallery.mkdir()
    damaged = gallery / "alice.json"
    damaged.write_text("{}")
    with TestClient(create_app(Settings(data_dir=tmp_path), FakeEngine)) as instance:
        assert instance.get("/readyz").status_code == 200
        assert instance.post("/v1/transcriptions", files={"file": ("a.wav", audio_bytes)}).status_code == 200
        assert instance.app.state.store is None
        assert instance.get("/v1/voiceprints").status_code == 503
        assert damaged.read_text() == "{}"
        damaged.unlink()
        assert instance.get("/v1/voiceprints").json() == {"voiceprints": []}


def test_openapi_exposes_synchronous_transcription(client):
    schema = client.get("/openapi.json").json()
    paths = schema["paths"]
    assert not paths["/v1/transcriptions"]["post"].get("deprecated", False)
    assert "/v1/tasks" in paths and "/v1/tasks/{task_id}/result" in paths
    body = paths["/v1/transcriptions"]["post"]["requestBody"]["content"]["multipart/form-data"]["schema"]
    form = schema["components"]["schemas"][body["$ref"].rsplit("/", 1)[1]]
    assert "callback_url" in form["properties"] and "callback_url" not in form["required"]


def test_transcription_rejects_callback_to_unapproved_origin(callback_client, audio_bytes):
    response = callback_client.post(
        "/v1/transcriptions", files={"file": ("a.wav", audio_bytes)},
        data={"callback_url": "https://other.example/funasr"},
    )
    assert response.status_code == 422
    assert callback_client.app.state.engine.counts == []


def test_transcription_rejects_callback_when_delivery_is_unconfigured(client, audio_bytes):
    response = client.post(
        "/v1/transcriptions", files={"file": ("a.wav", audio_bytes)},
        data={"callback_url": "https://receiver.example/funasr"},
    )
    assert response.status_code == 503
    assert client.app.state.engine.counts == []


def test_transcription_enforces_single_file_body_limit_before_parsing(tmp_path):
    settings = Settings(data_dir=tmp_path, max_upload_mb=1)
    with TestClient(create_app(settings, FakeEngine)) as client:
        response = client.post("/v1/transcriptions", content=b"not multipart",
                               headers={"Content-Length": str(2 * 1024 * 1024 + 1)})
        assert response.status_code == 413


def test_token_rejected_before_audio_parsing(tmp_path):
    with TestClient(create_app(Settings(data_dir=tmp_path, api_token="a-secret"), FakeEngine)) as client:
        assert client.get("/healthz").status_code == 200
        assert client.get("/v1/voiceprints").status_code == 401
        assert client.get("/v1/voiceprints", headers={"Authorization": "Bearer a-secret"}).status_code == 200
        assert client.get("/v1/voiceprints", headers={"Authorization": "bearer a-secret"}).status_code == 200
        assert client.post("/v1/transcriptions", content=b"not multipart").status_code == 401


def test_input_errors_and_unknown_gallery(client, audio_bytes):
    assert client.post("/v1/transcriptions", files={"file": ("bad.wav", b"invalid")}).status_code == 422
    assert client.post("/v1/transcriptions", files={"file": ("a.wav", audio_bytes)}, data={"speaker_count": 0}).status_code == 422
    assert client.post("/v1/voiceprints/bad.id", files={"file": ("a.wav", audio_bytes)}).status_code == 422
    unknown = client.post("/v1/voiceprints/identify", files={"file": ("a.wav", audio_bytes)}).json()
    assert not unknown["matched"] and unknown["speaker_id"] is None


def test_transcription_duration_limit_accepts_boundary(tmp_path):
    with TestClient(create_app(Settings(data_dir=tmp_path, max_audio_seconds=1), FakeEngine)) as client:
        overlong = client.post("/v1/transcriptions", files={"file": ("a.wav", wav_bytes(seconds=2))})
        assert overlong.status_code == 413
        accepted = client.post("/v1/transcriptions", files={"file": ("a.wav", wav_bytes(seconds=1))})
        assert accepted.status_code == 200
        assert client.app.state.engine.counts == [None]


def wait_for_capacity(client, expected):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        response = client.get("/readyz")
        if response.status_code == 200 and response.json()["max_concurrency"] == expected:
            assert response.headers["Cache-Control"] == "no-store"
            return
        time.sleep(0.01)
    pytest.fail(f"Inference did not reach ready capacity {expected}")


def test_gpu_automatically_runs_independent_async_tasks(tmp_path, audio_bytes, monkeypatch):
    monkeypatch.setenv("DEVICE", "cuda:0")
    monkeypatch.delenv("GPU_WORKERS", raising=False)
    monkeypatch.delenv("CPU_THREADS", raising=False)
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setattr("app.gpu_resources.available_cpu_threads", lambda: 6)
    monkeypatch.setattr("app.gpu_resources.available_memory_bytes", lambda: 15 * 2**30)
    monkeypatch.setattr("app.gpu_resources.read_gpu_memory", lambda _: (15 * 2**30, 16 * 2**30, 0))
    engines = []

    def make_engine(settings):
        assert settings.cpu_threads == 2
        engine = FakeEngine(settings)
        engine.block = True
        engines.append(engine)
        return engine

    with TestClient(create_app(engine_factory=make_engine)) as client:
        try:
            wait_for_capacity(client, 3)
            for index, engine in enumerate(engines, start=1):
                submission = client.post("/v1/tasks", files={"file": ("sample.wav", audio_bytes)},
                                         data={"speaker_count": index})
                assert submission.status_code == 202
                assert engine.entered.wait(5)
                assert engine.counts == [index]
            full = client.post("/v1/tasks", files={"file": ("sample.wav", audio_bytes)})
            assert full.status_code == 429
        finally:
            for engine in engines:
                engine.unblock.set()


def test_gpu_keeps_ready_capacity_if_memory_drops_while_loading(tmp_path, audio_bytes, monkeypatch, caplog):
    gib = 2**30
    snapshots = iter([(21 * gib, 22 * gib, 0), (4 * gib, 22 * gib, 3 * gib)])
    monkeypatch.setattr("app.gpu_resources.available_cpu_threads", lambda: 8)
    monkeypatch.setattr("app.gpu_resources.available_memory_bytes", lambda: 15 * gib)
    monkeypatch.setattr("app.gpu_resources.read_gpu_memory", lambda _: next(snapshots))
    attempts = []

    def make_engine(settings):
        attempts.append(settings.inference_workers)
        return FakeEngine(settings)

    settings = Settings(data_dir=tmp_path, gpu_workers=None)
    with TestClient(create_app(settings, make_engine)) as client:
        deadline = time.monotonic() + 5
        while "CUDA memory limits worker pool to 1 ready workers" not in caplog.text:
            if time.monotonic() > deadline:
                pytest.fail("GPU pool did not stop loading after the available memory dropped")
            time.sleep(0.01)
        assert client.get("/readyz").json()["max_concurrency"] == 1
        response = client.post("/v1/transcriptions", files={"file": ("a.wav", audio_bytes)})
        assert response.status_code == 200
    assert attempts == [4]


@pytest.mark.parametrize("signal", ["throttling", "usage"])
def test_cpu_pressure_changes_gpu_admission_without_interruption(tmp_path, audio_bytes, monkeypatch, signal):
    gib = 2**30
    monkeypatch.setattr("app.gpu_resources.available_cpu_threads", lambda: 4)
    monkeypatch.setattr("app.gpu_resources.available_memory_bytes", lambda: 15 * gib)
    monkeypatch.setattr("app.gpu_resources.read_gpu_memory", lambda _: (21 * gib, 22 * gib, 0))
    monkeypatch.setattr("app.main.cpu_quota_stat", lambda: (tmp_path / "cpu.stat", 4))
    monkeypatch.setattr("app.main.CPU_SAMPLE_SECONDS", 0.06)
    pressured = threading.Event()
    periods = throttled = 0
    usage = 0.0
    previous = time.monotonic()
    engines = []

    def sample(_):
        nonlocal periods, throttled, usage, previous
        now = time.monotonic()
        periods += 100
        throttled += 50 if signal == "throttling" and pressured.is_set() else 0
        usage += (now - previous) * (4 if pressured.is_set() else 1)
        previous = now
        if signal == "usage":
            return None, None, usage
        return periods, throttled, None

    def make_engine(settings):
        engine = FakeEngine(settings)
        engine.block = True
        engines.append(engine)
        return engine

    def submit(client):
        return client.post("/v1/tasks", files={"file": ("long.wav", audio_bytes)})

    monkeypatch.setattr("app.main.cpu_counters", sample)
    settings = Settings(data_dir=tmp_path, gpu_workers=3)
    with TestClient(create_app(settings, make_engine)) as client:
        active = []
        try:
            wait_for_capacity(client, 2)
            for _ in range(2):
                receipt = submit(client)
                assert receipt.status_code == 202
                active.append(receipt.json()["task_id"])
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                receipt = submit(client)
                if receipt.status_code == 202:
                    active.append(receipt.json()["task_id"])
                    break
                assert receipt.status_code == 429
                time.sleep(0.02)
            assert len(active) == 3
            wait_for_capacity(client, 3)
            pressured.set()
            wait_for_capacity(client, 1)
            assert submit(client).status_code == 429
            assert len(engines) == 3
            for task in active:
                assert client.get(f"/v1/tasks/{task}").json()["status"] == "running"
            # Let the last rejection age out while pressure keeps the limit at one.
            time.sleep(0.24)
            pressured.clear()
            wait_for_capacity(client, 3)
        finally:
            for engine in engines:
                engine.unblock.set()
        deadline = time.monotonic() + 5
        while any(client.get(f"/v1/tasks/{task}").json()["status"] != "succeeded" for task in active):
            assert time.monotonic() < deadline
            time.sleep(0.01)


def test_cpu_accepts_and_delivers_before_remaining_engines_load(tmp_path, audio_bytes, monkeypatch):
    loaded = []
    loading_second, loading_third = threading.Event(), threading.Event()
    finish_second, finish_third = threading.Event(), threading.Event()
    callback = threading.Event()
    model_lock = {}

    def make_engine(settings, *, verified_models=None):
        index = len(loaded)
        if index == 0:
            assert verified_models is None
        else:
            assert verified_models == (model_lock, FakeEngine.model_id)
        if index == 1:
            loading_second.set()
            assert finish_second.wait(5), "Startup waited for the second engine"
        elif index == 2:
            loading_third.set()
            assert finish_third.wait(5), "Startup waited for the third engine"
        engine = FakeEngine(settings)
        engine.lock = model_lock
        loaded.append(engine)
        return engine

    def send(*args):
        callback.set()
        return 204

    settings = Settings(device="cpu", cpu_workers=3, data_dir=tmp_path, callback_secret="test-signing-key",
                        callback_allowed_origins=("https://receiver.example",))
    monkeypatch.setattr("app.main.SpeechEngine", make_engine)
    with TestClient(create_app(settings, callback_sender=send)) as client:
        try:
            assert loading_second.wait(5)
            wait_for_capacity(client, 1)
            assert not loading_third.is_set()
            accepted = client.post("/v1/tasks", files={"file": ("a.wav", audio_bytes)},
                                   data={"callback_url": "https://receiver.example/hook"})
            assert accepted.status_code == 202
            assert callback.wait(5)
            assert loaded[0].counts == [None]

            finish_second.set()
            assert loading_third.wait(5)
            wait_for_capacity(client, 2)
            assert client.app.state.metrics.registry.get_sample_value("funasr_inference_capacity") == 2
            finish_third.set()
            wait_for_capacity(client, 3)
        finally:
            finish_second.set()
            finish_third.set()


def test_cpu_keeps_serving_if_a_background_engine_fails(tmp_path, audio_bytes, caplog):
    attempted = []

    def make_engine(settings):
        attempted.append(settings)
        if len(attempted) == 2:
            raise RuntimeError("second model did not load")
        return FakeEngine(settings)

    settings = Settings(device="cpu", cpu_workers=3, data_dir=tmp_path)
    with TestClient(create_app(settings, make_engine)) as client:
        wait_for_capacity(client, 1)
        response = client.post("/v1/transcriptions", files={"file": ("a.wav", audio_bytes)})
        assert response.status_code == 200
    assert len(attempted) == 2
    assert "Failed to load CPU inference worker 2/3" in caplog.text


def test_shutdown_stops_publishing_and_loading_cpu_engines(tmp_path, monkeypatch):
    attempted = []
    loading, finish = threading.Event(), threading.Event()
    stop, closing = threading.Event(), threading.Event()

    def make_engine(settings):
        attempted.append(settings)
        if len(attempted) == 2:
            loading.set()
            assert finish.wait(5)
        return FakeEngine(settings)

    close = TaskManager.close

    def close_tasks(tasks):
        closing.set()
        close(tasks)

    monkeypatch.setattr(TaskManager, "close", close_tasks)
    app = create_app(Settings(device="cpu", cpu_workers=3, data_dir=tmp_path), make_engine)

    def serve():
        with TestClient(app):
            assert stop.wait(5)

    with ThreadPoolExecutor(1) as executor:
        service = executor.submit(serve)
        try:
            assert loading.wait(5)
            stop.set()
            assert closing.wait(5)
            assert app.state.metrics.registry.get_sample_value("funasr_inference_capacity") == 0
            with pytest.raises(TimeoutError):
                service.result(timeout=0.1)
        finally:
            stop.set()
            finish.set()
        service.result(timeout=5)
    assert len(attempted) == 2
    assert app.state.metrics.registry.get_sample_value("funasr_inference_capacity") == 0


def test_auto_cpu_slots_process_parallel_transcriptions(tmp_path, audio_bytes, monkeypatch):
    monkeypatch.setenv("DEVICE", "cpu")
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.delenv("API_TOKEN", raising=False)
    monkeypatch.delenv("CPU_WORKERS", raising=False)
    monkeypatch.delenv("CPU_THREADS", raising=False)
    monkeypatch.setattr("app.settings.available_cpu_threads", lambda: 8)
    monkeypatch.setattr("app.settings.available_memory_bytes", lambda: 16 * 2**30)
    barrier = threading.Barrier(2, timeout=5)
    assigned_engines = []

    class ParallelEngine(FakeEngine):
        def __init__(self, settings):
            super().__init__(settings)
            assert settings.cpu_threads == 4

        def transcribe(self, clip, speaker_count, records, threshold, *, include_token_timestamps=True):
            assigned_engines.append(self)
            barrier.wait()
            return {"text": str(speaker_count)}

    with TestClient(create_app(engine_factory=ParallelEngine)) as client, ThreadPoolExecutor(2) as executor:
        wait_for_capacity(client, 2)

        def submit(count):
            return client.post("/v1/transcriptions", files={"file": ("a.wav", audio_bytes)},
                               data={"speaker_count": count})

        for count, response in enumerate(executor.map(submit, (1, 2)), 1):
            assert response.status_code == 200
            assert response.json() == {"text": str(count)}
            assert response.headers["Cache-Control"] == "no-store"
    assert len(assigned_engines) == 2 and assigned_engines[0] is not assigned_engines[1]


def test_requests_do_not_reuse_previous_speaker_count(client, audio_bytes):
    assert client.post("/v1/transcriptions", files={"file": ("a.wav", audio_bytes)}, data={"speaker_count": 2}).status_code == 200
    assert client.post("/v1/transcriptions", files={"file": ("a.wav", audio_bytes)}).status_code == 200
    assert client.app.state.engine.counts == [2, None]


def test_inference_busy_does_not_block_health(client, audio_bytes, monkeypatch):
    sources = []

    def decode_and_record(source, settings, max_seconds):
        sources.append(source)
        return decode_audio(source, settings, max_seconds)

    monkeypatch.setattr("app.main.decode_audio", decode_and_record)
    engine = client.app.state.engine
    engine.block = True
    responses = []
    thread = threading.Thread(target=lambda: responses.append(client.post("/v1/transcriptions", files={"file": ("a.wav", audio_bytes)})))
    thread.start()
    assert engine.entered.wait(5)
    try:
        source, = sources
        assert source.closed
        upload_read = False

        def blocked_upload():
            nonlocal upload_read
            upload_read = True
            yield b"--audio--\r\n"

        busy = client.post("/v1/transcriptions", content=blocked_upload(),
                           headers={"Content-Type": "multipart/form-data; boundary=audio"})
        assert busy.status_code == 429 and busy.headers["Retry-After"] == "2"
        assert not upload_read
        assert client.get("/healthz").status_code == 200
        assert client.get("/readyz").status_code == 200
    finally:
        engine.unblock.set()
        thread.join(10)
    assert responses[0].status_code == 200


def test_streamed_request_limit(tmp_path):
    settings = Settings(data_dir=tmp_path, max_upload_mb=1)
    prefix = b'--boundary\r\nContent-Disposition: form-data; name="file"; filename="huge.wav"\r\nContent-Type: audio/wav\r\n\r\n'

    def chunks():
        yield prefix
        for _ in range(5):
            yield b"x" * (1024 * 1024)
        yield b"\r\n--boundary--\r\n"

    with TestClient(create_app(settings, FakeEngine)) as client:
        response = client.post("/v1/transcriptions", content=chunks(), headers={"Content-Type": "multipart/form-data; boundary=boundary"})
        assert response.status_code == 413
