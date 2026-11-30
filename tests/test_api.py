from concurrent.futures import ThreadPoolExecutor
import threading

from fastapi.testclient import TestClient
import numpy as np
import pytest

from app.audio import AudioError, decode_audio
from app.main import create_app
from app.settings import Settings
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

    def transcribe(self, clip, speaker_count, records, threshold):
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
    monkeypatch.setenv("CALLBACK_ALLOWED_ORIGINS", "https://receiver.example")
    monkeypatch.setenv("CALLBACK_SECRET", "callback-test-secret")
    with TestClient(create_app(engine_factory=FakeEngine)) as instance:
        yield instance


def test_probe_and_enrollment_lifecycle(client, audio_bytes):
    ready = client.get("/readyz")
    assert ready.status_code == 200
    assert ready.json()["max_concurrency"] == 1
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


def test_auto_cpu_slots_process_parallel_transcriptions(tmp_path, audio_bytes, monkeypatch):
    monkeypatch.setenv("DEVICE", "cpu")
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.delenv("API_TOKEN", raising=False)
    monkeypatch.delenv("CPU_WORKERS", raising=False)
    monkeypatch.delenv("CPU_THREADS", raising=False)
    monkeypatch.setattr("app.settings.available_cpu_threads", lambda: 8)
    monkeypatch.setattr("app.settings.available_memory_bytes", lambda: 8 * 2**30)
    barrier = threading.Barrier(2, timeout=5)
    assigned_engines = []

    class ParallelEngine(FakeEngine):
        def __init__(self, settings):
            super().__init__(settings)
            assert settings.cpu_threads == 4

        def transcribe(self, clip, speaker_count, records, threshold):
            assigned_engines.append(self)
            barrier.wait()
            return {"text": str(speaker_count)}

    with TestClient(create_app(engine_factory=ParallelEngine)) as client, ThreadPoolExecutor(2) as executor:
        assert client.get("/readyz").json()["max_concurrency"] == 2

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
