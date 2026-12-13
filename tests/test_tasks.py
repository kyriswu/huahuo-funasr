from concurrent.futures import ThreadPoolExecutor
import json
import threading
import time

from fastapi.testclient import TestClient
import pytest

from app.main import create_app
from app.settings import Settings
from test_api import FakeEngine


def submit(client, audio, *, key=None, path="/v1/tasks", **fields):
    response = client.post(path, files={"file": ("audio.wav", audio)}, data=fields,
                           headers={"Idempotency-Key": key} if key else None)
    assert response.status_code == 202, response.text
    receipt = response.json()
    assert "result" not in receipt
    assert response.headers["Location"] == f"/v1/tasks/{receipt['task_id']}"
    return receipt["task_id"]


def wait_status(client, task_id, *, callback=None):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        status = client.get(f"/v1/tasks/{task_id}").json()
        if status["status"] in {"succeeded", "failed"} and (callback is None or status["callback"]["status"] == callback):
            return status
        time.sleep(0.01)
    pytest.fail("Task did not reach the expected state")


def ack(client, task_id, event_id):
    return client.post(f"/v1/tasks/{task_id}/ack", json={"event_id": event_id})


def callback_settings(tmp_path):
    return Settings(data_dir=tmp_path, callback_allowed_origins=("https://receiver.example",),
                    callback_secret="test-signing-key", callback_timeout_seconds=2)


@pytest.mark.parametrize("compact", [False, True])
def test_token_timing_preference_preserves_one_event_on_replay(tmp_path, audio_bytes, compact):
    delivered = []

    def send(target, body, *args):
        delivered.append(body)
        return 503

    class TimedEngine(FakeEngine):
        def transcribe(self, *args, include_token_timestamps=True):
            result = super().transcribe(*args)
            result["segments"] = [{"start_ms": 20, "end_ms": 180, "speaker_id": None, "text": "测试"}]
            if include_token_timestamps:
                result["timestamps_ms"] = result["segments"][0]["timestamps_ms"] = [[20, 180]]
            return result

    with TestClient(create_app(callback_settings(tmp_path), TimedEngine, callback_sender=send)) as client:
        fields = {"key": "one-recording", "callback_url": "https://receiver.example/hook"}
        preference = {"include_token_timestamps": "false"} if compact else {}
        task_id = submit(client, audio_bytes, **fields, **preference)
        wait_status(client, task_id, callback="failed")
        # A rolling Worker upgrade may change its response preference after a lost 202.
        retry = {} if compact else {"include_token_timestamps": "false"}
        assert submit(client, audio_bytes, **fields, **retry) == task_id
        pulled = client.get(f"/v1/tasks/{task_id}/result")
        assert delivered == [pulled.content]
        result = pulled.json()["result"]
        assert ("timestamps_ms" in result) is not compact
        assert ("timestamps_ms" in result["segments"][0]) is not compact
        assert result["segments"][0]["end_ms"] == 180
        assert client.app.state.engine.counts == [None]


def test_task_receipt_precedes_inference_and_busy_work_is_rejected(tmp_path, audio_bytes):
    with TestClient(create_app(Settings(data_dir=tmp_path), FakeEngine)) as client:
        engine = client.app.state.engine
        engine.block = True
        task_id = submit(client, audio_bytes, key="meeting-1")
        try:
            assert engine.entered.wait(5)
            assert client.get(f"/v1/tasks/{task_id}/result").status_code == 409
            assert client.get(f"/v1/tasks/{task_id}").json()["status"] == "running"

            def body():
                pytest.fail("A rejected upload should not be read")
                yield b""

            busy = client.post("/v1/tasks", content=body())
            assert busy.status_code == 429 and busy.headers["Retry-After"] == "2"
            assert client.post("/v1/transcriptions").status_code == 429
            assert submit(client, audio_bytes, key="meeting-1") == task_id
            different = client.post("/v1/tasks", files={"file": ("different.wav", b"different")},
                                    headers={"Idempotency-Key": "meeting-1"})
            assert different.status_code == 409
            assert client.get("/healthz").status_code == 200
        finally:
            engine.unblock.set()
        assert wait_status(client, task_id)["result_available"]
        assert engine.counts == [None]


@pytest.mark.parametrize("path", ["/v1/tasks", "/v1/transcriptions"])
def test_callback_confirmation_clears_result_and_blocks_concurrent_pull(tmp_path, audio_bytes, path):
    entered, allow_confirmation = threading.Event(), threading.Event()
    deliveries = []

    def send(target, body, event_id, secret, timeout):
        deliveries.append((target, json.loads(body), event_id, secret, timeout))
        entered.set()
        assert allow_confirmation.wait(5)
        return 204

    app = create_app(callback_settings(tmp_path), FakeEngine, callback_sender=send)
    with TestClient(app) as client:
        task_id = submit(client, audio_bytes, path=path, callback_url="https://receiver.example/hook?job=1")
        try:
            assert entered.wait(5)
            assert client.get(f"/v1/tasks/{task_id}/result").status_code == 409
            status = client.get(f"/v1/tasks/{task_id}").json()
            assert status["callback"]["status"] == "sending" and "result" not in status
        finally:
            allow_confirmation.set()
        status = wait_status(client, task_id, callback="delivered")
        assert status["consumed_by"] == "callback" and not status["result_available"]
        assert client.get(f"/v1/tasks/{task_id}/result").status_code == 410
        (target, event, event_id, secret, timeout), = deliveries
        assert target.path == "/hook?job=1" and secret == "test-signing-key" and timeout == 2
        assert event["event_id"] == event_id and event["task_id"] == task_id
        assert event["event"] == "task.succeeded" and event["result"]["text"] == "测试"
        assert ack(client, task_id, event_id).json()["consumed_by"] == "callback"


@pytest.mark.parametrize("failure", [503, TimeoutError])
def test_failed_callback_falls_back_once_until_explicit_ack(tmp_path, audio_bytes, failure):
    attempted = []

    def send(target, body, event_id, secret, timeout):
        attempted.append(body)
        if failure is TimeoutError:
            raise TimeoutError
        return failure

    app = create_app(callback_settings(tmp_path), FakeEngine, callback_sender=send)
    with TestClient(app) as client, ThreadPoolExecutor(2) as executor:
        task_id = submit(client, audio_bytes, callback_url="https://receiver.example/hook")
        assert wait_status(client, task_id, callback="failed")["result_available"]
        result_url = f"/v1/tasks/{task_id}/result"
        pair = [executor.submit(client.get, result_url) for _ in range(2)]
        results = [operation.result(timeout=5) for operation in pair]
        assert sorted(response.status_code for response in results) == [200, 409]
        result = next(response for response in results if response.status_code == 200)
        event_id = result.json()["event_id"]
        assert attempted == [result.content]
        assert ack(client, task_id, "evt_" + "0" * 32).status_code == 409
        assert client.get(f"/v1/tasks/{task_id}").json()["result_available"]
        for _ in range(2):
            assert ack(client, task_id, event_id).json()["consumed_by"] == "ack"
        assert client.get(result_url).status_code == 410
        assert client.app.state.engine.counts == [None]


def test_unconfirmed_pull_can_retry_same_failure_event_after_ack_window(tmp_path, monkeypatch):
    now = [10.0]
    monkeypatch.setattr("app.tasks.monotonic", lambda: now[0])
    with TestClient(create_app(Settings(data_dir=tmp_path), FakeEngine)) as client:
        task_id = submit(client, b"invalid audio")
        wait_status(client, task_id)
        url = f"/v1/tasks/{task_id}/result"
        first = client.get(url)
        assert first.status_code == 200 and first.json()["error"]["code"] == "invalid_audio"
        assert client.get(url).status_code == 409
        now[0] += 31
        retry = client.get(url)
        assert retry.status_code == 200 and retry.content == first.content
        assert ack(client, task_id, retry.json()["event_id"]).status_code == 200
        assert client.get(url).status_code == 410


def test_result_size_limit_and_unknown_task_after_restart(tmp_path, audio_bytes, monkeypatch):
    monkeypatch.setattr(FakeEngine, "transcribe", lambda *args, **kwargs: {"text": "x" * (1024 * 1024)})
    settings = Settings(data_dir=tmp_path, max_task_result_mb=1)
    with TestClient(create_app(settings, FakeEngine)) as client:
        task_id = submit(client, audio_bytes)
        wait_status(client, task_id)
        result = client.get(f"/v1/tasks/{task_id}/result")
        assert result.status_code == 200 and len(result.content) < 1024
        assert result.json()["error"]["code"] == "result_unavailable"
    with TestClient(create_app(settings, FakeEngine)) as restarted:
        missing = restarted.get(f"/v1/tasks/{task_id}/result")
        assert missing.status_code == 404
        assert missing.json()["detail"] == "Task not found; tasks are not restored after a service restart"


def test_slow_pull_blocks_other_delivery_until_ack_or_retry(tmp_path, audio_bytes, monkeypatch):
    now = [10.0]
    monkeypatch.setattr("app.tasks.monotonic", lambda: now[0])
    settings = Settings(data_dir=tmp_path, max_pending_tasks=1)
    with TestClient(create_app(settings, FakeEngine)) as client:
        task_id = submit(client, audio_bytes)
        wait_status(client, task_id)
        assert client.post("/v1/tasks").status_code == 429
        url = f"/v1/tasks/{task_id}/result"
        with client.app.state.tasks.result(task_id) as body:
            now[0] += 50
            assert client.get(url).status_code == 409
        assert client.get(url).status_code == 409
        assert ack(client, task_id, json.loads(body)["event_id"]).status_code == 200
        assert client.get(url).status_code == 410
        assert submit(client, audio_bytes) != task_id
