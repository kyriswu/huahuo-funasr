from concurrent.futures import ThreadPoolExecutor
from urllib.error import HTTPError
from urllib.request import urlopen

from fastapi.testclient import TestClient
from prometheus_client.parser import text_string_to_metric_families
import pytest

from app.main import create_app
from app.settings import Settings
from test_api import FakeEngine


def test_private_metrics_listener_records_inference_slots(tmp_path, audio_bytes):
    settings = Settings(data_dir=tmp_path, metrics_port=0, api_token="configured")
    headers = {"Authorization": "Bearer configured"}
    with TestClient(create_app(settings, FakeEngine)) as client, ThreadPoolExecutor(1) as executor:
        client.headers.update(headers)
        port = client.app.state.metrics_server.server_port
        url = f"http://127.0.0.1:{port}/metrics"

        def scrape():
            with urlopen(url, timeout=2) as response:
                body = response.read().decode()
            samples = [sample for family in text_string_to_metric_families(body) for sample in family.samples]
            return body, {(sample.name, tuple(sorted(sample.labels.items()))): sample.value for sample in samples}

        assert client.get("/metrics").status_code == 404
        engine = client.app.state.engine
        engine.block = True
        future = executor.submit(client.post, "/v1/transcriptions", files={"file": ("audio.wav", audio_bytes)})
        try:
            assert engine.entered.wait(5)
            assert client.post("/v1/transcriptions", files={"file": ("audio.wav", audio_bytes)}).status_code == 429
            body, samples = scrape()
            assert samples["funasr_ready", ()] == 1
            assert samples["funasr_startup_duration_seconds", ()] >= 0
            assert samples["funasr_inference_capacity", ()] == 1
            assert samples["funasr_inference_active", ()] == 1
            assert samples["funasr_inference_rejected_total", ()] == 1
            assert "configured" not in body
        finally:
            engine.unblock.set()

        assert future.result(timeout=5).status_code == 200
        body, samples = scrape()
        assert samples["funasr_inference_active", ()] == 0
        assert samples["funasr_transcription_stage_duration_seconds_count", (("mode", "sync"), ("stage", "inference"))] == 1
        assert "测试" not in body

        with pytest.raises(HTTPError) as error:
            urlopen(f"http://127.0.0.1:{port}/v1/transcriptions", timeout=2)
        assert error.value.code == 404
