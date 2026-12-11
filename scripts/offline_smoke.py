#!/usr/bin/env python3
"""Exercise real HTTP inference using baked public samples, including a restart.

Run with: docker run --rm --network none --entrypoint python IMAGE scripts/offline_smoke.py
Add --gpus all for a GPU image.
The script starts its own localhost-only server and cleans up its private test gallery.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import re
import secrets
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unicodedata
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
import wave
from itertools import groupby


def join_wavs(parts: list[bytes], gap_ms: int = 500) -> bytes:
    output = io.BytesIO()
    with wave.open(output, "wb") as target:
        target.setnchannels(1)
        target.setsampwidth(2)
        target.setframerate(16000)
        for content in parts:
            with wave.open(io.BytesIO(content), "rb") as source:
                assert (source.getnchannels(), source.getsampwidth(), source.getframerate()) == (1, 2, 16000)
                target.writeframes(source.readframes(source.getnframes()))
            target.writeframes(b"\0" * (32 * gap_ms))
    return output.getvalue()


def silent_wav() -> bytes:
    output = io.BytesIO()
    with wave.open(output, "wb") as target:
        target.setnchannels(1)
        target.setsampwidth(2)
        target.setframerate(16000)
        target.writeframes(b"\0" * 16000 * 2 * 4)
    return output.getvalue()


def assert_timed_transcript(transcript: dict) -> None:
    """Check the actual output from the locked public speech samples."""
    segments = transcript["segments"]
    assert transcript["text"].strip() and transcript["timestamps_ms"] and segments, transcript
    assert not re.search(r"[，,。；;、]\s*[，,。；;、！？!?]|(?<!\.)\.\.(?!\.)", transcript["text"])
    assert "".join(transcript["text"].split()) == "".join(
        "".join(segment["text"].split()) for segment in segments
    )
    last_end = 0
    limit = round(transcript["duration_seconds"] * 1000)
    assert transcript["timestamps_ms"] == [t for row in segments for t in row["timestamps_ms"]]
    for segment in segments:
        text = segment["text"].strip()
        assert any(not c.isspace() and not unicodedata.category(c).startswith("P") for c in text), segment
        assert not re.match(r"^[，,。！？!?、；;：:]|^\.(?![.\d])", text), segment
        start, end = segment["start_ms"], segment["end_ms"]
        assert last_end <= start <= end <= limit, segment
        stamps = segment["timestamps_ms"]
        assert stamps and stamps == sorted(stamps), segment
        assert all(start <= a <= b <= end for a, b in stamps), segment
        last_end = end
    assert {segment["speaker_id"] for segment in segments} == {
        speaker["speaker_id"] for speaker in transcript["speakers"]
    }


def multipart(files: dict[str, bytes], fields: dict) -> tuple[bytes, str]:
    boundary = "funasr-" + secrets.token_hex(12)
    chunks = []
    for key, value in fields.items():
        chunks.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{key}"\r\n\r\n{value}\r\n'.encode())
    for key, value in files.items():
        chunks.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{key}"; filename="sample.wav"\r\nContent-Type: audio/wav\r\n\r\n'.encode())
        chunks.extend([value, b"\r\n"])
    chunks.append(f"--{boundary}--\r\n".encode())
    return b"".join(chunks), f"multipart/form-data; boundary={boundary}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    root = Path(os.getenv("MODEL_ROOT", "/opt/models"))
    examples = root / "speaker" / "examples"
    first = (examples / "speaker1_a_cn_16k.wav").read_bytes()
    other_text_same_person = (examples / "speaker1_b_cn_16k.wav").read_bytes()
    other_person = (examples / "speaker2_a_cn_16k.wav").read_bytes()
    # Repeat these short public samples to exceed the minimum effective speech requirement.
    reference = join_wavs([first, first])
    positive = join_wavs([other_text_same_person, other_text_same_person])
    negative = join_wavs([other_person, other_person])
    conversation = join_wavs([first, other_person, other_text_same_person, other_person])
    token = secrets.token_hex(24)
    callback_secret = secrets.token_hex(24)
    deliveries = []

    class CallbackReceiver(BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            event = json.loads(body)
            stamp, event_id = self.headers["X-FunASR-Timestamp"], self.headers["X-FunASR-Event-Id"]
            signed = f"{stamp}.{event_id}.".encode() + body
            expected = "v1=" + hmac.new(callback_secret.encode(), signed, hashlib.sha256).hexdigest()
            if (hmac.compare_digest(self.headers["X-FunASR-Signature"], expected)
                    and abs(time.time() - int(stamp)) < 300 and event["event_id"] == event_id):
                deliveries.append((self.path, event))
                self.send_response(503 if self.path == "/unavailable" else 204)
            else:
                self.send_response(400)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, *args):
            pass

    report = {"checks": [], "device": os.getenv("DEVICE", "cuda:0")}
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    base = f"http://127.0.0.1:{port}"

    def request(path, files=None, fields=None, method=None, expected=200, auth=token, json_body=None):
        headers = {"Authorization": f"Bearer {auth}"}
        body = None
        if files is not None:
            body, content_type = multipart(files, fields or {})
            headers["Content-Type"] = content_type
        if json_body is not None:
            body = json.dumps(json_body).encode()
            headers["Content-Type"] = "application/json"
        operation = Request(base + path, data=body, headers=headers, method=method)
        try:
            with urlopen(operation, timeout=600) as response:
                status, data = response.status, json.load(response)
        except HTTPError as error:
            with error:
                status, data = error.code, json.load(error)
        assert status == expected, f"{path}: expected {expected}, got {status}: {data}"
        return data

    def wait_for_callback(task_id, callback_status):
        deadline = time.monotonic() + 600
        while time.monotonic() < deadline:
            status = request(f"/v1/tasks/{task_id}")
            if status["callback"]["status"] == callback_status:
                assert status["callback"]["attempts"] == 1 and "result" not in status
                return status
            time.sleep(0.1)
        raise TimeoutError(f"Task {task_id} did not reach callback status {callback_status}")

    data_parent = Path(os.getenv("DATA_DIR", "/data"))
    data_parent.mkdir(parents=True, exist_ok=True)
    with (tempfile.TemporaryDirectory(prefix="funasr-smoke-", dir=data_parent) as workspace,
          ThreadingHTTPServer(("127.0.0.1", 0), CallbackReceiver) as receiver):
        log_path = Path(workspace) / "server.log"
        process = None
        log = log_path.open("w")
        callback_origin = f"http://127.0.0.1:{receiver.server_port}"
        environment = {
            **os.environ, "API_TOKEN": token, "DATA_DIR": workspace,
            "CALLBACK_SECRET": callback_secret, "CALLBACK_ALLOWED_ORIGINS": callback_origin,
        }

        def start_server():
            child = subprocess.Popen(
                [sys.executable, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", str(port), "--no-access-log"],
                env=environment, stdout=log, stderr=subprocess.STDOUT,
            )
            deadline = time.monotonic() + 600
            while time.monotonic() < deadline:
                if child.poll() is not None:
                    raise RuntimeError("Server failed to start:\n" + log_path.read_text()[-12000:])
                try:
                    ready = request("/readyz")
                    assert ready["device"] == report["device"], ready
                    assert ready["asr_model"] == "Fun-ASR-Nano-2512", ready
                    assert isinstance(ready["max_concurrency"], int) and ready["max_concurrency"] >= 1, ready
                    report["max_concurrency"] = ready["max_concurrency"]
                    return child
                except (URLError, TimeoutError, ConnectionError):
                    time.sleep(0.5)
            child.kill()
            child.wait()
            raise TimeoutError("Model startup exceeded 600 seconds")

        def stop_server(child):
            if child is not None and child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()

        receiver_thread = threading.Thread(target=receiver.serve_forever, daemon=True)
        receiver_thread.start()
        try:
            process = start_server()
            report["checks"].append("local_model_startup")
            print("Models ready; exercising real inference", flush=True)
            request("/v1/voiceprints", expected=401, auth="wrong")
            request("/v1/voiceprints/alice", {"file": reference}, {"name": "Alice"}, expected=201)
            request("/v1/voiceprints/bob", {"file": negative}, {"name": "Bob"}, expected=201)
            report["checks"].extend(["authentication", "enrollment"])
            same = request("/v1/voiceprints/verify", {"reference": reference, "query": positive})
            different = request("/v1/voiceprints/verify", {"reference": reference, "query": negative})
            report["verification_positive"] = same
            report["verification_negative"] = different
            assert same["same_speaker"] and not different["same_speaker"], (same, different)
            report["checks"].extend(["same_speaker_different_utterance", "different_speaker_rejected"])
            identity = request("/v1/voiceprints/identify", {"file": positive})
            assert identity["speaker_id"] == "alice", identity
            report["identification"] = identity
            report["checks"].append("one_to_many_identification")
            transcript = request("/v1/transcriptions", {"file": conversation}, {"speaker_count": 2, "identify_speakers": "true"})
            assert_timed_transcript(transcript)
            assert len(transcript["speakers"]) == 2, transcript
            assert {speaker["voiceprint"]["speaker_id"] for speaker in transcript["speakers"]} == {"alice", "bob"}, transcript
            fast = join_wavs([first, other_person, other_text_same_person, other_person], gap_ms=50)
            rapid = request("/v1/transcriptions", {"file": fast}, {"speaker_count": 2, "identify_speakers": "true"})
            for sample in (transcript, rapid):
                assert_timed_transcript(sample)
                ids = {s["speaker_id"]: s["voiceprint"]["speaker_id"] for s in sample["speakers"]}
                turns = [ids[key] for key, _ in groupby(row["speaker_id"] for row in sample["segments"])]
                assert turns == ["alice", "bob", "alice", "bob"], sample
            report["checks"].append("speaker_order_at_500ms_and_50ms_gaps")
            report["transcription"] = transcript
            report["checks"].extend(["asr_with_timestamps", "two_speaker_diarization_known_count", "transcription_identity_mapping"])
            automatic = request("/v1/transcriptions", {"file": reference})
            assert_timed_transcript(automatic)
            report["automatic_speaker_count"] = len(automatic["speakers"])
            report["checks"].append("automatic_count_after_explicit_count")
            longer = root / "vad" / "example" / "vad_example.wav"
            lecture = request("/v1/transcriptions", {"file": longer.read_bytes()})
            assert_timed_transcript(lecture)
            report["checks"].append("readable_timed_text_on_short_and_long_speech")
            silence = silent_wav()
            quiet = request("/v1/transcriptions", {"file": silence})
            assert not quiet["text"] and not quiet["segments"], quiet
            request("/v1/voiceprints/identify", {"file": silence}, expected=422)
            request("/v1/transcriptions", {"file": b"invalid audio"}, expected=422)
            report["checks"].extend(["silence_handling", "invalid_audio_handling"])
            receipt = request("/v1/tasks", {"file": reference}, {"callback_url": callback_origin + "/completed"}, expected=202)
            assert "result" not in receipt
            task_id = receipt["task_id"]
            assert wait_for_callback(task_id, "delivered")["consumed_by"] == "callback"
            request(f"/v1/tasks/{task_id}/result", expected=410)
            completed = deliveries[0][1]
            assert completed["task_id"] == task_id
            assert completed["event"] == "task.succeeded"
            assert_timed_transcript(completed["result"])

            receipt = request("/v1/tasks", {"file": b"invalid audio"}, {"callback_url": callback_origin + "/failed"}, expected=202)
            task_id = receipt["task_id"]
            assert wait_for_callback(task_id, "delivered")["consumed_by"] == "callback"
            failed = deliveries[1][1]
            assert failed["event"] == "task.failed" and failed["error"]["code"] == "invalid_audio"

            receipt = request("/v1/tasks", {"file": reference}, {"callback_url": callback_origin + "/unavailable"}, expected=202)
            task_id = receipt["task_id"]
            assert wait_for_callback(task_id, "failed")["result_available"]
            result_path = f"/v1/tasks/{task_id}/result"
            fallback = request(result_path)
            assert fallback["event"] == "task.succeeded"
            assert_timed_transcript(fallback["result"])
            request(result_path, expected=409)
            for _ in range(2):
                confirmed = request(f"/v1/tasks/{task_id}/ack", json_body={"event_id": fallback["event_id"]})
                assert confirmed["acknowledged"] and confirmed["consumed_by"] == "ack"
            request(result_path, expected=410)
            assert deliveries == [("/completed", completed), ("/failed", failed), ("/unavailable", fallback)]
            report["checks"].extend(["signed_success_callback", "signed_failure_callback", "confirmed_callback_clears_result",
                                     "callback_failure_query_fallback", "pull_waits_for_ack", "ack_is_idempotent"])
            if report["max_concurrency"] > 1:
                with ThreadPoolExecutor(max_workers=2) as executor:
                    parallel = [executor.submit(request, "/v1/transcriptions", {"file": sample})
                                for sample in (reference, negative)]
                    assert all(item.result()["text"].strip() for item in parallel)
                report["checks"].append("parallel_transcriptions")
            stop_server(process)
            process = start_server()
            persisted = request("/v1/voiceprints")["voiceprints"]
            assert {item["speaker_id"] for item in persisted} == {"alice", "bob"}
            again = request("/v1/voiceprints/identify", {"file": positive})
            assert again["speaker_id"] == "alice"
            retried = request("/v1/transcriptions", {"file": conversation}, {"speaker_count": 2})
            assert retried["text"].strip() and len(retried["speakers"]) == 2, retried
            report["checks"].extend(["gallery_persistence_after_process_restart", "transcription_after_process_restart"])
        except Exception:
            print(log_path.read_text()[-16000:], file=sys.stderr)
            raise
        finally:
            stop_server(process)
            receiver.shutdown()
            receiver_thread.join()
            log.close()
    report["status"] = "passed"
    try:
        hardware = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10, check=False,
        )
        report["hardware"] = hardware.stdout.strip()
    except OSError:
        pass
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
