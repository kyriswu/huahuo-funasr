from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest

from app.audio import AudioClip
from app.engine import SpeechEngine
from app.settings import Settings


def transcribe(*parts):
    sentences = []
    for text, start, end, speaker in parts:
        item = {"text": text, "start": start, "end": end, "timestamp": [[start, end]]}
        if speaker is not None:
            item["spk"] = speaker
        sentences.append(item)
    raw = {"text": "".join(p[0] for p in parts), "sentence_info": sentences,
           "timestamp": [[a, b] for _, a, b, _ in parts]}
    engine = SpeechEngine.__new__(SpeechEngine)
    engine.settings = Settings()
    engine.torch = SimpleNamespace(inference_mode=nullcontext)
    engine.pipeline = SimpleNamespace(generate=lambda **kwargs: [raw])
    return engine.transcribe(AudioClip(np.zeros(16000 * 15, dtype=np.float32)), None, None, 0.5)


def test_short_clauses_keep_speech_and_exact_timestamp_sequence():
    result = transcribe(("比如说，", 0, 600, 0), ("订单是00156，", 760, 2100, 0),
                        ("金额为326.50元。", 2200, 3600, 0), ("好的。", 3700, 4100, 1))
    first, second = result["segments"]
    assert first == {"text": "比如说，订单是00156，金额为326.50元。", "start_ms": 0, "end_ms": 3600,
                     "timestamps_ms": [[0, 600], [760, 2100], [2200, 3600]], "speaker_id": "speaker_0"}
    assert second["text"] == "好的。" and second["speaker_id"] == "speaker_1"
    assert first["text"] + second["text"] == result["text"]
    assert first["timestamps_ms"] + second["timestamps_ms"] == result["timestamps_ms"]


@pytest.mark.parametrize("left,right", [
    (("好。", 0, 400, 0), ("下一项。", 500, 900, 0)),
    (("确认吗？", 0, 400, 0), ("可以。", 500, 900, 0)),
    (("我觉得，", 0, 400, 0), ("可以。", 500, 900, 1)),
    (("我觉得，", 0, 400, None), ("可以。", 500, 900, None)),
    (("我觉得，", 0, 400, 0), ("可以。", 1350, 1700, 0)),
    (("第一，", 0, 400, 0), ("内容。", 350, 900, 0)),
    (("第一，", 0, 400, 0), ("内容。", 500, 13200, 0)),
    (("第一，", 0, 400, 0), ("较长的内容" * 12 + "。", 500, 7500, 0)),
    (("Hello,", 0, 400, 0), ("world.", 500, 900, 0)),
])
def test_independent_or_uncertain_boundaries_remain(left, right):
    rows = transcribe(left, right)["segments"]
    assert [r["text"] for r in rows] == [left[0], right[0]]


def test_independent_numbers_stay_in_their_own_rows():
    result = transcribe(("编号12，", 0, 450, 0), ("34。", 530, 890, 0))
    assert [row["text"] for row in result["segments"]] == ["编号12，", "34。"]
