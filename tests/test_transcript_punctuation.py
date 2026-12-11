"""Contract tests for SenseVoice + CT-Transformer results at the service boundary."""

from contextlib import nullcontext
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from app.audio import AudioClip
from app.engine import SpeechEngine
from app.settings import Settings


def transcribe(data, records=None):
    snapshot = deepcopy(data)
    engine = SpeechEngine.__new__(SpeechEngine)
    engine.settings = Settings()
    engine.torch = SimpleNamespace(inference_mode=nullcontext)
    engine.pipeline = SimpleNamespace(generate=lambda **kwargs: [data])
    result = engine.transcribe(AudioClip(np.zeros(16000 * 10, dtype=np.float32)), None, records, 0.5)
    assert data == snapshot
    return result


def sdk_result(*parts, source=None, step_ms=60):
    # Each part is (native slice, CT suffix, CAM++ label). Punctuation gets
    # its own timestamp in SenseVoice, unlike punctuation inserted by CT.
    rows, stamps, words = [], [], []
    for native, suffix, speaker in parts:
        tokens = [c for c in native if not c.isspace()]
        times = [[i * step_ms, i * step_ms + 40] for i in range(len(words), len(words) + len(tokens))]
        rows.append(dict(text=native + suffix, raw_text=native, timestamp=times, spk=speaker,
                         start=times[0][0], end=times[-1][1]))
        stamps.extend(times)
        words.extend(tokens)
    source = source if source is not None else "".join(row["raw_text"] for row in rows)
    return dict(text="".join(row["text"] for row in rows), raw_text="<|zh|><|withitn|>" + source,
                words=words, timestamp=stamps, sentence_info=rows)


def assert_rows(result, original, expected):
    rows = result["segments"]
    assert [(row["text"], row["speaker_id"]) for row in rows] == [
        (text, f"speaker_{speaker}") for text, speaker in expected]
    assert result["timestamps_ms"] == original["timestamp"]
    assert [t for row in rows for t in row["timestamps_ms"]] == [
        t for row in original["sentence_info"] for t in row["timestamp"]]
    assert "".join(result["text"].split()) == "".join("".join(r["text"].split()) for r in rows)
    for row in rows:
        assert row["start_ms"] == row["timestamps_ms"][0][0]
        assert row["end_ms"] == row["timestamps_ms"][-1][1]


def test_native_punctuation_wins_at_speaker_turns_and_orphan_rows(vector):
    data = sdk_result(("预算通过", "，", 0), ("。下一项", "。", 1), ("？", "，", 2),
                      ("等一下，", "，", 0), ("我来", "。", 0), ("。", "", 0))
    data["spk_embedding_center"] = [vector.tolist(), np.roll(vector, 1).tolist()]
    result = transcribe(data, [{"speaker_id": "guest", "name": "Guest", "embedding": vector}])
    assert result["text"] == "预算通过。下一项？等一下，我来。"
    assert_rows(result, data, [("预算通过。", 0), ("下一项？", 1), ("等一下，我来。", 0)])
    assert [s["speaker_id"] for s in result["speakers"]] == ["speaker_0", "speaker_1"]
    assert result["speakers"][0]["voiceprint"]["speaker_id"] == "guest"
    assert not result["speakers"][1]["voiceprint"]["matched"]


@pytest.mark.parametrize(("left", "right"), [
    ("单号是4", "823567"), ("费用为32", ".75元"), ("费用为32.", "75元"),
    ("折扣1", ",299.90元"), ("明早09", ":30出发"), ("版本v2.", "5.1上线"),
    ("温度为-", "3.5度"), ("比率为.", "75"), ("客服电话是123-", "4567"),
])
def test_ct_must_not_cut_a_native_number(left, right):
    data = sdk_result((left, ",", 1), (right, "。", 1))
    result = transcribe(data)
    assert_rows(result, data, [(left + right + "。", 1)])


def test_do_not_merge_distinct_numbers_or_cross_speakers():
    data = sdk_result(("编号12", "，", 0), ("34", "。", 0), ("答案5", "。", 0), ("6", "。", 1),
                      source="编号12 34答案56")
    result = transcribe(data)
    assert_rows(result, data, [("编号12，", 0), ("34。", 0), ("答案5", 0), ("6。", 1)])
    assert result["text"] == "编号12， 34。答案56。"


def test_keep_native_list_punctuation_quotes_ellipsis_and_english_spacing():
    text = "他说：“确认？！”订单12、34，金额1,234.50元……"
    data = sdk_result((text, "。", 0), ("All set", ",", 1), ("thank you.", ".", 1),
                      source=text + " All set thank you.")
    result = transcribe(data)
    assert result["text"] == text + " All set, thank you."
    assert_rows(result, data, [(text, 0), ("All set,", 1), ("thank you.", 1)])


def test_no_native_punctuation_keeps_ct_segmentation():
    data = sdk_result(("你好", "，", 1), ("明天见", "。", 0))
    result = transcribe(data)
    assert result["text"] == "你好，明天见。"
    assert_rows(result, data, [("你好，", 1), ("明天见。", 0)])


def test_no_speech_from_just_punctuation():
    data = sdk_result(("。", "，", 0), ("，", "。", 1))
    result = transcribe(data)
    assert result["text"] == ""
    assert result["segments"] == result["speakers"] == []
    assert result["timestamps_ms"] == data["timestamp"]


def test_native_and_legacy_duplicate_marks_do_not_survive_cleanup():
    data = sdk_result(("。时间到了， ，", "。", 0), ("可以开始", "。", 0), ("。，", "，", 0),
                      ("，准备好了吗？?", "。", 1), ("好！", "", 0))
    expected = [("时间到了，可以开始。", 0), ("准备好了吗？", 1), ("好！", 0)]
    assert_rows(transcribe(data), data, expected)
    # No reliable pre-punctuation text: repair obvious artifacts, but never infer
    # a number by deleting a separator from the published text.
    legacy = sdk_result(("时间到了，", "，", 0), ("。可以开始。", "。", 1), ("，", "", 1))
    del legacy["raw_text"]
    for item in legacy["sentence_info"]:
        del item["raw_text"]
    assert_rows(transcribe(legacy), legacy, [("时间到了。", 0), ("可以开始。", 1)])


def test_english_space_follows_the_moved_stop_and_word_timing_is_preserved():
    data = sdk_result(("Ready", ".", 0), (". Let's go", "!", 1))
    data["words"] = ["Ready", ".", "Let's", "go"]
    data["timestamp"] = [[30, 230], [240, 300], [340, 570], [670, 790]]
    for item, times in zip(data["sentence_info"], (data["timestamp"][:1], data["timestamp"][1:])):
        item.update(timestamp=times, start=times[0][0], end=times[-1][1])
    result = transcribe(data)
    assert result["text"] == "Ready. Let's go!"
    assert_rows(result, data, [("Ready.", 0), ("Let's go!", 1)])
    assert result["segments"][1]["start_ms"] == 340


def test_unknown_alignment_does_not_consume_a_word_timestamp_or_fuse_numbers():
    data = sdk_result(("票号78", "，", 1), ("，90", "。", 1), source="票号78，90")
    # This backend grouped punctuation with the next token. It cannot be moved separately.
    data["sentence_info"][1]["timestamp"] = [[240, 340], [360, 400]]
    result = transcribe(data)
    assert_rows(result, data, [("票号78，", 1), ("90。", 1)])
    assert result["segments"][1]["start_ms"] == 240


def test_vad_boundaries_are_not_digits_and_unmatched_rows_are_conservative():
    data = sdk_result(("8", "，", 0), ("10", "。", 0), source="8 <|zh|><|withitn|>10")
    assert_rows(transcribe(data), data, [("8，", 0), ("10。", 0)])
    data["raw_text"] = "错误的对齐文本"
    assert_rows(transcribe(data), data, [("8，", 0), ("10。", 0)])


def test_punctuation_only_at_start_is_not_a_speaker():
    data = sdk_result(("。", "，", 1), ("开场", "。", 0))
    result = transcribe(data)
    assert_rows(result, data, [("开场。", 0)])
    assert result["speakers"] == [{"speaker_id": "speaker_0"}]


def test_move_leading_marks_separated_by_space_and_keep_leading_decimals():
    data = sdk_result(("开始", "，", 0), ("， 。继续", "。", 1), ("，.5秒", "。", 0))
    result = transcribe(data)
    assert_rows(result, data, [("开始。", 0), ("继续，", 1), (".5秒。", 0)])
    assert result["segments"][1]["start_ms"] == data["timestamp"][4][0]


def test_segmentless_and_token_list_fallbacks():
    assert transcribe({"text": "<|zh|>好。。", "raw_text": "<|zh|>好。"})["text"] == "好。"
    data = {"text": "Welcome back.", "raw_text": "Welcome back.",
            "sentence_info": [{"text": ["Welcome", "back."], "start": 100, "end": 350, "spk": 0}]}
    assert transcribe(data)["text"] == "Welcome back."


def test_joined_clauses_preserve_native_spacing():
    data = sdk_result(("今天，", "", 0), ("Hello。", "", 0), source="今天， Hello。")
    result = transcribe(data)
    assert result["text"] == "今天， Hello。"
    assert_rows(result, data, [("今天， Hello。", 0)])


def test_numbers_use_the_original_recognition_without_a_second_pass():
    text = "12月18日到货18件，单价18元，订单号0018，另有一百八件。"
    data = sdk_result((text, "", 0), step_ms=120)
    result = transcribe(data)
    assert result["text"] == text
    assert_rows(result, data, [(text, 0)])
