"""Nano-only integration contract for text, native CTC time and CAM++ turns."""
from copy import deepcopy
from collections import Counter
from types import SimpleNamespace

import pytest

from app.transcript import transcript_parts


def chunk(tokens, start=0, end=None):
    stamps = [dict(token=t, start_time=i*.12, end_time=i*.12+.06) for i, t in enumerate(tokens)]
    return (start, end if end is not None else start+len(tokens)*120,
            {"text": "".join(tokens), "timestamps": stamps})


def check(chunks, expected, turns=((0., 120., 0),), tokenizer=None):
    snapshot = deepcopy(chunks)
    text, rows = transcript_parts(chunks, turns, tokenizer)
    assert chunks == snapshot
    assert [(r.text, r.speaker) for r in rows] == expected
    assert "".join(text.split()) == "".join("".join(r.text.split()) for r in rows)
    pairs = [t for r in rows for t in r.stamps]
    assert all(left[1] <= right[0] for left, right in zip(pairs, pairs[1:]))
    assert all(r.start == r.stamps[0][0] and r.end == r.stamps[-1][1] for r in rows)
    return text, pairs


def test_one_vad_contains_multiple_speaker_changes_even_without_punctuation():
    data = chunk(["我", "说", "。", "你", "说", "再", "见", "！"])
    data[2]["timestamps"][2].update(start_time=.18, end_time=.18)
    turns = [(0., .2, 0), (.2, .58, 1), (.58, .96, 0)]
    text, pairs = check([data], [("我说。", 0), ("你说", 1), ("再见！", 0)], turns)
    assert text == "我说。你说再见！"
    assert len(pairs) == 8 and pairs[2] == [180, 180]


@pytest.mark.parametrize("text", [
    "编号156元。", "费用32.75元。", "温度为-3.5度。", "可选0、.5、1三档。", "注意！.5毫升",
    "订金1,299.90元。", "明早09:30出发。", "版本v2.5.1上线。", "客服电话123-4567。",
    "一百八加一百五十六。", "等一下……", "确认？！", "C++ 和 C#。", "他说：“好。”",
])
def test_native_text_preserves_numbers_symbols_and_expressive_marks(text):
    out, stamps = transcript_parts([chunk(list(text))], [(0., 30., 0)], None)
    assert out == text
    assert len([t for r in stamps for t in r.stamps]) == len(text)
    assert all(not r.text.startswith(("，", "。", "！", "？")) for r in stamps)


def test_vad_offsets_spaces_and_trailing_frame():
    source = [chunk(["Hello", "."], 1200, 1370), chunk(["The", " numbers", " are", " 1", ",", " .5", "."], 2900)]
    text, pairs = check(source, [("Hello.", 0), ("The numbers are 1, .5.", 0)])
    assert text == "Hello. The numbers are 1, .5."
    assert pairs[:3] == [[1200, 1260], [1320, 1370], [2900, 2960]]


def test_two_numbers_spoken_across_a_pause_keep_the_gap():
    text, _ = check([chunk(["20"]), chunk(["30"], 1800)], [("20", 0), ("30", 0)])
    assert text == "20 30"


def test_closing_quotes_stay_with_spoken_words():
    check([chunk(list("他说：“好。”她回答。"))], [("他说：“好。”", 0), ("她回答。", 0)])


def test_multi_id_unicode_character_remains_intact_at_a_turn():
    data = chunk(["�", "�", "好"])
    data[2]["text"] = "郗好"
    tokenizer = SimpleNamespace(encode=lambda text: [11, 12, 13],
                                encoding=SimpleNamespace(decode_with_offsets=lambda ids: ("郗好", [0,0,1])))
    text, pairs = check([data], [("郗", 0), ("好", 1)], [(0, .19, 0), (.19, .36, 1)], tokenizer)
    assert text == "郗好" and len(pairs) == 3


@pytest.mark.parametrize(("left", "right"), [
    (.3, .2), (.05, .2), (-.1, .3), (.2, .661),
    (.2, float("nan")), (.2, float("inf")), (.2, 1e308),
])
def test_invalid_token_falls_back_for_its_vad_interval_only(left, right):
    chunks = [chunk(["好。"], 0, 200), chunk(["接", "着。"], 200, 800), chunk(["再见。"], 800, 1000)]
    chunks[1][2]["timestamps"][1].update(start_time=left, end_time=right)
    counts = Counter()
    text, rows = transcript_parts(chunks, [(0., .5, 0), (.5, 1., 1)], None, counts)
    assert text == "好。 接着。 再见。"
    assert [(r.text, r.start, r.end, r.speaker, r.stamps) for r in rows] == [
        ("好。", 0, 60, 0, [[0, 60]]),
        ("接着。", 200, 800, None, []),
        ("再见。", 800, 860, 1, [[800, 860]]),
    ]
    assert counts == {"invalid_ctc_timestamps": 1}


def test_one_frame_of_ctc_padding_still_uses_token_times():
    data = chunk(["好。"], 200, 800)
    data[2]["timestamps"][0].update(start_time=.5, end_time=.66)
    _, rows = transcript_parts([data], [(0., 1., 0)], None)
    assert rows[0].stamps == [[700, 800]]


@pytest.mark.parametrize(("raw", "turns", "speaker"), [
    ({"text": "继续。", "timestamps": []}, [(0., 1., 0)], 0),
    ({"text": "继续。", "timestamps": None}, [(0., .5, 0), (.5, 1., 1)], None),
    ({"text": "继续。"}, [(0., .2, 0), (.8, 1., 1)], None),
])
def test_missing_ctc_preserves_text_and_segment_bounds(raw, turns, speaker):
    chunks = [chunk(["好。"], 0, 200), (200, 800, raw), chunk(["再见。"], 800, 1000)]
    text, rows = transcript_parts(chunks, turns, None)
    assert text == "好。 继续。 再见。"
    assert [(row.start, row.end) for row in rows] == [(0, 60), (200, 800), (800, 860)]
    assert rows[1].speaker == speaker
    assert [row.stamps for row in rows] == [[[0, 60]], [], [[800, 860]]]


def test_no_speaker_intervals_cannot_be_silently_labelled_as_speaker_zero():
    with pytest.raises(RuntimeError, match="CAM"):
        transcript_parts([chunk(["语音"])], [], None)


def test_silence_and_punctuation_only_are_not_speakers():
    assert transcript_parts([], [], None) == ("", [])
    assert transcript_parts([chunk(["。","，"])], [(0, 1, 0)], None) == ("", [])


def test_native_punctuation_cleanup_does_not_discard_times():
    text, times = check([chunk(list("。好，，继续。。，"))], [("好，继续。", 0)])
    assert text == "好，继续。" and len(times) == 9


def test_space_before_new_speaker_does_not_shift_the_spoken_midpoint():
    data = chunk(["Hello", " ", "world"])
    check([data], [("Hello", 0), ("world", 1)], [(0, .24, 0), (.24, .36, 1)])


def test_timing_cannot_go_backwards_between_vad_intervals():
    with pytest.raises(RuntimeError, match="overlap"):
        transcript_parts([chunk(["one"], 100), chunk(["two"], 120)], [(0, 1, 0)], None)
