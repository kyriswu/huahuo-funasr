import pytest

from app.transcript import TranscriptPart, group_short_clauses, transcript_parts


def row(text, start, end, speaker, gap=""):
    return TranscriptPart(text, speaker, [[start, end]], gap)


def test_short_clauses_keep_speech_and_exact_timestamp_sequence():
    segments = group_short_clauses([
        row("比如说，", 0, 600, 0), row("订单是00156，", 760, 2100, 0),
        row("金额为326.50元。", 2200, 3600, 0), row("好的。", 3700, 4100, 1),
    ])
    first, second = segments
    assert first.text == "比如说，订单是00156，金额为326.50元。"
    assert first.stamps == [[0, 600], [760, 2100], [2200, 3600]]
    assert (first.start, first.end, first.speaker) == (0, 3600, 0)
    assert (second.text, second.speaker) == ("好的。", 1)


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
    (("编号12，", 0, 450, 0), ("34。", 530, 890, 0)),
    (("十二，", 0, 450, 0), ("三十四。", 530, 890, 0)),
])
def test_independent_or_uncertain_boundaries_remain(left, right):
    rows = group_short_clauses([row(*left), row(*right)])
    assert [part.text for part in rows] == [left[0], right[0]]


def test_short_clauses_across_vad_keep_the_original_separator_and_times():
    def chunk(text, start):
        return start, start + 400, {"text": text, "timestamps": [
            {"token": text, "start_time": 0, "end_time": .4}
        ]}
    text, rows = transcript_parts([chunk("比如说，", 0), chunk("订单号。", 500)], [(0, 1, 0)], None)
    assert len(rows) == 1 and rows[0].text == text == "比如说， 订单号。"
    assert rows[0].stamps == [[0, 400], [500, 900]]
