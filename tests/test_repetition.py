import pytest

from app.repetition import trim_unsupported_repetition
from app.transcript import transcript_parts


def exhausted(text, ctc):
    return {"text": text, "ctc_text": ctc, "timestamps": [],
            "timestamp_alignment_failure": {"reason": "insufficient_ctc_frames"}}


@pytest.mark.parametrize("unit", ["继续", "802", "please", "なるほど", "明天上午我们继续讨论下周的计划"])
def test_exact_loop_preserves_surrounding_text_and_vad_bounds(unit):
    text = "好。" + unit * 180 + "。稍后开会！"
    raw = exhausted(text, "好稍后开会")
    full, rows = transcript_parts([(5000, 8000, raw)], [[5, 8, 1]], None)
    assert full == "好。稍后开会！"
    assert (rows[0].start, rows[0].end, rows[0].speaker, rows[0].stamps) == (5000, 8000, 1, [])
    assert raw["text"] == text


def test_ctc_mentions_retained_even_when_separated():
    raw = exhausted("好。" + "对" * 180 + "。再见", "对啊对")
    assert trim_unsupported_repetition(raw, 3000) == "好。对对。再见"


def test_ambiguous_run_boundaries_preserve_spoken_word_edges():
    raw = exhausted("我是在职的，" + "我是二职的，" * 160 + "我是二职", "")
    assert trim_unsupported_repetition(raw, 9250).startswith("我是在职的，")
    raw = exhausted("上山，" + "山" * 180 + "。山下见", "")
    assert trim_unsupported_repetition(raw, 3000) == "上山，。山下见"


@pytest.mark.parametrize("ctc,reason,duration", [
    (None, "insufficient_ctc_frames", 1000), ("好", "forced_alignment_exception", 1000),
    ("好", "no_aligned_tokens", 1000), ("好", "insufficient_ctc_frames", 16_000),
    ("对" * 12, "insufficient_ctc_frames", 1000), ("可" * 45, "insufficient_ctc_frames", 1000),
])
def test_uncertain_evidence_keeps_original(ctc, reason, duration):
    raw = exhausted("对" * 180, ctc)
    raw["timestamp_alignment_failure"]["reason"] = reason
    assert trim_unsupported_repetition(raw, duration) is raw["text"]


def test_valid_alignment_short_emphasis_and_large_input_survive():
    raw = exhausted("go" * 180, "")
    raw["timestamps"] = [{"token": "go"}]
    assert trim_unsupported_repetition(raw, 1000) is raw["text"]
    for text in ("对！对！对！", "1234567890" * 11, "a" * 4200):
        raw = exhausted(text, "")
        assert trim_unsupported_repetition(raw, 1000) is raw["text"]


def test_multiple_loops_keep_interjection():
    raw = exhausted("GO!" * 100 + "好。" + "802" * 100 + "。散会", "好散会")
    clean = trim_unsupported_repetition(raw, 2000)
    assert "好。" in clean and clean.endswith("。散会")
    assert "802" not in clean and "GO" not in clean


def test_noise_only_loop_creates_no_empty_segment_or_guess_at_speaker():
    raw = exhausted("零，" * 500, "")
    assert transcript_parts([(20, 9000, raw)], [], None) == ("", [])


def test_boundaries_inside_a_word_need_no_spaces_or_punctuation():
    raw = exhausted("上山" + "山" * 180 + "山下见", "")
    assert trim_unsupported_repetition(raw, 3000) == "上山山下见"
