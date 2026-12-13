from concurrent.futures import ThreadPoolExecutor
from threading import Event

import numpy as np
import pytest

from app.audio import AudioClip
from app import noise_review as review
from app.settings import Settings


def fixture_chunks(lengths):
    chunks = []
    start = 0
    for duration in lengths:
        end = start + duration
        chunks.append((start, end, {"text": "测试背景声音", "ctc_text": "", "timestamps": []}))
        start = end
    return chunks, AudioClip(np.zeros(start * 16, dtype=np.float32))


def test_ctc_agreement_protects_short_supported_speech_and_missing_alignment():
    assert not review.suspected_noise({"text": "嗯，到时候。", "ctc_text": "到"})
    assert not review.suspected_noise({"text": "测试背景声音"})
    assert not review.suspected_noise({"text": "测试背景声音", "ctc_text": "",
                                       "timestamp_alignment_failure": {"reason": "no_frames"}})
    assert not review.suspected_noise({"text": "声音", "ctc_text": ""})
    assert review.suspected_noise({"text": "测试背景声音", "ctc_text": ""})


@pytest.mark.parametrize("has_speech", [False, True])
def test_ctc_frame_exhaustion_with_excess_text_is_reviewed(has_speech):
    chunks, clip = fixture_chunks([14_880])
    chunks[0][2].update(
        text="错误内容" * 149 + "重复",
        ctc_text="检查该片段是否出现明显异常的输出",
        timestamp_alignment_failure={"reason": "insufficient_ctc_frames"},
    )
    checked = []

    def detect_speech(samples, check):
        checked.append(len(samples))
        return has_speech

    result = review.NoiseReviewer(detect_speech).review(chunks, clip, first_pass_s=0)
    assert checked == [len(clip.samples)]
    if has_speech:
        assert result is chunks
    else:
        assert result == []


@pytest.mark.parametrize(("reason", "ctc_text"), [
    ("insufficient_ctc_frames", "请确认订单编号 A908"),
    ("insufficient_ctc_frames", "..."),
    ("forced_alignment_exception", "你好"),
])
def test_ctc_frame_exhaustion_requires_acoustic_text_and_a_large_length_gap(reason, ctc_text):
    assert not review.suspected_noise({
        "text": "请确认订单编号 A908",
        "ctc_text": ctc_text,
        "timestamp_alignment_failure": {"reason": reason},
    })


@pytest.mark.parametrize("has_speech", [False, True])
def test_excess_text_with_empty_ctc_is_reviewed_without_a_repetition_rule(has_speech):
    chunks, clip = fixture_chunks([9000])
    chunks[0][2].update(
        text="请把这份尚未确认的资料交给负责项目进度的同事明天下午开会前完成核对",
        timestamp_alignment_failure={"reason": "insufficient_ctc_frames"},
    )
    calls = []

    def detect_speech(samples, check):
        calls.append(samples.size)
        return has_speech

    result = review.NoiseReviewer(detect_speech).review(chunks, clip, first_pass_s=0)
    assert calls == [clip.samples.size]
    if has_speech:
        assert result is chunks
    else:
        assert result == []


@pytest.mark.parametrize(("text", "ctc", "reason"), [
    ("声" * 31, "", "insufficient_ctc_frames"),
    ("声" * 80, None, "insufficient_ctc_frames"),
    ("声" * 80, "...", "insufficient_ctc_frames"),
    ("声" * 80, "", "forced_alignment_exception"),
])
def test_empty_ctc_frame_exhaustion_protects_short_text_and_unreliable_diagnostics(text, ctc, reason):
    assert not review.suspected_noise({
        "text": text, "ctc_text": ctc, "timestamp_alignment_failure": {"reason": reason},
    })


@pytest.mark.parametrize(("lengths", "admitted"), [([700] * 263, 256), ([30_000] * 32, 30)])
def test_review_limits_calls_and_keeps_original_unprocessed_chunks(lengths, admitted):
    chunks, clip = fixture_chunks(lengths)
    calls = []

    def no_speech(samples, check):
        calls.append(len(samples))
        return False

    output = review.NoiseReviewer(no_speech).review(chunks, clip, first_pass_s=0)
    assert len(calls) == admitted
    assert all(new is old for new, old in zip(output, chunks[admitted:], strict=True))


def test_speech_keeps_original_chunk_including_timing_and_alignment():
    chunks, clip = fixture_chunks([800, 900])
    decisions = iter([False, True])
    reviewer = review.NoiseReviewer(lambda samples, check: next(decisions))
    result = reviewer.review(chunks, clip, first_pass_s=0)
    assert len(result) == 1
    assert result[0] is chunks[1]


def test_expired_call_drains_before_return_and_next_task_can_review(monkeypatch):
    chunks, clip = fixture_chunks([900, 900])
    entered, release = Event(), Event()
    clock = [0]
    monkeypatch.setattr(review, "monotonic", lambda: clock[0])

    def no_speech(samples, check):
        entered.set()
        assert release.wait(3)
        return False

    reviewer = review.NoiseReviewer(no_speech)
    with ThreadPoolExecutor(max_workers=1) as executor:
        out = executor.submit(reviewer.review, chunks, clip, first_pass_s=0)
        try:
            assert entered.wait(2)
            clock[0] = 15.2
            assert not out.done()
            assert reviewer.review(chunks, clip, first_pass_s=0) is chunks
        finally:
            release.set()
        assert out.result(timeout=2) is chunks
    assert reviewer.review(chunks, clip, first_pass_s=0) == []


def test_review_error_keeps_first_result_and_other_candidates_can_continue():
    chunks, clip = fixture_chunks([900, 900])
    calls = iter([True, False])

    def no_speech(samples, check):
        if next(calls):
            raise RuntimeError("internal error")
        return False

    result = review.NoiseReviewer(no_speech).review(chunks, clip, first_pass_s=0)
    assert len(result) == 1
    assert result[0] is chunks[0]


def test_noise_review_is_opt_in_and_gpu_only(monkeypatch):
    monkeypatch.delenv("NOISE_REVIEW", raising=False)
    monkeypatch.setenv("DEVICE", "cuda:0")
    assert Settings.from_env().noise_review is False
    monkeypatch.setenv("NOISE_REVIEW", "1")
    assert Settings.from_env().noise_review is True
    monkeypatch.setenv("DEVICE", "cpu")
    with pytest.raises(ValueError, match="requires CUDA"):
        Settings.from_env()
