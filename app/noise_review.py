"""Bound an optional second pass without detaching work from its inference slot."""

from dataclasses import asdict, dataclass, field
from difflib import SequenceMatcher
from functools import cache
from hashlib import file_digest
from importlib.metadata import version
from importlib.resources import as_file, files
import json
import logging
from threading import Lock
from time import monotonic

from app.audio import SAMPLE_RATE

SILERO_VERSION = "6.2.1"
SILERO_JIT_SHA256 = "e1122837f4154c511485fe0b9c64455f7b929c96fbb8d79fbdb336383ebd3720"
MAX_REVIEW_SEGMENTS = 256
MAX_REVIEW_AUDIO_MS = 900_000
MAX_REVIEW_SECONDS = 15.0
MIN_CTC_AGREEMENT = 0.35
MIN_TEXT_WITH_EMPTY_CTC = 32
logger = logging.getLogger(__name__)


class ReviewExpired(TimeoutError):
    pass


def _normalized(text):
    return "".join(char.lower() for char in text if char.isalnum())


def suspected_noise(raw):
    text = _normalized(raw["text"])
    ctc = raw.get("ctc_text")
    if len(text) < 4 or not isinstance(ctc, str):
        return False
    failure = raw.get("timestamp_alignment_failure")
    if failure:
        if not isinstance(failure, dict) or failure.get("reason") != "insufficient_ctc_frames":
            return False
        # Frame exhaustion and a genuinely empty acoustic decode can occur together.
        # Require a substantial hypothesis before asking Silero to review it.
        if ctc == "":
            return len(text) >= MIN_TEXT_WITH_EMPTY_CTC
        ctc = _normalized(ctc)
        if not ctc:
            return False
        # Even matching every CTC character would leave the generated text below the threshold.
        return 2 * len(ctc) < MIN_CTC_AGREEMENT * (len(text) + len(ctc))
    # Count agreement relative to both transcripts, including short CTC hypotheses.
    return SequenceMatcher(None, text, _normalized(ctc), autojunk=False).ratio() < MIN_CTC_AGREEMENT


@dataclass
class ReviewStats:
    first_pass_s: float
    input_segments: int
    counts: dict = field(default_factory=dict)
    audio_ms: dict = field(default_factory=dict)
    intervals: list = field(default_factory=list)
    screened_segments: int = 0
    silero_s: float = 0.0
    stop: str | None = None

    def record(self, label, duration_ms):
        self.counts[label] = self.counts.get(label, 0) + 1
        self.audio_ms[label] = self.audio_ms.get(label, 0) + duration_ms

    def emit(self, elapsed):
        logger.info("noise_review %s", json.dumps({
            **asdict(self), "elapsed_s": round(elapsed, 4),
            "overrun_s": round(max(0.0, elapsed - MAX_REVIEW_SECONDS), 4),
        }, separators=(",", ":")))


class NoiseReviewer:
    def __init__(self, has_speech):
        self._has_speech = has_speech
        self._slot = Lock()

    def review(self, chunks, clip, *, first_pass_s):
        """Check the wall deadline between operations and wait for an in-flight call to unwind."""
        started = monotonic()
        deadline = started + MAX_REVIEW_SECONDS
        stats = ReviewStats(round(first_pass_s, 4), len(chunks))
        if not self._slot.acquire(blocking=False):
            stats.stop = "busy"
            stats.emit(0)
            return chunks

        def check():
            if monotonic() >= deadline:
                raise ReviewExpired

        suppressed = set()
        try:
            for index, (start, end, raw) in enumerate(chunks):
                if monotonic() >= deadline:
                    stats.stop = "wall"
                    break
                stats.screened_segments += 1
                duration = end - start
                try:
                    suspect = suspected_noise(raw)
                except Exception as error:
                    stats.record("error_kept", duration)
                    logger.warning("Noise candidate screening failed: %s", type(error).__name__)
                    continue
                if not suspect:
                    continue
                stats.record("candidate", duration)
                if stats.stop is None:
                    if stats.counts.get("evaluated", 0) >= MAX_REVIEW_SEGMENTS:
                        stats.stop = "segments"
                    elif stats.audio_ms.get("evaluated", 0) + duration > MAX_REVIEW_AUDIO_MS:
                        stats.stop = "audio"
                    elif monotonic() >= deadline:
                        stats.stop = "wall"
                if stats.stop is not None:
                    stats.record("budget_kept", duration)
                    continue
                stats.record("evaluated", duration)
                try:
                    samples = clip.samples[start * SAMPLE_RATE // 1000:end * SAMPLE_RATE // 1000]
                    phase = monotonic()
                    try:
                        speech = self._has_speech(samples, check)
                    finally:
                        stats.silero_s += monotonic() - phase
                    check()
                    if speech:
                        status = "speech_kept"
                    else:
                        status = "suppressed"
                        suppressed.add(index)
                except ReviewExpired:
                    status = "deadline_kept"
                    stats.stop = "wall"
                except Exception as error:
                    status = "error_kept"
                    # Never log exception values, which can contain recognition text.
                    logger.warning("Noise review failed: %s", type(error).__name__)
                stats.record(status, duration)
                stats.intervals.append([start, end, status])
            if stats.screened_segments < len(chunks):
                # These were kept without candidate classification after the wall deadline.
                remainder = chunks[stats.screened_segments:]
                stats.counts["unscreened_kept"] = len(remainder)
                stats.audio_ms["unscreened_kept"] = sum(end - start for start, end, _ in remainder)
            if not suppressed:
                return chunks
            return [chunk for i, chunk in enumerate(chunks) if i not in suppressed]
        finally:
            self._slot.release()
            stats.emit(monotonic() - started)


@cache
def load_noise_reviewer():
    """Load the verified CPU model once before accepting work."""
    import torch
    from silero_vad import get_speech_timestamps

    if version("silero-vad") != SILERO_VERSION:
        raise RuntimeError("Unexpected Silero VAD package version")
    with as_file(files("silero_vad.data").joinpath("silero_vad.jit")) as path:
        with path.open("rb") as source:
            if file_digest(source, "sha256").hexdigest() != SILERO_JIT_SHA256:
                raise RuntimeError("Silero VAD weight integrity check failed")
        model = torch.jit.load(str(path), map_location="cpu").eval()

    def has_speech(samples, check):
        check()
        return bool(get_speech_timestamps(
            torch.from_numpy(samples), model, threshold=0.50, sampling_rate=SAMPLE_RATE,
            progress_tracking_callback=lambda _: check(),
        ))

    return NoiseReviewer(has_speech)
