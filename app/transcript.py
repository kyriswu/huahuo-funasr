"""Bind Nano's native text and CTC timing to CAM++ turns before splitting sentences."""

from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass
import re
import unicodedata

from app.repetition import trim_aligned_repetition, trim_unsupported_repetition


@dataclass
class TranscriptPart:
    text: str
    speaker: int | None
    stamps: list[list[int]]
    gap: str = ""
    interval: tuple[int, int] | None = None

    @property
    def start(self):
        return self.interval[0] if self.interval is not None else self.stamps[0][0]

    @property
    def end(self):
        return self.interval[1] if self.interval is not None else self.stamps[-1][1]


# A CTC frame is 60 ms. Padding the final frame may extend it beyond the VAD cut.
_FRAME_MS = 60
_CLOSERS = "”’」』》】）)]\"'"
_END = re.compile(r"[。！？!?；;]|(?<!\.)\.(?![.\d])")
_REPEATED = re.compile(r"[。，、,]{2,}")
_LEADING = re.compile(r"^(?:[。，、,；;：:！？!?]|\.(?![.\d]))+\s*")
_ALIGNMENT_FAILURES = {"insufficient_ctc_frames", "forced_alignment_exception", "no_aligned_tokens"}
_ALIGNMENT_ERRORS = {"AssertionError", "IndexError", "RuntimeError", "TypeError", "ValueError", "NotImplementedError"}


def _offsets(text, values, tokenizer):
    tokens = [v["token"] for v in values]
    if "".join(tokens) == text:
        offsets = [0]
        for token in tokens:
            offsets.append(offsets[-1] + len(token))
        return offsets
    # A rare UTF-8 character can span multiple BPE ids, each decoded as U+FFFD
    # by FunASR. Decode the complete sequence, preserving every original frame.
    if tokenizer is None:
        raise RuntimeError("Nano token/text mismatch")
    decoded, offsets = tokenizer.encoding.decode_with_offsets(tokenizer.encode(text))
    if decoded != text or len(offsets) != len(tokens):
        raise RuntimeError("Nano token/text mismatch")
    return [*offsets, len(text)]


def _timings(values, start, end):
    """Return an empty list if any token invalidates this interval's timing."""
    times = []
    previous = start
    for item in values:
        left, right = item["start_time"], item["end_time"]
        if not (0 <= left <= right < (end - start + _FRAME_MS + 1) / 1000):
            return []
        a, b = start + round(left * 1000), start + round(right * 1000)
        if a < previous or b > end + _FRAME_MS:
            return []
        times.append([min(a, end), min(b, end)])
        previous = times[-1][1]
    return times


def _spoken(piece):
    return any(not c.isspace() and not unicodedata.category(c).startswith("P") for c in piece)


def _boundaries(text, offsets, times, turns, starts):
    """Yield row starts. A pause, a speaker change or a native sentence end may split."""
    speaker = None
    pending = None
    row_start = 0
    sentence_end = False
    for i, (a, b) in enumerate(times):
        left, right = offsets[i:i+2]
        token = text[left:right]
        if not token or token.isspace() or token.strip()[0] in "“‘「『《【（([":
            if pending is None:
                pending = i
            if not _spoken(token):
                continue
        if _spoken(token):
            first = i if pending is None else pending
            # Include all byte fragments in the midpoint of a multi-id character.
            char_start = i
            while char_start > first and offsets[char_start - 1] == left:
                char_start -= 1
            midpoint = (times[char_start][0] + b) / 2000
            index = bisect_right(starts, midpoint) - 1
            if index < 0 or midpoint > turns[index][1] + .01:
                raise RuntimeError("Missing CAM++ turn for Nano token")
            label = int(turns[index][2])
            if speaker is None or label != speaker or sentence_end:
                row_start = first if speaker is not None else 0
                yield row_start, label
            speaker, pending, sentence_end = label, None, False
        tail = text[:right].rstrip().rstrip(_CLOSERS)
        if not tail:
            continue
        pos = len(tail) - 1
        # Never treat a decimal point or thousands separator as a sentence break.
        if _END.match(text, pos):
            sentence_end = True
        elif tail[-1] in "，," and b - times[row_start][0] >= 4000:
            if not (tail[-1] == "," and pos and text[pos-1].isdigit() and text[pos+1:pos+2].isdigit()):
                sentence_end = True


def _can_join(left: TranscriptPart, right: TranscriptPart) -> bool:
    before, after = left.text[-2:-1], right.text[:1]
    return (
        left.speaker is not None and left.speaker == right.speaker
        and bool(left.stamps and right.stamps)
        and 0 <= right.start - left.end <= 350 and right.end - left.start <= 10_000
        and min(len(left.text), len(right.text)) <= 12
        and len(left.text) + len(right.gap) + len(right.text) <= 48
        and left.text.endswith(("，", "、")) and before.isalnum() and after.isalnum()
        and not (before.isnumeric() and after.isnumeric())
    )


def group_short_clauses(rows: list[TranscriptPart]) -> list[TranscriptPart]:
    """Fold brief continuations only after assigning speakers and absolute times."""
    grouped = []
    for row in rows:
        if grouped and _can_join(grouped[-1], row):
            grouped[-1].text += row.gap + row.text
            grouped[-1].stamps.extend(row.stamps)
        else:
            grouped.append(row)
    return grouped


def _clean_punctuation(text: str, begins_interval: bool) -> str:
    text = _REPEATED.sub(lambda match: "。" if "。" in match[0] else match[0][0], text)
    return _LEADING.sub("", text.lstrip()) if begins_interval else text


def transcript_parts(chunks, turns, tokenizer, alignment_failures: Counter[str] | None = None):
    """Return display text and rows. VAD and CAM++ use milliseconds and seconds respectively."""
    starts = [float(t[0]) for t in turns]
    rows = []
    for start, end, raw in chunks:
        text = trim_unsupported_repetition(raw, end - start)
        if not _spoken(text):
            continue
        values = raw.get("timestamps")
        times = _timings(values, start, end) if values else []
        unsupported_alignment = False
        if times:
            cleaned = trim_aligned_repetition(raw)
            if cleaned != text:
                text, times = cleaned, []
                unsupported_alignment = True
        gap = " " if rows else ""
        if not times:
            if rows and start < rows[-1].end:
                raise RuntimeError("Nano timestamps overlap between speech intervals")
            # Use the real VAD interval. Text-level timings and speaker changes
            # within the interval cannot be reconstructed from the text alone.
            labels = {int(label) for left, right, label in turns if left < end / 1000 and right > start / 1000}
            speaker = labels.pop() if len(labels) == 1 else None
            rows.append(TranscriptPart(_clean_punctuation(text, True).strip(), speaker, [], gap, (start, end)))
            if alignment_failures is not None:
                failure = raw.get("timestamp_alignment_failure") or {}
                reason = failure.get("reason")
                if unsupported_alignment:
                    reason = "unsupported_aligned_repetition"
                elif values:
                    reason = "invalid_ctc_timestamps"
                elif reason not in _ALIGNMENT_FAILURES:
                    reason = "ctc_timestamps_missing" if values is None else "ctc_alignment_empty"
                error_type = failure.get("error_type")
                if error_type in _ALIGNMENT_ERRORS:
                    reason = f"{reason}:{error_type}"
                alignment_failures[reason] += 1
            continue
        offsets = _offsets(text, values, tokenizer)
        cuts = list(_boundaries(text, offsets, times, turns, starts))
        if rows and times[0][0] < rows[-1].end:
            raise RuntimeError("Nano timestamps overlap between speech intervals")
        for j, (first, label) in enumerate(cuts):
            last = cuts[j+1][0] if j+1 < len(cuts) else len(times)
            piece = _clean_punctuation(text[offsets[first]:offsets[last]], first == 0)
            gap += piece[:len(piece) - len(piece.lstrip())]
            rows.append(TranscriptPart(piece.strip(), label, times[first:last], gap))
            gap = piece[len(piece.rstrip()):]
    grouped = group_short_clauses(rows)
    return "".join(row.gap + row.text for row in grouped).strip(), grouped
