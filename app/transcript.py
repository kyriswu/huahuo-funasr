"""Reconcile SenseVoice text with FunASR's timed CT-Transformer speaker segments."""

from bisect import bisect_left
from collections.abc import Iterator
from dataclasses import dataclass
import re
import unicodedata


_TAG = re.compile(r"<\|[^|]*\|>")
_DISPLACED_MARKS = "，,。.!！?？、;；:："
_MARKS = _DISPLACED_MARKS + "…"
_CLOSING = "”’」』》】）)]"
_ENDING = tuple(_MARKS + _CLOSING)
_LEADING_MARK = rf"(?:\.(?![\d.])|[{_DISPLACED_MARKS.replace('.', '')}])"
_PREFIX = re.compile(rf"^{_LEADING_MARK}(?:\s*{_LEADING_MARK})*[{re.escape(_CLOSING)}]*")
_NUMBER = re.compile(r"[-+−＋－]?(?:[.．]\d+|\d+(?:[.．:：/－-]\d+|,\d{3}(?!\d))*)")
_SPACE = re.compile(r"\s*")
_CLUSTER = re.compile(rf"[{_DISPLACED_MARKS}](?:\s*[{_DISPLACED_MARKS}])+")


def _clean(text: str | list[str] | None) -> str:
    # The SDK's timestamp-alignment fallback can return a list of words.
    if isinstance(text, list):
        text = " ".join(text)
    return _TAG.sub("", text or "").strip()


def _collapse(match: re.Match[str]) -> str:
    # Keep ellipses and expressive question/exclamation pairs. A sentence
    # terminator outranks a neighbouring comma, including across SDK rows.
    marks = "".join(match.group().split())
    if "..." in marks:
        return "..."
    emphatic = {}
    for mark in marks:
        if mark in "！？!?":
            emphatic.setdefault(unicodedata.normalize("NFKC", mark), mark)
    return "".join(emphatic.values()) or next((c for c in marks if c in "。."), marks[0])


def _only_marks(text: str) -> bool:
    return all(c.isspace() or unicodedata.category(c).startswith("P") for c in text)


@dataclass
class TranscriptPart:
    text: str
    suggestion: str
    gap: str
    start: int
    end: int
    speaker: int | None
    stamps: list[list[int]]

    def extend(self, other: "TranscriptPart") -> None:
        self.end = other.end
        self.stamps.extend(other.stamps)


def _parts(raw: dict) -> Iterator[TranscriptPart]:
    """Recover native slices. A CT suffix is a suggestion, never a source character."""
    source = _clean(raw.get("raw_text", ""))
    numbers = iter(_NUMBER.finditer(source))
    number = next(numbers, None)
    offset = 0
    previous = None
    for item in raw.get("sentence_info", []):
        rendered = _clean(item.get("text", item.get("sentence", "")))
        native = _clean(item.get("raw_text", ""))
        suffix = rendered[len(native):]
        if not native or not rendered.startswith(native) or suffix.strip(_MARKS):
            native, suffix = rendered, ""
        # A verified offset distinguishes a split number from two nearby numbers.
        start = _SPACE.match(source, offset).end()
        if not source.startswith(native, start):
            source, offset, start, number = "", 0, 0, None
        gap = source[offset:start]
        offset = start + len(native) if source else 0
        while number and number.end() <= start:
            number = next(numbers, None)
        speaker = item.get("spk")
        part = TranscriptPart(
            native, suffix, gap, int(item["start"]), int(item["end"]),
            int(speaker) if speaker is not None else None, list(item.get("timestamp", [])),
        )
        if previous is not None:
            if number and number.start() < start < number.end():
                if previous.speaker == part.speaker:
                    previous.text += part.text
                    previous.suggestion = part.suggestion
                    previous.extend(part)
                    continue
                previous.suggestion = ""
            yield previous
        previous = part
    if previous is not None:
        yield previous


def _move_prefix(raw: dict, previous: TranscriptPart, part: TranscriptPart, prefix: str) -> None:
    """Only transfer timestamps confirmed to belong to the punctuation itself."""
    previous.text += prefix
    rest = part.text[len(prefix):]
    part.gap = _SPACE.match(rest).group() or part.gap
    part.text = rest.lstrip()
    words, stamps = raw.get("words", []), raw.get("timestamp", [])
    if not part.stamps or len(words) != len(stamps):
        return
    start = bisect_left(stamps, part.stamps[0])
    count = 0
    while count < len(part.stamps) - 1 and prefix:
        index = start + count
        if index >= len(words) or part.stamps[count] != stamps[index]:
            break
        word = words[index]
        if not word or not prefix.startswith(word):
            break
        count += 1
        prefix = prefix[len(word):].lstrip()
    if count:
        previous.stamps.extend(part.stamps[:count])
        previous.end = previous.stamps[-1][1]
        part.stamps = part.stamps[count:]
        part.start = part.stamps[0][0]


def _can_join(left: TranscriptPart, right: TranscriptPart) -> bool:
    """Group brief continuations after speaker assignment, keeping distinct numbers apart."""
    before, after = left.text[-2:-1], right.text[:1]
    return (
        left.speaker is not None and left.speaker == right.speaker
        and bool(left.stamps and right.stamps)
        and 0 <= right.start - left.end <= 350 and right.end - left.start <= 10_000
        and min(len(left.text), len(right.text)) <= 12
        and len(left.text) + len(right.gap) + len(right.text) <= 48
        and left.text.endswith(("，", "、")) and before.isalnum() and after.isalnum()
        and not (before.isdigit() and after.isdigit())
    )


def transcript_parts(raw: dict) -> tuple[str, list[TranscriptPart]]:
    """Keep SDK speaker labels on speech and use the same text for rows and full text."""
    if not raw.get("sentence_info"):
        text = _clean(raw.get("raw_text") or raw.get("text", ""))
        if _only_marks(text):
            return "", []
        return _CLUSTER.sub(_collapse, _PREFIX.sub("", text).lstrip()), []
    rows = []
    pending = []
    for part in _parts(raw):
        if _only_marks(part.text):
            if rows:
                rows[-1].text += part.text
                rows[-1].extend(part)
            else:
                pending.extend(part.stamps)
            continue
        prefix = _PREFIX.match(part.text)
        if prefix:
            if rows:
                _move_prefix(raw, rows[-1], part, prefix.group())
            else:
                part.text = part.text[prefix.end():].lstrip()
        if pending:
            part.start = pending[0][0]
            part.stamps = pending + part.stamps
            pending = []
        rows.append(part)

    grouped = []
    for row in rows:
        row.text = _CLUSTER.sub(_collapse, row.text)
        if not row.text.endswith(_ENDING):
            row.text += row.suggestion
        if grouped and _can_join(grouped[-1], row):
            grouped[-1].text += row.gap + row.text
            grouped[-1].extend(row)
        else:
            grouped.append(row)
    return "".join(row.gap + row.text for row in grouped).strip(), grouped
