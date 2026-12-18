"""Trim exact decoder loops in VAD intervals where CTC ran out of frames."""

import re


_MIN_COPIES = 12
_LONG_LOOP_COPIES = 64
# Bound the backreference search even if a future decoder raises its token limit.
_MAX_SEARCH_CHARS = 4096


def trim_unsupported_repetition(raw, duration_ms):
    text = raw["text"]
    failure = raw.get("timestamp_alignment_failure")
    ctc = raw.get("ctc_text")
    if (duration_ms <= 0 or raw.get("timestamps") or not isinstance(failure, dict)
            or failure.get("reason") != "insufficient_ctc_frames" or not isinstance(ctc, str)):
        return text
    # Keep the original whole-interval margins for shorter, high-density loops.
    dense_min = (30 * duration_ms + 999) // 1000
    if len(text) < min(dense_min, _LONG_LOOP_COPIES):
        return text
    offsets = [i for i, char in enumerate(text) if char.isalnum()]
    if not _MIN_COPIES <= len(offsets) <= _MAX_SEARCH_CHARS:
        return text
    acoustic = "".join(char for char in ctc.casefold() if char.isalnum())
    dense_min = max(dense_min, 4 * len(acoustic) + 1)
    body = "".join(text[i] for i in offsets).casefold()
    if len(body) != len(offsets):
        # A case fold expanded a source character. Keep its original boundaries.
        return text
    pieces = []
    cursor = 0
    # No unit wider than this can fit the required number of copies.
    max_width = len(body) // _MIN_COPIES
    cycles = re.compile(rf"(.{{1,{max_width}}}?)\1{{{_MIN_COPIES - 1},}}")
    for match in cycles.finditer(body):
        unit = match[1]
        width = len(unit)
        first, last = match.span()
        size = last - first
        # Unrelated speech in the same CTC transcript cannot support a long loop.
        if size < dense_min and size < _LONG_LOOP_COPIES * width:
            continue
        # Give even separated acoustic mentions the benefit of the doubt.
        copies = acoustic.count(unit)
        if copies >= _MIN_COPIES:
            continue
        if size < dense_min:
            # The long-loop fallback preserves at least one possible response.
            copies = max(1, copies)
        # A normalized cycle may start on the last syllable of a preceding
        # word, or end on the first syllable of the following word. Keep that
        # edge through a source separator, or one cycle if there is none.
        if first and offsets[first] == offsets[first - 1] + 1:
            first = next((i for i in range(first + 1, first + width)
                          if offsets[i] > offsets[i - 1] + 1), first + width)
        if last < len(offsets) and offsets[last] == offsets[last - 1] + 1:
            last = next((i for i in range(last - 1, last - width, -1)
                         if offsets[i] > offsets[i - 1] + 1), last - width)
        first = max(first, match.start() + copies * width)
        if last <= first:
            continue
        cut_start = offsets[first]
        cut_end = offsets[last - 1] + 1
        pieces.append(text[cursor:cut_start])
        cursor = cut_end
    if not pieces:
        return text
    return "".join(pieces) + text[cursor:]
