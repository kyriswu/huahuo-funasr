"""Trim severe decoder loops that lack acoustic CTC support."""

import re


_MIN_COPIES = 12
# Measure repeated text, so longer phrases need fewer cycles than single syllables.
_LONG_LOOP_CHARS = 64
# Bound the backreference search even if a future decoder raises its token limit.
_MAX_SEARCH_CHARS = 4096


def _normalized_cycles(text):
    offsets = [i for i, char in enumerate(text) if char.isalnum()]
    if not _MIN_COPIES <= len(offsets) <= _MAX_SEARCH_CHARS:
        return
    body = "".join(text[i] for i in offsets).casefold()
    if len(body) != len(offsets):
        # A case fold expanded a source character. Keep its original boundaries.
        return
    max_width = len(body) // _MIN_COPIES
    cycles = re.compile(rf"(.{{1,{max_width}}}?)\1{{{_MIN_COPIES - 1},}}")
    for match in cycles.finditer(body):
        yield offsets, match


def trim_unsupported_repetition(raw, duration_ms):
    text = raw["text"]
    failure = raw.get("timestamp_alignment_failure")
    ctc = raw.get("ctc_text")
    if (duration_ms <= 0 or raw.get("timestamps") or not isinstance(failure, dict)
            or failure.get("reason") != "insufficient_ctc_frames" or not isinstance(ctc, str)):
        return text
    # Keep the original whole-interval margins for shorter, high-density loops.
    dense_min = (30 * duration_ms + 999) // 1000
    if len(text) < min(dense_min, _LONG_LOOP_CHARS):
        return text
    acoustic = "".join(char for char in ctc.casefold() if char.isalnum())
    dense_min = max(dense_min, 4 * len(acoustic) + 1)
    pieces = []
    cursor = 0
    for offsets, match in _normalized_cycles(text):
        unit = match[1]
        width = len(unit)
        first, last = match.span()
        size = last - first
        # Count even separated acoustic mentions. The density check uses the
        # entire interval, the length check only evidence for this cycle.
        copies = acoustic.count(unit)
        if copies >= _MIN_COPIES:
            continue
        dense = size >= dense_min
        long_loop = size >= _LONG_LOOP_CHARS and size > 4 * copies * width
        if not (dense or long_loop):
            continue
        if not dense:
            copies = max(1, copies)
        if copies:
            # Cut whole periods. Keep the final separator, even if the
            # normalized cycle straddles a phrase boundary.
            cut_start = offsets[first + copies * width - 1] + 1
        else:
            # When removing every copy, protect words that overlap the edges.
            if first and offsets[first] == offsets[first - 1] + 1:
                first = next((i for i in range(first + 1, first + width)
                              if offsets[i] > offsets[i - 1] + 1), first + width)
            if last < len(offsets) and offsets[last] == offsets[last - 1] + 1:
                last = next((i for i in range(last - 1, last - width, -1)
                             if offsets[i] > offsets[i] + 1), last - width)
            cut_start = offsets[first]
        cut_end = offsets[last - 1] + 1
        pieces.append(text[cursor:cut_start])
        cursor = cut_end
    if not pieces:
        return text
    return "".join(pieces) + text[cursor:]


def trim_aligned_repetition(raw):
    """Forced alignment may succeed even when its generated text is a loop."""
    text = raw["text"]
    ctc = raw.get("ctc_text")
    if len(text) < _LONG_LOOP_CHARS or not isinstance(ctc, str):
        return text
    acoustic = "".join(char for char in ctc.casefold() if char.isalnum())
    if not acoustic or len(text) <= 4 * len(acoustic):
        # Without a greedy hypothesis we cannot distinguish a decoder loop
        # from CTC failing to recognize the speech.
        return text
    pieces = []
    cursor = 0
    for offsets, match in _normalized_cycles(text):
        unit = match[1]
        width = len(unit)
        first, last = match.span()
        size = last - first
        if size < _LONG_LOOP_CHARS or size <= 4 * len(acoustic):
            continue
        # A loop can begin partway through its phrase. Any complete acoustic
        # mention counts as evidence, even with that phase shift.
        if any(unit[i:] + unit[:i] in acoustic for i in range(width)):
            continue
        cut_start = offsets[first + width - 1] + 1
        cut_end = offsets[last - 1] + 1
        pieces.append(text[cursor:cut_start])
        cursor = cut_end
    if not pieces:
        return text
    return "".join(pieces) + text[cursor:]
