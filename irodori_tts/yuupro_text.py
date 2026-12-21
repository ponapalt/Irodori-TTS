"""Text handling of the yuupro UI that needs neither torch nor gradio.

Two jobs: the reading dictionary, which must leave the contents of tags alone, and the split
of a text that is too long for one generation into pieces that are generated one after
another. Tags are ``[free form]`` or ``<scoped>...</scoped>``; a tag is never read aloud, so
a replacement inside it would change the instruction given to the model.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable

TAG_PATTERN = re.compile(r"\[[^\[\]]*\]|<[^<>]*>")

# Must stay equal to gradio_app.SCOPED_TAGS (tests/test_yuupro.py pins it); gradio_app is not
# imported here to keep this module free of the UI stack.
SCOPED_TAG_NAMES = ("whisper", "emphasis", "soft", "fast", "slow", "stress", "forceful")

# A text whose rough estimate is below this share of the generation limit is not worth asking
# the Duration Predictor about.
_UNCHECKED_SHARE = 0.3
# A piece the Duration Predictor puts above this share of the limit is split further, and the
# split aims at this share. History and target of a continuation share one clip, and the
# transcript of the preceding piece counts against the text token limit, so pieces stay well
# below the limit.
_SAFE_SHARE = 0.75
_TARGET_SHARE = 0.5


# ------------------------------------------------------------------------- dictionary


def parse_dictionary(text: str | None) -> dict[str, str]:
    """``word=reading`` lines as a dictionary; lines without ``=`` or with an empty side are skipped."""
    entries: dict[str, str] = {}
    for line in (text or "").strip().split("\n"):
        key, sep, value = line.partition("=")
        key, value = key.strip(), value.strip()
        if sep and key and value:
            entries[key] = value
    return entries


def apply_dictionary(text: str, entries: dict[str, str]) -> str:
    """Replace the words of ``entries`` outside tags, longest word first, in a single pass.

    A replacement is never replaced again by another entry.
    """
    if not entries or not text:
        return text
    pattern = re.compile("|".join(re.escape(k) for k in sorted(entries, key=len, reverse=True)))

    def replace(segment: str) -> str:
        return pattern.sub(lambda m: entries[m.group()], segment)

    parts, pos = [], 0
    for match in TAG_PATTERN.finditer(text):
        parts.append(replace(text[pos : match.start()]))
        parts.append(match.group())
        pos = match.end()
    parts.append(replace(text[pos:]))
    return "".join(parts)


# ----------------------------------------------------------------------- length guess


def plain_text(text: str) -> str:
    return TAG_PATTERN.sub("", text or "")


def _char_seconds(ch: str) -> float:
    if ch in "。！？!?":
        return 0.38
    if ch in "、，,;；":
        return 0.18
    if ch.isspace():
        return 0.0
    if "\u4e00" <= ch <= "\u9fff":
        return 0.38
    if ch.isdigit():
        return 0.25
    if ch.isascii() and ch.isalpha():
        return 0.13
    category = unicodedata.category(ch)
    if category[0] in ("L", "N"):
        return 0.16
    if category == "So":
        return 0.2
    return 0.0


def estimate_seconds(text: str) -> float:
    """A rough guess of the spoken length, by character kind. Only a first filter: the
    Duration Predictor of the model decides (see :func:`plan_pieces`)."""
    return sum(_char_seconds(ch) for ch in plain_text(text))


# ---------------------------------------------------------------------------- splitting

_JOINERS = "\u200d\ufe0e\ufe0f"


def _attaches(ch: str, previous: str) -> bool:
    """Whether ``ch`` belongs to the character before it (combining mark, variation selector,
    skin tone, joined emoji, second half of a flag)."""
    return bool(
        unicodedata.combining(ch)
        or ch in _JOINERS
        or "\U0001f3fb" <= ch <= "\U0001f3ff"
        or previous.endswith("\u200d")
        or (
            "\U0001f1e6" <= ch <= "\U0001f1ff"
            and len(previous) == 1
            and "\U0001f1e6" <= previous <= "\U0001f1ff"
        )
    )


def _spans(text: str) -> list[tuple[str, bool]]:
    """``(raw, is_tag)`` pieces of the text: each tag whole, the rest by displayed character."""
    spans: list[tuple[str, bool]] = []

    def add_plain(segment: str) -> None:
        for ch in segment:
            if spans and not spans[-1][1] and _attaches(ch, spans[-1][0]):
                spans[-1] = (spans[-1][0] + ch, False)
            else:
                spans.append((ch, False))

    pos = 0
    for match in TAG_PATTERN.finditer(text):
        add_plain(text[pos : match.start()])
        spans.append((match.group(), True))
        pos = match.end()
    add_plain(text[pos:])
    return spans


_CUT_AFTER = ("\n。！？!?…", "、，,;；:：", " \t\u3000")
_ASCII_WORD = re.compile(r"[A-Za-z0-9]")


def _best_cut(spans: list[tuple[str, bool]], start: int, end: int) -> int:
    """Where to cut the window ``spans[start:end]``: after the last sentence end, else the last
    comma, else the last space, within its second half; failing that at ``end``, moved before
    a short run of letters or digits so a word is not cut."""
    lower = start + max(1, (end - start) // 2)
    for marks in _CUT_AFTER:
        for i in range(end - 1, lower - 2, -1):
            raw, is_tag = spans[i]
            if not is_tag and raw[-1:] in marks:
                return i + 1
    if end < len(spans) and not spans[end][1] and _ASCII_WORD.fullmatch(spans[end][0]):
        boundary = end
        while (
            boundary > start
            and not spans[boundary - 1][1]
            and _ASCII_WORD.fullmatch(spans[boundary - 1][0])
        ):
            boundary -= 1
        if boundary > start and end - boundary < 30:
            return boundary
    return end


def _balance_scoped_tags(pieces: list[str]) -> list[str]:
    """Close the scoped tags a cut left open and reopen them at the start of the next piece.

    A text whose scoped tags are not balanced to begin with is returned as it is, so the
    runtime reports the mistake of the user instead of this module hiding it.
    """
    stack: list[str] = []
    balanced = []
    for piece in pieces:
        prefix = "".join(f"<{name}>" for name in stack)
        for match in TAG_PATTERN.finditer(piece):
            token = match.group()
            if token[1:-1] in SCOPED_TAG_NAMES:
                stack.append(token[1:-1])
            elif stack and token == f"</{stack[-1]}>":
                stack.pop()
        balanced.append(prefix + piece + "".join(f"</{name}>" for name in reversed(stack)))
    return pieces if stack else balanced


def split_text(text: str, target_seconds: float) -> list[str]:
    """Cut ``text`` into pieces of about ``target_seconds`` by :func:`estimate_seconds`.

    Cuts fall after a sentence end if possible, never inside a tag or a character, and the
    scoped tags a cut interrupts are closed and reopened. Apart from those added tags the
    pieces joined give back the text. A piece without any spoken character (only tags or
    blanks) is joined to its neighbor.
    """
    spans = _spans(text)
    pieces: list[str] = []
    start = 0
    while start < len(spans):
        end, weight = start, 0.0
        while end < len(spans):
            raw, is_tag = spans[end]
            amount = 0.0 if is_tag else _char_seconds(raw[0])
            if end > start and weight + amount > target_seconds:
                break
            weight += amount
            end += 1
        if end < len(spans):
            end = _best_cut(spans, start, end)
        pieces.append("".join(raw for raw, _ in spans[start:end]))
        start = end
    merged: list[str] = []
    carry = ""
    for piece in pieces:
        if not plain_text(piece).strip():
            if merged:
                merged[-1] += piece
            else:
                carry += piece
        else:
            merged.append(carry + piece)
            carry = ""
    if not merged:
        return [text]
    return _balance_scoped_tags(merged)


def plan_pieces(
    text: str,
    predict_seconds: Callable[[str], float],
    *,
    limit_seconds: float,
    max_depth: int = 3,
) -> list[str]:
    """The pieces to generate one after another for ``text``; ``[text]`` if one pass is safe.

    ``predict_seconds(piece)`` is the spoken length the model predicts (its answer is capped
    at the generation limit). It is asked only for a text that the rough estimate does not
    clear, and a piece that is still too long is split again, up to ``max_depth`` times.
    """
    safe = limit_seconds * _SAFE_SHARE
    target = limit_seconds * _TARGET_SHARE
    if estimate_seconds(text) <= limit_seconds * _UNCHECKED_SHARE:
        return [text]

    def fit(piece: str, predicted: float, depth: int) -> list[str]:
        if predicted <= safe or depth == 0:
            return [piece]
        estimate = estimate_seconds(piece)
        # The estimate and the prediction disagree by a factor: aim the cuts with it. The
        # prediction stops at the generation limit, so the piece can be longer than it says;
        # the cap on the aim keeps the cut from missing the piece entirely.
        aim = min(target * estimate / predicted, estimate * 0.6)
        parts = split_text(piece, aim)
        if len(parts) < 2:
            return [piece]
        fitted: list[str] = []
        for part in parts:
            fitted.extend(fit(part, predict_seconds(part), depth - 1))
        return fitted

    return fit(text, predict_seconds(text), max_depth)
