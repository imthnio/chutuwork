"""Anima artist tags: normalize @artist tags and expose the bundled artist list.

Anima is trained on Danbooru-style tags. A style tag must start with ``@``
(for example ``@ebifurya`` or ``@hammer (sunset beach)``); without the at
sign the artist style barely takes effect. Tags are lowercase and use spaces
instead of underscores, matching the official prompting guide.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

DATA_FILE = Path(__file__).with_name("artists.json")

# @name with an optional Danbooru disambiguation in parentheses, e.g.
# @hammer_(sunset_beach) or @hammer (sunset beach). A token inside a word
# (such as an e-mail address) is not an artist tag.
_TAG_BODY = r"[A-Za-z0-9][A-Za-z0-9_'\-]*(?:[ \t]*\([^()\n]{0,40}\))?"
_ARTIST = re.compile(r"(?<![A-Za-z0-9_@])@(" + _TAG_BODY + r")")
_WEIGHTED = re.compile(
    r"\(\s*(?P<tag>@" + _TAG_BODY + r")\s*:\s*(?P<weight>[0-9]+(?:\.[0-9]+)?)\s*\)"
)


def canonical_tag(text: str) -> str:
    """Return the prompt form ``@artist``: lowercase, underscores become spaces."""
    name = str(text or "").strip().lstrip("@")
    name = re.sub(r"\s+", " ", name.replace("_", " ")).strip().lower()
    return "@" + name if name else ""


@lru_cache(maxsize=1)
def load_artists() -> tuple[dict, ...]:
    """Return the bundled popular Anima artist tags, ordered by Danbooru posts."""
    try:
        data = json.loads(DATA_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ()
    rows = data.get("artists", []) if isinstance(data, dict) else data
    artists = []
    seen = set()
    for row in rows if isinstance(rows, list) else ():
        if not isinstance(row, dict):
            continue
        tag = canonical_tag(str(row.get("tag") or row.get("name") or ""))
        if len(tag) < 2 or tag in seen:
            continue
        seen.add(tag)
        try:
            posts = max(0, int(row.get("posts") or 0))
        except (TypeError, ValueError):
            posts = 0
        artists.append({"name": str(row.get("name") or tag), "tag": tag, "posts": posts})
    return tuple(artists)


def normalize_artists(prompt: str) -> str:
    """Normalize @artist tags in a prompt without touching any other text."""
    text = str(prompt or "")
    if "@" not in text:
        return text

    def repl(match: re.Match) -> str:
        return "@" + re.sub(r"\s+", " ", match[1].replace("_", " ")).strip().lower()

    return _ARTIST.sub(repl, text)


_TAIL_WEIGHT = re.compile(r"\s*:\s*([0-9]+(?:\.[0-9]+)?)\s*\)")


@lru_cache(maxsize=1)
def _known_tags() -> tuple[str, ...]:
    return tuple(sorted((item["tag"] for item in load_artists()), key=len, reverse=True))


def _extend_known(text: str, tag: str, end: int) -> tuple[str, int]:
    """Complete `@mika` to a spaced known tag `@mika pikazo` when the text allows it."""
    for known in _known_tags():
        if len(known) <= len(tag) or not known.startswith(tag):
            continue
        extra = known[len(tag):]
        if text[end:end + len(extra)].lower() != extra:
            continue
        after = text[end + len(extra):end + len(extra) + 1]
        if after and (after.isalnum() or after == "_"):
            continue
        return known, end + len(extra)
    return tag, end


def artist_tags(prompt: str) -> list[dict]:
    """List the @artist tags in prompt order, with their optional weight."""
    text = normalize_artists(prompt)
    found: list[tuple[int, dict]] = []
    masked = list(text)
    for match in _WEIGHTED.finditer(text):
        tag = canonical_tag(match["tag"])
        if tag:
            try:
                weight = float(match["weight"])
            except ValueError:
                weight = 1.0
            found.append((match.start(), {"tag": tag, "weight": weight}))
        for index in range(match.start(), match.end()):
            masked[index] = " "
    remaining = "".join(masked)
    for match in _ARTIST.finditer(remaining):
        start, end = match.start(), match.end()
        tag, end = _extend_known(remaining, canonical_tag(match[0]), end)
        weight = 1.0
        # Weighted tags with a spaced name, e.g. (@mika pikazo:1.2).
        if start > 0 and remaining[start - 1] == "(":
            tail = _TAIL_WEIGHT.match(remaining[end:])
            if tail:
                weight = float(tail[1])
                end += tail.end()
        if tag:
            found.append((start, {"tag": tag, "weight": weight}))
    found.sort(key=lambda item: item[0])
    result, seen = [], set()
    for _, item in found:
        if item["tag"] not in seen:
            seen.add(item["tag"])
            result.append(item)
    return result
