"""Small helpers shared across the project.

Why this module exists:
- We accept URLs in many shapes from the user, but downstream we only ever
  need the 11-character video id, so we centralize that parsing here.
- Search results need to show a clickable link AND a human-readable
  timestamp, so the two helpers that build those live here too.
"""

import re
from urllib.parse import urlparse, parse_qs


# Pre-compiled regex that matches *exactly* an 11-character YouTube video id.
# YouTube video ids are always 11 chars, made of letters, digits, `_`, or `-`.
# We compile it once at import time (a) for speed and (b) so callers don't
# accidentally pass a slightly-different pattern.
_VIDEO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")


def extract_video_id(url_or_id: str) -> str:
    """Pull the 11-char video id out of whatever the user pasted.

    Accepts any of:
      - raw id:            'dQw4w9WgXcQ'
      - watch URL:         'https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=42s'
      - short URL:         'https://youtu.be/dQw4w9WgXcQ'
      - embed/shorts/live: 'https://www.youtube.com/shorts/dQw4w9WgXcQ'

    Raises ValueError if nothing that looks like a video id can be found.
    Centralising this means every command in the CLI gets the same lenient
    parsing for free.
    """
    # `s` = the cleaned input string with leading/trailing whitespace removed.
    s = url_or_id.strip()

    # Fast path: the user pasted a bare 11-char id (no URL at all).
    if _VIDEO_ID_RE.match(s):
        return s

    # `parsed` = a structured breakdown of the URL: scheme, host, path, query, ...
    parsed = urlparse(s)
    # `host` = the domain part, lowercased so 'YouTube.com' and 'youtube.com' both match.
    host = (parsed.hostname or "").lower()

    # Case 1: short links like https://youtu.be/<ID>
    # The video id sits in the path right after the leading slash.
    if host in ("youtu.be",):
        # `candidate` = whatever is after the leading '/' in the path.
        candidate = parsed.path.lstrip("/")
        if _VIDEO_ID_RE.match(candidate):
            return candidate

    # Case 2: any *.youtube.com URL — could be watch, shorts, embed, or live.
    if host.endswith("youtube.com"):
        # Sub-case 2a: classic watch URL — the id is in the `v` query param.
        if parsed.path == "/watch":
            # parse_qs returns {'v': ['dQw4w9WgXcQ']}; we pull the first value.
            v = parse_qs(parsed.query).get("v", [None])[0]
            if v and _VIDEO_ID_RE.match(v):
                return v
        # Sub-case 2b: /embed/<ID>, /shorts/<ID>, /live/<ID> — the id is in the path.
        # `m` holds the regex Match object, or None if the path doesn't fit any of those.
        m = re.match(r"^/(embed|shorts|live)/([A-Za-z0-9_-]{11})", parsed.path)
        if m:
            # group(2) is the captured 11-char id; group(1) is 'embed'/'shorts'/'live'.
            return m.group(2)

    # Nothing matched — refuse loudly rather than silently using a bad id.
    raise ValueError(f"Could not extract a YouTube video id from: {url_or_id!r}")


def format_timestamp(seconds: float) -> str:
    """Turn a raw `seconds` number into a friendly 'MM:SS' or 'H:MM:SS' string.

    Examples:
      0     -> '00:00'
      75    -> '01:15'
      3725  -> '1:02:05'

    Used purely for display in search results and the `show` command.
    """
    # We discard fractional seconds — for display, whole seconds are fine.
    total = int(seconds)
    # `divmod(x, 3600)` returns (hours, leftover seconds).
    h, rem = divmod(total, 3600)
    # And again to split the leftover into minutes and seconds.
    m, s = divmod(rem, 60)
    # Only show the hour component when the video is actually past an hour.
    if h:
        return f"{h:d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def youtube_link(video_id: str, start_seconds: float) -> str:
    """Build a YouTube URL that opens the video at the right second.

    YouTube respects the `t=<seconds>s` query parameter on any /watch URL.
    Modern terminals turn URLs into clickable links automatically, so this
    is what makes the search output 'jump back to the source moment'.
    """
    # `int(...)` because YouTube only honours integer seconds in the `t` param.
    return f"https://www.youtube.com/watch?v={video_id}&t={int(start_seconds)}s"
