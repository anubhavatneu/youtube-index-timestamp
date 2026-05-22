"""Wraps `youtube-transcript-api` so the rest of the code never has to think
about its quirks.

What this module is responsible for:
- Asking YouTube for the time-coded captions of a video.
- Trying multiple fallbacks (manual transcript -> auto-generated -> translated)
  so we still get *something* whenever possible.
- Returning a clean list of dataclass objects with consistent fields.

Why we wrap the library instead of using it directly elsewhere:
- The upstream library has changed its API and error types over versions.
- Our chunker only wants `text`, `start`, `duration` — nothing more.
- One isolation point means one place to update if YouTube changes things.
"""

from dataclasses import dataclass

from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api._errors import (
    NoTranscriptFound,    # raised when the requested language isn't available
    TranscriptsDisabled,  # raised when the uploader disabled captions entirely
    VideoUnavailable,     # raised for private/deleted/region-locked videos
)


@dataclass
class TranscriptSegment:
    """One caption line straight from YouTube — the smallest unit of transcript.

    Fields:
      text:     The caption text for this fragment (usually a few words).
      start:    The number of seconds into the video where this caption appears.
      duration: How long this caption is shown on screen, in seconds.
    """
    text: str
    start: float
    duration: float

    @property
    def end(self) -> float:
        """When this caption stops being visible.

        Convenience accessor so the chunker can write `seg.end` instead of
        always doing `seg.start + seg.duration` itself.
        """
        return self.start + self.duration


class TranscriptFetchError(RuntimeError):
    """Single error type we raise for any reason transcript fetching fails.

    Callers (the CLI) catch only this one class — they don't need to know
    or care about the three different exception types the upstream library
    raises for different failure modes.
    """
    pass


def fetch_transcript(video_id: str, languages: list[str] | None = None) -> list[TranscriptSegment]:
    """Download the time-coded transcript for a single YouTube video.

    Strategy (best -> worst):
      1. A manually-written transcript in one of the requested languages.
      2. An auto-generated transcript in one of the requested languages.
      3. ANY transcript on the video, translated to English if the library
         supports translating it.

    Args:
      video_id:  An 11-char YouTube video id (NOT a URL — extract first).
      languages: Preferred language codes, best first. Defaults to English variants.

    Returns:
      A list of TranscriptSegment objects in chronological order.

    Raises:
      TranscriptFetchError: if no transcript could be obtained for any reason.
    """
    # `langs` = the language preference list we'll search for.
    # `or` here gives a default when the caller passes None.
    langs = languages or ["en", "en-US", "en-GB"]
    try:
        # `api` is the upstream client object. We instantiate it fresh per call
        # because it's cheap and avoids any hidden state between fetches.
        api = YouTubeTranscriptApi()
        # `transcript_list` is a special iterable describing every available
        # transcript variant on this video (manual, auto-gen, each language).
        transcript_list = api.list(video_id)

        try:
            # First preference: a manually-written transcript in our languages.
            transcript = transcript_list.find_transcript(langs)
        except NoTranscriptFound:
            try:
                # Second preference: an auto-generated transcript in our languages.
                transcript = transcript_list.find_generated_transcript(langs)
            except NoTranscriptFound:
                # Last resort: grab the very first available transcript in any
                # language, then translate to English if the library can.
                transcript = next(iter(transcript_list))
                if transcript.is_translatable:
                    try:
                        transcript = transcript.translate("en")
                    except Exception:
                        # If translation fails, we still keep the original-language
                        # transcript — partial captions beat no captions.
                        pass

        # `raw` is a list of dicts (or model objects on newer versions of the
        # library) with text/start/duration keys.
        raw = transcript.fetch()
    except (TranscriptsDisabled, VideoUnavailable) as exc:
        # Convert library-specific errors into our single CLI-friendly error type.
        raise TranscriptFetchError(f"Cannot fetch transcript: {exc}") from exc
    except Exception as exc:
        # Anything else (network errors, future API changes, ...) — still wrap it
        # so the CLI prints a clean message instead of crashing with a stack trace.
        raise TranscriptFetchError(f"Unexpected error fetching transcript: {exc}") from exc

    # `segments` is the cleaned, typed list we hand back to the chunker.
    segments: list[TranscriptSegment] = []
    for item in raw:
        # The upstream library returns dicts on old versions and objects with
        # attributes on new versions; handle both with `hasattr` checks.
        text = (item.text if hasattr(item, "text") else item["text"]).strip()
        # Skip any blank lines (rare, but they show up at silent intros/outros).
        if not text:
            continue
        start = float(item.start if hasattr(item, "start") else item["start"])
        duration = float(item.duration if hasattr(item, "duration") else item["duration"])
        segments.append(TranscriptSegment(text=text, start=start, duration=duration))

    # Defensive: if the video literally had only blank captions, treat it as a failure.
    if not segments:
        raise TranscriptFetchError("Transcript was empty.")
    return segments
