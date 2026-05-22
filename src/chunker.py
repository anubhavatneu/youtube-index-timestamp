"""Groups tiny caption fragments into meaningful, search-sized chunks.

Why this step exists at all:
- YouTube transcripts arrive as ~2-5 second fragments — way too small to be
  useful search hits. Searching for 'decorator' against a single fragment that
  says "is just a" would be useless.
- We want each indexed item to be (a) long enough to contain context, but
  (b) short enough that the timestamp still meaningfully points to "the part
  of the video where this concept is discussed".
- ~45 seconds turns out to be a sweet spot: roughly one paragraph of speech,
  one idea, one place to jump back to.
"""

from dataclasses import dataclass

from .fetcher import TranscriptSegment


@dataclass
class Chunk:
    """A merged, paragraph-sized block of transcript ready to be indexed.

    Fields:
      text:  The combined caption text for the block.
      start: Time in seconds when this block begins in the video.
      end:   Time in seconds when this block ends.
    """
    text: str
    start: float
    end: float

    @property
    def duration(self) -> float:
        """Convenience: how long the chunk covers in the video."""
        return self.end - self.start


def chunk_segments(
    segments: list[TranscriptSegment],
    target_seconds: float = 45.0,
    max_seconds: float = 75.0,
) -> list[Chunk]:
    """Combine consecutive transcript fragments into ~`target_seconds` chunks.

    Algorithm: a sliding buffer that we 'flush' (turn into a Chunk) whenever:
      - it has reached `target_seconds` AND the last fragment ends on punctuation
        (so we cut on a sentence boundary, not mid-thought), OR
      - it has reached `max_seconds` (a hard ceiling — flush regardless), OR
      - the transcript runs out.

    Args:
      segments:        The cleaned transcript from `fetcher.fetch_transcript`.
      target_seconds:  Soft target for how long each chunk should be.
      max_seconds:     Hard upper bound; we never let a chunk exceed this.

    Returns:
      A list of Chunk objects covering the whole video, in order.
    """
    # Empty input -> empty output. No special-case logic needed below.
    if not segments:
        return []

    # `chunks` is the result list we keep appending to.
    chunks: list[Chunk] = []
    # `buf_texts` is the running list of caption strings for the chunk we're
    # currently building. We join it into one string on flush.
    buf_texts: list[str] = []
    # `buf_start` = the start-time of the very first segment in the current chunk.
    # `buf_end`   = the end-time of the most recently added segment.
    # Initialised to the first segment's times so the first iteration has sane
    # values even before any text is appended.
    buf_start = segments[0].start
    buf_end = segments[0].start

    def flush() -> None:
        """Turn the current buffer into a finished Chunk and reset.

        Defined as a nested function so it can read `buf_texts`/`buf_start`/
        `buf_end` directly without us having to pass them around as args.
        """
        # Skip flushing an empty buffer (can happen if the loop just reset).
        if not buf_texts:
            return
        # Join all the small caption strings into one space-separated string.
        text = " ".join(buf_texts).strip()
        if text:
            chunks.append(Chunk(text=text, start=buf_start, end=buf_end))

    # Walk through every caption fragment in order.
    for seg in segments:
        # First fragment of a fresh chunk: record where this chunk starts.
        # We can't do this once at the top because each flush starts a new chunk.
        if not buf_texts:
            buf_start = seg.start
        # Add this fragment's text to the running buffer.
        buf_texts.append(seg.text)
        # Move the running end-time forward as we absorb more fragments.
        buf_end = seg.end

        # `elapsed` = how many seconds of video the current chunk now spans.
        elapsed = buf_end - buf_start
        # `ends_sentence` = True if this fragment ends in punctuation that
        # usually signals a sentence boundary. We only cut on these so chunks
        # are coherent sentences, not chopped mid-thought.
        ends_sentence = seg.text.rstrip().endswith((".", "?", "!"))

        # Two reasons to close out the current chunk:
        # 1. We've hit the hard ceiling — flush no matter what.
        # 2. We've hit the soft target AND this is a clean sentence boundary.
        if elapsed >= max_seconds or (elapsed >= target_seconds and ends_sentence):
            flush()
            # Reset the buffer; `buf_start` will be re-initialised on the next iteration.
            buf_texts = []

    # Final flush for whatever was left over when the transcript ended.
    flush()
    return chunks
