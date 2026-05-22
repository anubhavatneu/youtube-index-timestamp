"""Optional layer that turns each transcript chunk into polished Markdown notes.

This module owns the *prompt* and the *loop*. Picking which LLM/API to talk
to is delegated to `providers.py` — see `providers.LLMProvider` for the contract.

Why it's optional:
- Calling an API requires a key (or a local server) and may cost money.
- The project's core value — searchable indexed notes with timestamps —
  works perfectly well on raw transcript text.
- We treat AI notes as a *quality boost*, not a requirement.
"""

from .chunker import Chunk
from .providers import LLMProvider, resolve_provider


# The actual prompt sent to whichever model is selected. Constraints are written
# tersely on purpose — small models follow short declarative rules better than
# wordy ones, and the same prompt has to work across OpenAI/Anthropic/Gemini/Llama.
# We wrap the transcript in triple-quotes so the model can clearly tell where
# our instructions end and the data begins.
PROMPT = """You are an expert technical note-taker. Given a transcript excerpt from a tutorial video, write concise, structured Markdown notes that capture the key concepts, commands, and takeaways.

Rules:
- 2-5 bullet points, each starting with `- `.
- Bold key terms with **double asterisks**.
- Keep commands/code in `backticks`.
- No preamble, no closing remarks. Bullets only.

Transcript excerpt:
\"\"\"
{text}
\"\"\"
"""


def llm_available(provider: str | None = None, model: str | None = None) -> bool:
    """Cheap probe: can we summarise right now with the given (or auto-resolved) config?

    Wraps `resolve_provider` so the CLI can show a nice 'AI: off' line without
    having to actually construct an SDK client more than once.
    """
    try:
        return resolve_provider(provider=provider, model=model) is not None
    except ValueError:
        # Caller passed an unknown provider name — treat as 'not available'.
        return False


def summarize_chunks(
    chunks: list[Chunk],
    provider: LLMProvider | None = None,
    provider_name: str | None = None,
    model: str | None = None,
) -> list[str]:
    """Generate Markdown bullet notes for each chunk via the selected LLM.

    Behaviour:
      - If `provider` is given, use it directly.
      - Else resolve one from `provider_name` / `model` / env / autodetect.
      - If no provider can be resolved, return the raw chunk text unchanged
        (so the indexer always has *something* to store, and downstream code
        doesn't need a special case for 'no AI').
      - If a single API call fails mid-loop, fall back to the raw text for
        *that* chunk only — one bad chunk doesn't kill the whole add operation.

    Args:
      chunks:        All the ~45s chunks for one video.
      provider:      A pre-built provider object (mostly useful for tests).
      provider_name: 'anthropic' | 'openai' | 'gemini' | 'groq' | 'openrouter' | 'ollama'
      model:         Model id; falls back to the provider's default.

    Returns:
      A list of strings, same length as `chunks`. Each is either Markdown
      bullets (success) or the original transcript text (fallback/no LLM).
    """
    # Resolve a provider if the caller didn't hand us one already.
    if provider is None:
        provider = resolve_provider(provider=provider_name, model=model)

    # No LLM configured -> short-circuit. The indexer treats text and notes
    # identically for search purposes, so this is a graceful no-op.
    if provider is None:
        return [c.text for c in chunks]

    # `notes` is the parallel output list we build up, one entry per chunk.
    notes: list[str] = []
    for chunk in chunks:
        try:
            # Single API round-trip per chunk. The provider implementation
            # hides whether this is Anthropic-native or OpenAI-compatible.
            text = provider.generate(PROMPT.format(text=chunk.text))
            # Empty/whitespace-only response -> fall back to the raw chunk.
            notes.append(text or chunk.text)
        except Exception:
            # Network blip, rate limit, malformed response — keep going with
            # raw text. We swallow silently because the CLI is already showing
            # a spinner; a stack trace mid-loop would be jarring for the user.
            notes.append(chunk.text)
    return notes
