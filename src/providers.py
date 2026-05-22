"""LLM provider abstraction.

Why this module exists:
- The summarizer should not care which company's API is on the other end —
  it just wants 'given this prompt, give me back text'.
- Most modern APIs (OpenAI, Gemini, Groq, OpenRouter, Ollama, vLLM, LM Studio, ...)
  speak the OpenAI chat-completions wire format. So one OpenAI SDK client with
  a swapped `base_url` covers all of them. Anthropic gets its own native client
  since its API shape is genuinely different.
- A single `resolve_provider()` factory picks the right provider based on
  CLI flags, env vars, or which API key happens to be available.

Adding a new OpenAI-compatible provider is a one-line dict entry in PROVIDERS.
"""

import os
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class ProviderConfig:
    """Static description of one supported provider.

    Fields:
      name:          short id used on the CLI (--provider) and in env vars
      default_model: which model id to use when the user doesn't specify one
      env_key:       env var that must hold the API key (None for local providers)
      base_url:      HTTP endpoint root; None means 'use the SDK's built-in default'
      sdk:           which Python SDK to dispatch to ('anthropic' or 'openai')
    """
    name: str
    default_model: str
    env_key: str | None
    base_url: str | None
    sdk: str


# Registry of every provider the CLI knows about. To add a new OpenAI-compatible
# service (e.g. Together, Fireworks, DeepInfra), copy one of the entries below
# and change the URL/model. Nothing else needs editing.
PROVIDERS: dict[str, ProviderConfig] = {
    "anthropic": ProviderConfig(
        name="anthropic",
        default_model="claude-haiku-4-5-20251001",
        env_key="ANTHROPIC_API_KEY",
        base_url=None,
        sdk="anthropic",
    ),
    "openai": ProviderConfig(
        name="openai",
        default_model="gpt-4o-mini",
        env_key="OPENAI_API_KEY",
        base_url=None,  # the openai SDK defaults to https://api.openai.com/v1
        sdk="openai",
    ),
    "gemini": ProviderConfig(
        name="gemini",
        default_model="gemini-2.0-flash",
        env_key="GEMINI_API_KEY",
        # Google exposes an OpenAI-compatible endpoint — saves us a second SDK.
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        sdk="openai",
    ),
    "groq": ProviderConfig(
        name="groq",
        default_model="llama-3.3-70b-versatile",
        env_key="GROQ_API_KEY",
        base_url="https://api.groq.com/openai/v1",
        sdk="openai",
    ),
    "openrouter": ProviderConfig(
        name="openrouter",
        # OpenRouter expects 'vendor/model' ids. Default to a small, cheap model.
        default_model="anthropic/claude-haiku-4-5",
        env_key="OPENROUTER_API_KEY",
        base_url="https://openrouter.ai/api/v1",
        sdk="openai",
    ),
    "ollama": ProviderConfig(
        name="ollama",
        # Small default — fits in 2-3 GB RAM. User overrides with --model.
        default_model="llama3.2",
        # No API key. Local server URL is read from OLLAMA_BASE_URL at runtime.
        env_key=None,
        base_url="http://localhost:11434/v1",
        sdk="openai",
    ),
}


# Auto-detection priority. If multiple keys are set, we pick the first one here.
# Anthropic is first because it's the most accurate default for our task; Ollama
# is excluded so we never silently try to connect to localhost when no other
# key is set — local use is opt-in via --provider ollama.
_AUTODETECT_ORDER = ("anthropic", "openai", "gemini", "groq", "openrouter")


class LLMProvider(Protocol):
    """The contract that summarizer.py codes against.

    Any object exposing this shape can be plugged into `summarize_chunks`.
    Two implementations ship below; you can add more without touching summarizer.
    """
    name: str
    model: str

    def generate(self, prompt: str, max_tokens: int = 400) -> str: ...


class AnthropicProvider:
    """Native Anthropic client. Used when --provider anthropic (or auto-detected)."""

    def __init__(self, model: str) -> None:
        # Lazy import: only require the `anthropic` package if someone actually
        # uses this provider. Lets a user run the project without the package
        # if they only ever use, say, OpenAI.
        from anthropic import Anthropic

        # `client` reads ANTHROPIC_API_KEY from the environment automatically.
        self.client = Anthropic()
        self.model = model
        self.name = "anthropic"

    def generate(self, prompt: str, max_tokens: int = 400) -> str:
        """Send one prompt, return the assistant's text response."""
        resp = self.client.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            messages=[{"role": "user", "content": prompt}],
        )
        # `resp.content` is a list of typed blocks. Only the text ones matter
        # here (other block types like tool_use can appear in different contexts).
        text_blocks = [b.text for b in resp.content if getattr(b, "type", None) == "text"]
        return "\n".join(text_blocks).strip()


class OpenAICompatibleProvider:
    """One client for OpenAI, Gemini, Groq, OpenRouter, Ollama, vLLM, LM Studio, ..."""

    def __init__(
        self,
        model: str,
        api_key: str | None,
        base_url: str | None,
        name: str,
    ) -> None:
        # Lazy import for the same reason as AnthropicProvider above.
        from openai import OpenAI

        # `api_key or 'no-key-needed'`: the SDK insists on a non-empty string,
        # even for local servers (Ollama) that ignore the value. This satisfies
        # the SDK without affecting real servers (they validate the real key).
        self.client = OpenAI(
            api_key=api_key or "no-key-needed",
            base_url=base_url,  # None lets the SDK use api.openai.com/v1
        )
        self.model = model
        self.name = name

    def generate(self, prompt: str, max_tokens: int = 400) -> str:
        """Send one prompt via the chat-completions endpoint."""
        resp = self.client.chat.completions.create(
            model=self.model,
            max_tokens=max_tokens,
            messages=[{"role": "user", "content": prompt}],
        )
        # The response shape is `choices[0].message.content` for chat APIs.
        return (resp.choices[0].message.content or "").strip()


def resolve_provider(
    provider: str | None = None,
    model: str | None = None,
) -> LLMProvider | None:
    """Pick a concrete provider based on CLI args, env vars, or auto-detect.

    Precedence:
      1. Explicit `provider` arg (from --provider)
      2. `LLM_PROVIDER` env var
      3. Auto-detect: first provider in _AUTODETECT_ORDER whose API key is set

    Similarly for the model id:
      1. Explicit `model` arg (from --model)
      2. `LLM_MODEL` env var
      3. The provider's default_model

    Returns None when no provider can be configured (e.g. no key set, and the
    user didn't pick one explicitly). Callers treat that as 'skip the LLM step'.
    """
    # --- Step 1: pick which provider ---
    # `name` is the provider key into PROVIDERS, or None if we can't decide.
    name = provider or os.environ.get("LLM_PROVIDER")
    if name:
        # Explicit choice — validate it.
        name = name.lower()
        if name not in PROVIDERS:
            raise ValueError(
                f"Unknown provider: {name!r}. Choose from {sorted(PROVIDERS)}."
            )
        cfg = PROVIDERS[name]
        # Refuse to instantiate if the required key is missing — better than
        # crashing later with a confusing 401 from the API.
        if cfg.env_key and not os.environ.get(cfg.env_key):
            return None
    else:
        # No explicit pick — walk the autodetect list and use the first one
        # whose API key is set in the environment.
        cfg = None
        for candidate in _AUTODETECT_ORDER:
            candidate_cfg = PROVIDERS[candidate]
            if candidate_cfg.env_key and os.environ.get(candidate_cfg.env_key):
                name = candidate
                cfg = candidate_cfg
                break
        if cfg is None:
            return None

    # --- Step 2: pick which model ---
    chosen_model = model or os.environ.get("LLM_MODEL") or cfg.default_model

    # --- Step 3: pick base_url (Ollama is the only one that overrides via env) ---
    base_url = cfg.base_url
    if name == "ollama":
        base_url = os.environ.get("OLLAMA_BASE_URL", cfg.base_url)

    # --- Step 4: build the actual provider object ---
    api_key = os.environ.get(cfg.env_key) if cfg.env_key else None
    try:
        if cfg.sdk == "anthropic":
            return AnthropicProvider(chosen_model)
        else:
            return OpenAICompatibleProvider(
                model=chosen_model,
                api_key=api_key,
                base_url=base_url,
                name=name,
            )
    except ImportError:
        # The required SDK isn't installed. Treat as 'no provider available'
        # rather than crashing — the rest of the pipeline still works fine.
        return None


def describe_provider(p: LLMProvider) -> str:
    """One-line human description used in CLI output. e.g. 'openai (gpt-4o-mini)'."""
    return f"{p.name} ({p.model})"
