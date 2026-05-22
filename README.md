# YouTube Tutorial → Searchable Indexed Notes

Turn any YouTube tutorial into a local, full-text-searchable knowledge base. Every search hit comes back with a `HH:MM:SS` timestamp and a clickable link that jumps straight into the video at that moment.

## How it works

1. **Fetch** — pulls the time-coded transcript via `youtube-transcript-api` (no API key, no audio download).
2. **Chunk** — groups consecutive caption lines into ~45-second blocks that end on sentence boundaries.
3. **(Optional) Summarize** — if any supported LLM provider is configured, each chunk is rewritten as concise Markdown bullet notes. Supports **Anthropic, OpenAI, Google Gemini, Groq, OpenRouter, and Ollama (local)** out of the box; any OpenAI-compatible API can be plugged in by adding one entry to [providers.py](src/providers.py).
4. **Index** — chunks (and notes) are stored in SQLite with an FTS5 full-text index.
5. **Search** — a `bm25`-ranked search returns matching chunks, snippet highlights, and deep links like `https://www.youtube.com/watch?v=VIDEO_ID&t=312s`.

## Tech stack

| Piece              | Library / Tool                            | Why                                                                 |
| ------------------ | ----------------------------------------- | ------------------------------------------------------------------- |
| Transcript fetch   | `youtube-transcript-api`                  | Pulls captions + timestamps without any API key or audio download.  |
| CLI                | `click`                                   | Clean subcommand-based CLI (`add`, `search`, `list`, `show`, ...).  |
| Pretty terminal    | `rich`                                    | Colored output, tables, Markdown rendering of notes in the terminal.|
| Storage + search   | `sqlite3` + **FTS5** (Python stdlib)      | Zero-setup full-text search with BM25 ranking and snippet highlighting. |
| AI notes (optional)| `anthropic` + `openai` SDKs               | Multi-provider: Anthropic, OpenAI, Gemini, Groq, OpenRouter, Ollama. |
| Language           | Python ≥ 3.10                             | Uses modern type hints (`list[...]`, `X \| None`).                  |

## Project layout

```
youtube-index-timestamp/
├── main.py                  # python main.py <command>
├── requirements.txt
├── README.md
└── src/
    ├── cli.py               # click CLI: add / search / list / show / remove / providers
    ├── fetcher.py           # youtube-transcript-api wrapper
    ├── chunker.py           # group transcript segments into ~45s chunks
    ├── summarizer.py        # optional: LLM-generated Markdown notes
    ├── providers.py         # multi-provider LLM abstraction (Anthropic + OpenAI-compatible)
    ├── indexer.py           # SQLite + FTS5 storage and search
    └── utils.py             # video id parsing, timestamp formatting, link builder
```

## Setup

Run these from the project directory (`C:\Users\Anubhav\Desktop\youtube-index-timestamp`).

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate          # PowerShell / cmd
# source .venv/Scripts/activate # Git Bash on Windows

# 2. Install dependencies
pip install -r requirements.txt

# 3. (Optional) enable AI-generated Markdown notes — pick any ONE provider:
set ANTHROPIC_API_KEY=sk-ant-...        # Claude        (cmd)
set OPENAI_API_KEY=sk-...               # GPT-4o, etc.
set GEMINI_API_KEY=...                  # Google Gemini
set GROQ_API_KEY=gsk_...                # Groq (Llama / Mixtral, very fast)
set OPENROUTER_API_KEY=sk-or-...        # OpenRouter (proxy for many models)
# Ollama (local, no key): start `ollama serve` and pass --provider ollama
```

If you skip step 3, everything still works — search will just hit the raw transcript text instead of AI-polished notes.

### Supported LLM providers

| Provider     | Default model               | API key env var      | Notes                                  |
| ------------ | --------------------------- | -------------------- | -------------------------------------- |
| `anthropic`  | `claude-haiku-4-5-20251001` | `ANTHROPIC_API_KEY`  | Native SDK. Best default for accuracy. |
| `openai`     | `gpt-4o-mini`               | `OPENAI_API_KEY`     | Cheap and reliable.                    |
| `gemini`     | `gemini-2.0-flash`          | `GEMINI_API_KEY`     | Via OpenAI-compatible endpoint.        |
| `groq`       | `llama-3.3-70b-versatile`   | `GROQ_API_KEY`       | Llama models on Groq (very fast).      |
| `openrouter` | `anthropic/claude-haiku-4-5`| `OPENROUTER_API_KEY` | Proxy for hundreds of models.          |
| `ollama`     | `llama3.2`                  | (none — local)       | Run `ollama serve` first. Free.        |

**Selection rules** (highest precedence first):

1. `--provider` / `--model` CLI flags on `add`
2. `LLM_PROVIDER` / `LLM_MODEL` env vars
3. Auto-detect — first provider whose API key env var is set, in order: anthropic, openai, gemini, groq, openrouter

Run `python main.py providers` to see what's currently active.

## Usage

The CLI is exposed as `python main.py <command>`.

### Add a video

```bash
python main.py add "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
python main.py add dQw4w9WgXcQ --title "Rick Astley — Never Gonna Give You Up"
python main.py add https://youtu.be/dQw4w9WgXcQ --chunk-seconds 60
python main.py add <url> --no-summarize                        # skip LLM even if a key is set

# Pick a specific provider / model:
python main.py add <url> --provider openai
python main.py add <url> --provider openai --model gpt-4o
python main.py add <url> --provider gemini --model gemini-2.0-flash
python main.py add <url> --provider groq --model llama-3.1-8b-instant
python main.py add <url> --provider ollama --model llama3.2    # local, free
```

To see which provider is active right now:

```bash
python main.py providers
```

Accepted forms: full `youtube.com/watch?v=...`, `youtu.be/...`, `/shorts/`, `/embed/`, or a raw 11-char id.

### Search

```bash
python main.py search "list comprehension"
python main.py search "async await" --limit 5
python main.py search "decorator" --video dQw4w9WgXcQ      # restrict to one video
python main.py search "neural network" --no-show-notes     # hide AI notes, show snippets only
```

Each result prints:

```
1. Python Crash Course @ 12:34
   https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=754s
   ... a [decorator] is just a function that wraps another ...
   - **Decorator**: a callable that returns a modified version of another callable.
   - Common uses: logging, caching (`@functools.cache`), access control.
```

Click the URL in any modern terminal and YouTube opens at the right second.

### List indexed videos

```bash
python main.py list
```

### Dump all chunks for a video (study mode)

```bash
python main.py show dQw4w9WgXcQ                # shows AI notes when available
python main.py show dQw4w9WgXcQ --show-text    # shows raw transcript instead
```

### Remove a video

```bash
python main.py remove dQw4w9WgXcQ
```

### Use a different database file

```bash
python main.py --db ./study/python-course.db add <url>
python main.py --db ./study/python-course.db search "decorator"
```

## What to expect

- **First `add` for a long video** with `ANTHROPIC_API_KEY` set: a 30-minute tutorial produces ~40 chunks, so ~40 Claude Haiku calls. Expect 30-90 seconds and a small API cost (cents). Without the key it finishes in 1-3 seconds.
- **Searches** are effectively instant — they hit a local SQLite FTS5 index.
- **Bad URLs** (private, members-only, transcript disabled, region-locked) print a clear error and exit non-zero without corrupting your index.
- **Re-adding** the same video replaces its chunks (no duplicates).
- **The database** is just one file (`notes.db` by default) — back it up by copying that file.

## Search query syntax

The query string is automatically converted into safe FTS5 syntax. You can:

- Pass multiple words: `python main.py search "decorator caching"` — finds chunks containing **both** words (any order).
- Use quoted phrases: `python main.py search '"list comprehension"'` — finds the exact phrase.
- Punctuation in your query is ignored, so `async/await` is safe.

## Troubleshooting

- **`Cannot fetch transcript: ...`** — the video has captions disabled, is private, or geo-blocked. Try another video; the index is unaffected.
- **`ANTHROPIC_API_KEY not set ...`** — informational. The video is still indexed using raw transcript text.
- **`No matches.`** — your query terms don't appear in any indexed chunk; try broader terms or check `python main.py list` to confirm the video is indexed.
