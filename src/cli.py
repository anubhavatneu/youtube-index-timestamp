"""The command-line interface — the only file the user directly interacts with.

This is the 'orchestrator' of the project: every subcommand here is a thin
glue function that pulls together pieces from the other modules:
  fetcher -> chunker -> (summarizer) -> indexer -> (later) -> indexer.search

We use `click` for the CLI plumbing (subcommands, options, --help text) and
`rich` for the pretty terminal output (colors, tables, Markdown rendering).
"""

from pathlib import Path

import click
from rich.console import Console
from rich.markdown import Markdown
from rich.table import Table

from .chunker import chunk_segments
from .fetcher import TranscriptFetchError, fetch_transcript
from .indexer import Index
from .providers import PROVIDERS, describe_provider, resolve_provider
from .summarizer import summarize_chunks
from .utils import extract_video_id, format_timestamp, youtube_link


# `console` is the Rich object every subcommand prints through. Creating one
# at module level (instead of inside each function) means consistent styling
# and a single place to reconfigure if we ever want, e.g., log-to-file mode.
console = Console()


@click.group()
@click.option(
    "--db",
    "db_path",  # name of the parameter passed to `cli`; lets us rename --db without renaming the var
    default="notes.db",
    show_default=True,
    type=click.Path(dir_okay=False, path_type=Path),
    help="Path to the SQLite index file.",
)
@click.pass_context
def cli(ctx: click.Context, db_path: Path) -> None:
    """Top-level command. Doesn't do anything itself; just wires up `--db`.

    `ctx.obj` is click's official way to pass shared state to subcommands.
    We open the Index here once and every subcommand below receives it via
    `@click.pass_obj` — that way the DB is opened, schema initialised, and
    foreign keys turned on before any subcommand runs.
    """
    ctx.obj = Index(db_path)


@cli.command()
@click.argument("url_or_id")  # positional arg: the YouTube URL or raw id
@click.option("--title", default=None, help="Optional human-readable title to store.")
@click.option(
    "--chunk-seconds",
    default=45.0,
    show_default=True,
    type=float,
    help="Target seconds per chunk.",
)
@click.option(
    "--summarize/--no-summarize",
    # `default=None` means 'auto-detect': we'll summarize iff a provider is available.
    # If the user passes either flag explicitly, that wins.
    default=None,
    help="Generate Markdown notes via an LLM. Defaults to ON when a provider is available.",
)
@click.option(
    "--provider",
    type=click.Choice(sorted(PROVIDERS), case_sensitive=False),
    default=None,
    help="LLM provider. Defaults to LLM_PROVIDER env var, else auto-detect by available key.",
)
@click.option(
    "--model",
    default=None,
    help="Model id (overrides the provider's default). Also LLM_MODEL env var.",
)
@click.pass_obj
def add(
    index: Index,
    url_or_id: str,
    title: str | None,
    chunk_seconds: float,
    summarize: bool | None,
    provider: str | None,
    model: str | None,
) -> None:
    """The 'index a new video' command — the main pipeline of the project.

    Pipeline:
      1. Parse the URL/id into the canonical 11-char `video_id`.
      2. Fetch the time-coded transcript from YouTube.
      3. Group small fragments into ~45-second chunks.
      4. (Optional) Send each chunk through Claude for Markdown notes.
      5. Persist everything to SQLite (replacing prior data for this video).
    """
    # --- Step 1: video id ---
    try:
        # `video_id` is the canonical 11-char id we'll use as the primary key.
        video_id = extract_video_id(url_or_id)
    except ValueError as e:
        # `click.BadParameter` makes click print a usage error and exit cleanly.
        raise click.BadParameter(str(e))

    # `url` is the canonical /watch URL we store back in the videos table. We
    # rebuild it from `video_id` rather than reusing the user's input so the
    # value in the DB is always normalised (no extra params, no shorts links).
    url = f"https://www.youtube.com/watch?v={video_id}"
    console.print(f"[bold cyan]Fetching transcript[/] for [white]{video_id}[/] ...")

    # --- Step 2: transcript ---
    try:
        # `segments` = the raw caption fragments straight from YouTube.
        segments = fetch_transcript(video_id)
    except TranscriptFetchError as e:
        console.print(f"[red]Error:[/] {e}")
        # Exit non-zero so this is detectable in scripts/pipelines.
        raise SystemExit(1)

    console.print(f"  pulled [green]{len(segments)}[/] transcript segments")

    # --- Step 3: chunking ---
    # `chunks` is the list of paragraph-sized blocks ready to index.
    chunks = chunk_segments(segments, target_seconds=chunk_seconds)
    console.print(f"  grouped into [green]{len(chunks)}[/] chunks (~{chunk_seconds:.0f}s each)")

    # --- Step 4: optional AI summarisation ---
    # `notes` will be a parallel list to `chunks`; each entry is either
    # Markdown notes (str) or None (we'll index raw text only).
    notes: list[str | None]

    # Decide whether to even try summarising. If the user passed --no-summarize,
    # we always skip. Otherwise, we try (and fall back gracefully if no provider).
    if summarize is False:
        notes = [None] * len(chunks)
    else:
        # Try to resolve a provider once, up front. This way we can either show
        # a 'using X' message before the loop, or warn clearly if nothing is set.
        try:
            llm = resolve_provider(provider=provider, model=model)
        except ValueError as e:
            # Unknown provider name -> user error, abort cleanly.
            raise click.BadParameter(str(e))

        if llm is None:
            # Either: --summarize was explicitly requested, OR auto-detect found nothing.
            if summarize is True:
                # The user asked for it but there's no usable provider — explain.
                console.print(
                    "[yellow]No LLM provider available[/] (no API key set and no "
                    "--provider given) — indexing raw transcript chunks instead."
                )
            notes = [None] * len(chunks)
        else:
            console.print(
                f"  generating notes via [bold]{describe_provider(llm)}[/] for {len(chunks)} chunks ..."
            )
            # `console.status(...)` shows a spinner while the API calls run.
            with console.status(f"Calling {llm.name}..."):
                notes = list(summarize_chunks(chunks, provider=llm))  # type: ignore[arg-type]

    # --- Step 5: persist ---
    index.upsert_video(video_id=video_id, url=url, chunks=chunks, title=title, notes=notes)
    console.print(f"[bold green]Indexed[/] {video_id} ({len(chunks)} chunks) -> {index.db_path}")


@cli.command()
@click.argument("query")  # the search string (can contain spaces, quotes, etc.)
@click.option("--limit", default=10, show_default=True, type=int, help="Max results.")
@click.option("--video", "video_id", default=None, help="Restrict search to one video id.")
@click.option("--show-notes/--no-show-notes", default=True, help="Show generated notes when present.")
@click.pass_obj
def search(index: Index, query: str, limit: int, video_id: str | None, show_notes: bool) -> None:
    """Search the index. The whole reason the project exists.

    For each hit we print: rank, title, timestamp, deep link, snippet,
    and (optionally) the AI-generated Markdown notes — rendered as
    real Markdown thanks to Rich.
    """
    # `hits` is a list of dicts coming from FTS5 with snippet highlights baked in.
    hits = index.search(query, limit=limit, video_id=video_id)
    if not hits:
        console.print("[yellow]No matches.[/]")
        return

    console.print(f"[bold]{len(hits)}[/] result(s) for [cyan]{query!r}[/]\n")
    # `enumerate(..., 1)` so the displayed rank starts at 1, not 0.
    for i, h in enumerate(hits, 1):
        # `ts` is the human-friendly timestamp string, e.g. '12:34'.
        ts = format_timestamp(h["start_s"])
        # `link` is the YouTube URL that opens the video at that exact second.
        link = youtube_link(h["video_id"], h["start_s"])
        # Prefer the stored title; fall back to video id if no title was set.
        title = h["title"] or h["video_id"]
        console.print(f"[bold]{i}.[/] [magenta]{title}[/] @ [green]{ts}[/]")
        console.print(f"   [blue underline]{link}[/]")
        # `snippet` is FTS5's highlighted excerpt around the matched terms.
        snippet = h.get("snippet_text") or ""
        if snippet:
            console.print(f"   {snippet}")
        # If AI notes were generated for this chunk, render them as Markdown
        # so bullets and **bold** show up properly in the terminal.
        if show_notes and h.get("note"):
            console.print(Markdown(h["note"]))
        console.print()  # blank line between hits for readability


@cli.command(name="list")  # `list` is a builtin; the `name=` tells click to still expose it as `list` to the user
@click.pass_obj
def list_cmd(index: Index) -> None:
    """Show one row per indexed video with chunk counts and URLs."""
    # `videos` is the list of dicts from the DB, newest-first.
    videos = index.list_videos()
    if not videos:
        console.print("[yellow]No videos indexed yet.[/] Try: [cyan]python main.py add <url>[/]")
        return

    # `table` is a Rich Table — renders as a nicely-aligned ASCII table.
    table = Table(show_header=True, header_style="bold cyan")
    table.add_column("Video ID")
    table.add_column("Title")
    table.add_column("Chunks", justify="right")
    table.add_column("URL")
    for v in videos:
        # `or '-'` handles the case where no title was supplied at index time.
        table.add_row(v["video_id"], v["title"] or "-", str(v["n_chunks"]), v["url"])
    console.print(table)


@cli.command()
@click.argument("video_id")
@click.option("--show-notes/--show-text", default=True, help="Show generated notes (if any) vs raw transcript text.")
@click.pass_obj
def show(index: Index, video_id: str, show_notes: bool) -> None:
    """Dump every chunk of a video in order — basically 'study mode'.

    Each chunk prints with its timestamp and deep link, then the body
    (either AI notes or raw transcript depending on `--show-notes/--show-text`).
    """
    # We accept either a raw id or a URL here too. Be lenient: if URL parsing
    # fails, just trust that the user gave us an id.
    try:
        vid = extract_video_id(video_id)
    except ValueError:
        vid = video_id

    # `chunks` is the ordered list of stored chunk dicts for this video.
    chunks = index.chunks_for(vid)
    if not chunks:
        console.print(f"[yellow]No chunks indexed for {vid}.[/]")
        return

    for c in chunks:
        ts = format_timestamp(c["start_s"])
        link = youtube_link(vid, c["start_s"])
        console.print(f"[bold green]{ts}[/]  [blue underline]{link}[/]")
        # Decide which body to show. `--show-notes` is the default but we
        # silently fall back to raw text when there are no notes.
        body = c["note"] if (show_notes and c.get("note")) else c["text"]
        if show_notes and c.get("note"):
            # AI notes are Markdown — render as Markdown.
            console.print(Markdown(body))
        else:
            # Raw transcript is just plain text.
            console.print(body)
        console.print()


@cli.command()
@click.argument("video_id")
@click.pass_obj
def remove(index: Index, video_id: str) -> None:
    """Delete a video and all its chunks. ON DELETE CASCADE does the actual work."""
    # Same lenient parsing as `show`.
    try:
        vid = extract_video_id(video_id)
    except ValueError:
        vid = video_id
    # `n` is the number of `videos` rows actually deleted — 0 if not found.
    n = index.delete_video(vid)
    if n:
        console.print(f"[green]Removed[/] {vid}")
    else:
        console.print(f"[yellow]Not found:[/] {vid}")


@cli.command(name="providers")
def providers_cmd() -> None:
    """List supported LLM providers and show which one is currently active."""
    import os
    # Resolve the *current* default the same way `add` would — so this command
    # tells the user exactly what `python main.py add <url>` is about to use.
    current = resolve_provider()
    active_name = current.name if current else None
    active_model = current.model if current else None

    table = Table(show_header=True, header_style="bold cyan")
    table.add_column("Provider")
    table.add_column("Default model")
    table.add_column("API key env")
    table.add_column("Key set?", justify="center")
    table.add_column("Active", justify="center")
    for name, cfg in PROVIDERS.items():
        key_set = "—" if cfg.env_key is None else ("yes" if os.environ.get(cfg.env_key) else "no")
        is_active = "★" if name == active_name else ""
        table.add_row(name, cfg.default_model, cfg.env_key or "(none)", key_set, is_active)
    console.print(table)

    if current:
        console.print(f"\nCurrent default: [bold green]{describe_provider(current)}[/]")
    else:
        console.print(
            "\n[yellow]No provider active.[/] Set one of the API key env vars, "
            "or pass [cyan]--provider[/] explicitly to `add`."
        )


def main() -> None:
    """Console-script entrypoint. Tiny wrapper so packaging can target a function name."""
    cli()


# Allows `python -m src.cli` in addition to `python main.py`.
if __name__ == "__main__":
    main()
