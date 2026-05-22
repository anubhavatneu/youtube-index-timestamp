"""The storage + search engine of the project.

What lives here:
- The SQLite schema (regular tables + an FTS5 virtual table).
- An `Index` class that wraps every database operation we need.
- A helper that converts the user's free-form search string into a safe
  FTS5 MATCH expression.

Why SQLite + FTS5 instead of Elasticsearch / a vector DB / pickle files:
- FTS5 ships with Python's stdlib `sqlite3` module — zero install or setup.
- It has BM25 ranking (the same algorithm used by serious search engines).
- It supports `snippet(...)` for highlighting matched terms in results.
- Everything is one .db file on disk — easy to back up, share, or delete.
"""

import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path

from .chunker import Chunk


# All DDL (schema-creating SQL) lives here as a single string so `_init_db`
# can execute it in one go. We run this on every connection open with
# `CREATE ... IF NOT EXISTS`, so it's safe to call repeatedly.
SCHEMA = """
-- One row per indexed video. Holds metadata only; the searchable text lives
-- in `chunks` and `chunks_fts` below.
CREATE TABLE IF NOT EXISTS videos (
    video_id    TEXT PRIMARY KEY,    -- the 11-char YouTube id
    title       TEXT,                -- optional human-readable title
    url         TEXT NOT NULL,       -- the canonical /watch URL we built
    fetched_at  INTEGER NOT NULL     -- UNIX timestamp when we indexed it
);

-- One row per ~45-second chunk of transcript. This is the table actual
-- search hits come from. FTS5 doesn't store data itself — it indexes this.
CREATE TABLE IF NOT EXISTS chunks (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    video_id    TEXT NOT NULL REFERENCES videos(video_id) ON DELETE CASCADE,
    start_s     REAL NOT NULL,       -- seconds into the video this chunk begins
    end_s       REAL NOT NULL,       -- seconds into the video this chunk ends
    text        TEXT NOT NULL,       -- raw transcript text for the chunk
    note        TEXT                 -- optional AI-generated Markdown notes (NULL if no API key)
);

-- Lookup helper: every search that filters by video_id (or every delete-by-video)
-- can use this instead of scanning all chunks.
CREATE INDEX IF NOT EXISTS idx_chunks_video ON chunks(video_id);

-- The FTS5 virtual table. This is what makes search fast.
-- `content='chunks'` means it doesn't store its own copy of the text — it just
-- builds an inverted index referencing rows in the `chunks` table via rowid.
-- `tokenize='porter unicode61'` enables Porter stemming so a search for
-- "decorating" still finds "decorate" / "decorator" / "decorators".
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    text,
    note,
    content='chunks',
    content_rowid='id',
    tokenize='porter unicode61'
);

-- The next three triggers keep the FTS index in sync with the `chunks` table
-- automatically whenever rows are inserted, deleted, or updated. Without these,
-- the FTS index would silently get out of date.
CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
    INSERT INTO chunks_fts(rowid, text, note) VALUES (new.id, new.text, new.note);
END;

CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, text, note) VALUES('delete', old.id, old.text, old.note);
END;

CREATE TRIGGER IF NOT EXISTS chunks_au AFTER UPDATE ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, text, note) VALUES('delete', old.id, old.text, old.note);
    INSERT INTO chunks_fts(rowid, text, note) VALUES (new.id, new.text, new.note);
END;
"""


class Index:
    """The single object every other module uses to talk to the database.

    Public methods:
      has_video()    -> bool : is a video already indexed?
      delete_video() -> int  : remove a video and (via cascade) all its chunks.
      upsert_video()        : index or re-index a video. Replaces prior data.
      list_videos()  -> list : metadata for everything in the DB.
      search()       -> list : full-text search, returns ranked hits with snippets.
      chunks_for()   -> list : every chunk for one video, in chronological order.

    One Index = one .db file. Construct it once at CLI start, share it everywhere.
    """

    def __init__(self, db_path: Path | str = "notes.db") -> None:
        # `db_path` is where SQLite stores the file on disk.
        # `Path(...)` normalises strings -> Path objects for consistency.
        self.db_path = Path(db_path)
        # Run the schema immediately so the file exists and tables are ready.
        self._init_db()

    @contextmanager
    def _connect(self):
        """Open a SQLite connection, yield it, and commit+close on exit.

        We use a context manager because:
        - Every method needs the same setup (open connection, enable FK constraints).
        - Every method needs the same teardown (commit + close, even on error).
        - `with self._connect() as conn:` keeps the calling code clean.
        """
        # `conn` is a sqlite3 Connection. Each method gets a fresh one — SQLite
        # is single-file and connection-pooling here would be overkill.
        conn = sqlite3.connect(self.db_path)
        # ON DELETE CASCADE on `chunks.video_id` only works when FK enforcement
        # is enabled. SQLite ships with this OFF by default.
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            yield conn
            # If the caller didn't raise, flush their changes to disk.
            conn.commit()
        finally:
            # Always close, even if the caller blew up — prevents file locks.
            conn.close()

    def _init_db(self) -> None:
        """Run the SCHEMA script once to create tables/triggers if missing."""
        with self._connect() as conn:
            # `executescript` runs multiple statements separated by semicolons.
            conn.executescript(SCHEMA)

    def has_video(self, video_id: str) -> bool:
        """Cheap existence check used to skip re-fetching identical work."""
        with self._connect() as conn:
            cur = conn.execute("SELECT 1 FROM videos WHERE video_id = ?", (video_id,))
            # `fetchone()` returns a row tuple or None — we just care which.
            return cur.fetchone() is not None

    def delete_video(self, video_id: str) -> int:
        """Delete a video. ON DELETE CASCADE removes its chunks automatically.

        Returns the number of `videos` rows that were actually deleted (0 or 1)
        so the CLI can tell the user "Removed" vs "Not found".
        """
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM videos WHERE video_id = ?", (video_id,))
            return cur.rowcount

    def upsert_video(
        self,
        video_id: str,
        url: str,
        chunks: list[Chunk],
        title: str | None = None,
        notes: list[str | None] | None = None,
    ) -> None:
        """Insert or replace a video and all its chunks atomically.

        'Upsert' = either insert if new, or fully replace if it already exists.
        We do this by deleting first (cascade removes old chunks) then inserting
        fresh — so re-running `add` on the same URL never produces duplicates.

        Args:
          video_id: The 11-char id (primary key).
          url:      Canonical YouTube URL — what we display back to the user.
          chunks:   Chunk objects produced by the chunker.
          title:    Optional human-readable label.
          notes:    Same length as chunks; each entry is either AI-generated
                    Markdown notes OR None (when no API key is configured).
        """
        # If the caller didn't provide notes, default to a list of Nones — one
        # per chunk. This keeps the executemany loop below uniform.
        notes = notes or [None] * len(chunks)
        if len(notes) != len(chunks):
            raise ValueError("notes length must match chunks length")

        with self._connect() as conn:
            # Step 1: delete any prior version of this video. The foreign-key
            # cascade then wipes its old chunks, and the triggers above wipe
            # the corresponding FTS entries. Whole operation is one transaction.
            conn.execute("DELETE FROM videos WHERE video_id = ?", (video_id,))
            # Step 2: insert the metadata row. `int(time.time())` stores a unix
            # timestamp so we can sort by recency in `list_videos`.
            conn.execute(
                "INSERT INTO videos(video_id, title, url, fetched_at) VALUES (?, ?, ?, ?)",
                (video_id, title, url, int(time.time())),
            )
            # Step 3: bulk-insert every chunk. `executemany` is much faster than
            # one execute() per row because it reuses the prepared statement.
            conn.executemany(
                "INSERT INTO chunks(video_id, start_s, end_s, text, note) VALUES (?, ?, ?, ?, ?)",
                [
                    (video_id, c.start, c.end, c.text, note)
                    for c, note in zip(chunks, notes)
                ],
            )

    def list_videos(self) -> list[dict]:
        """Return one dict per indexed video, newest-first.

        Includes a `n_chunks` count (joined from `chunks`) so the CLI can show
        how big each video's slice of the index is.
        """
        with self._connect() as conn:
            cur = conn.execute(
                """
                SELECT v.video_id, v.title, v.url, v.fetched_at, COUNT(c.id) AS n_chunks
                FROM videos v
                LEFT JOIN chunks c ON c.video_id = v.video_id
                GROUP BY v.video_id
                ORDER BY v.fetched_at DESC
                """
            )
            # `cur.description` is a list of column descriptors; element [0] of
            # each is the column name. We use it to convert tuples -> dicts so
            # callers don't have to remember column positions.
            cols = [d[0] for d in cur.description]
            return [dict(zip(cols, row)) for row in cur.fetchall()]

    def search(
        self,
        query: str,
        limit: int = 10,
        video_id: str | None = None,
    ) -> list[dict]:
        """Full-text search across all chunks (and their AI notes).

        Returns hits ranked by BM25 — a relevance score that rewards rare
        matching terms and penalises spammy long documents. The lower the
        score, the more relevant the hit (FTS5 returns negative numbers).

        Args:
          query:    The user's raw search input (we sanitise it internally).
          limit:    Max number of hits to return.
          video_id: If provided, restrict the search to one specific video.
        """
        # Convert "decorator caching" into '"decorator" "caching"' so FTS5 can
        # safely parse it even if the user typed punctuation or quoted phrases.
        fts_query = _build_fts_query(query)
        # The SELECT joins three sources:
        #   chunks_fts (the inverted index) -> chunks (raw text) -> videos (titles).
        # `snippet(...)` returns a short excerpt with [brackets] around matched terms.
        # `bm25(...)` returns the relevance score.
        sql = """
            SELECT
                c.id, c.video_id, c.start_s, c.end_s, c.text, c.note,
                v.title, v.url,
                snippet(chunks_fts, 0, '[', ']', ' ... ', 12) AS snippet_text,
                snippet(chunks_fts, 1, '[', ']', ' ... ', 12) AS snippet_note,
                bm25(chunks_fts) AS score
            FROM chunks_fts
            JOIN chunks c ON c.id = chunks_fts.rowid
            JOIN videos v ON v.video_id = c.video_id
            WHERE chunks_fts MATCH ?
        """
        # `params` are the values we bind into the SQL `?` placeholders. Building
        # the list (instead of inlining strings) is what protects us from SQL
        # injection.
        params: list = [fts_query]
        if video_id:
            sql += " AND c.video_id = ?"
            params.append(video_id)
        # Order by score ascending = best matches first.
        sql += " ORDER BY score LIMIT ?"
        params.append(limit)

        with self._connect() as conn:
            cur = conn.execute(sql, params)
            cols = [d[0] for d in cur.description]
            return [dict(zip(cols, row)) for row in cur.fetchall()]

    def chunks_for(self, video_id: str) -> list[dict]:
        """Return every chunk for one video, ordered by start time.

        Powers the `show` command — basically "dump the whole video as notes".
        """
        with self._connect() as conn:
            cur = conn.execute(
                "SELECT id, start_s, end_s, text, note FROM chunks WHERE video_id = ? ORDER BY start_s",
                (video_id,),
            )
            cols = [d[0] for d in cur.description]
            return [dict(zip(cols, row)) for row in cur.fetchall()]


def _build_fts_query(query: str) -> str:
    """Convert a free-form user query into a safe FTS5 MATCH expression.

    Problem we're solving: FTS5's MATCH syntax has reserved characters
    (parentheses, colons, asterisks, ...). If the user types something like
    `async/await` or `foo(bar)` and we pass it raw, SQLite raises a syntax
    error. We instead split on whitespace (respecting quoted phrases) and
    wrap every term in double-quotes, which tells FTS5 'this is a literal
    token, not syntax'.

    Examples:
      'decorator caching'           -> '"decorator" "caching"'
      'async/await'                 -> '"async/await"'   (slash is harmless in quotes)
      '"event loop" decorator'      -> '"event loop" "decorator"'

    Multiple bare terms become an implicit AND in FTS5 — exactly what users
    expect ('find chunks that mention all of these words').
    """
    query = query.strip()
    if not query:
        raise ValueError("Empty search query")

    # `tokens` accumulates each parsed token (whitespace-split or quoted phrase).
    # We can't just str.split() because we want "event loop" to stay as one token.
    tokens: list[str] = []
    # `in_quote` tracks whether we're currently inside a "double-quoted phrase".
    in_quote = False
    # `buf` is the characters of the token we're currently building up.
    buf: list[str] = []
    for ch in query:
        if ch == '"':
            # Hitting a quote flips us in/out of quoted mode. On the *closing*
            # quote, also flush whatever we've buffered so far as one token.
            in_quote = not in_quote
            if not in_quote and buf:
                tokens.append("".join(buf))
                buf = []
        elif ch.isspace() and not in_quote:
            # Whitespace outside quotes = token separator. Flush the current token.
            if buf:
                tokens.append("".join(buf))
                buf = []
        else:
            buf.append(ch)
    # Don't forget the last token if the string didn't end on whitespace.
    if buf:
        tokens.append("".join(buf))

    # `safe` will hold each token re-wrapped in FTS5-safe quotes.
    safe = []
    for t in tokens:
        # Strip any stray quotes the user may have included inside a token —
        # they'd break the wrapping we're about to add.
        cleaned = t.replace('"', "")
        if not cleaned:
            continue
        # Each token becomes `"<term>"`, separated by spaces — implicit AND.
        safe.append(f'"{cleaned}"')
    if not safe:
        raise ValueError("No usable terms in query")
    return " ".join(safe)
