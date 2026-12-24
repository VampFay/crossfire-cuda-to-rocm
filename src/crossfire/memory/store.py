"""
Translation memory — SQLite-backed cache of successful CUDA→ROCm translations
and proven failure-mode repair patches.

When the agent successfully translates a CUDA file, the result is cached.
On subsequent requests with the same (or similar) CUDA source, the cached
translation is returned instantly — no model call, no compile, no run.

Additionally, when the repair loop resolves a compiler or static-audit error,
the `(normalized_error_signature → working_repair_patch)` pair is stored in
`failure_repair_memory` so `debug_node` can retrieve proven fixes from prior
runs before asking the LLM to guess again.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import threading
from datetime import UTC, datetime
from pathlib import Path

from loguru import logger

from crossfire.config import settings

# ============================================================
# Schema
# ============================================================

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS translation_memory (
    cache_key TEXT PRIMARY KEY,
    cuda_source_hash TEXT NOT NULL,
    cuda_source TEXT NOT NULL,
    rocm_source TEXT NOT NULL,
    filename TEXT,
    patterns TEXT,  -- JSON array of pattern strings
    difficulty_score REAL,
    iterations INTEGER,
    tokens_used INTEGER,
    cost_usd REAL,
    latency_ms INTEGER,
    model_used TEXT,
    max_abs_error REAL,
    created_at TEXT NOT NULL,
    hit_count INTEGER DEFAULT 0,
    last_accessed TEXT
);

CREATE INDEX IF NOT EXISTS idx_cuda_hash ON translation_memory(cuda_source_hash);
CREATE INDEX IF NOT EXISTS idx_created ON translation_memory(created_at);

CREATE TABLE IF NOT EXISTS failure_repair_memory (
    error_sig_hash TEXT PRIMARY KEY,
    error_signature TEXT NOT NULL,
    rule_id TEXT,
    failed_snippet TEXT NOT NULL,
    repaired_snippet TEXT NOT NULL,
    fix_notes TEXT,
    created_at TEXT NOT NULL,
    hit_count INTEGER DEFAULT 0,
    last_accessed TEXT
);

CREATE INDEX IF NOT EXISTS idx_repair_rule_id ON failure_repair_memory(rule_id);
CREATE INDEX IF NOT EXISTS idx_repair_hits ON failure_repair_memory(hit_count DESC);
"""


# ============================================================
# Normalization (so trivial whitespace changes don't bust the cache)
# ============================================================

_COMMENT_OR_LITERAL_RE = re.compile(
    r'R"([^()\s\\]{0,16})\(.*?\)\1"'  # C++ raw string literal
    r'|"(?:\\.|[^"\\])*"'             # double-quoted string literal
    r"|'(?:\\.|[^'\\])*'"             # single-quoted char literal
    r"|//[^\n]*"                      # single-line comment
    r"|/\*.*?\*/",                    # multi-line comment
    re.DOTALL,
)

_ERROR_PATH_LINE_RE = re.compile(r"[^\s:]+\.(?:hip|cu|cpp|cuh|h|hpp):\d+(?::\d+)?:")
_ERROR_HEX_RE = re.compile(r"0x[0-9a-fA-F]+")
_ERROR_LINE_COL_RE = re.compile(r"\bline\s+\d+(?:,\s*col(?:umn)?\s+\d+)?\b", re.IGNORECASE)
_ERROR_WHITESPACE_RE = re.compile(r"\s+")


def _strip_comments_preserve_literals(match: re.Match[str]) -> str:
    token = match.group(0)
    if token.startswith(("//", "/*")):
        return ""
    return token


def _normalize_source(source: str) -> str:
    """Normalize CUDA source for hashing.

    Strips comments outside string/char literals, trailing whitespace,
    and collapses blank lines.
    """
    source = _COMMENT_OR_LITERAL_RE.sub(_strip_comments_preserve_literals, source)
    # Strip trailing whitespace per line
    lines = [line.rstrip() for line in source.splitlines()]
    # Collapse multiple blank lines
    result = []
    prev_blank = False
    for line in lines:
        is_blank = not line.strip()
        if is_blank and prev_blank:
            continue
        result.append(line)
        prev_blank = is_blank
    return "\n".join(result).strip()


def _hash_source(source: str) -> str:
    """Compute SHA256 hash of normalized source."""
    normalized = _normalize_source(source)
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def normalize_error_signature(error_text: str) -> str:
    """Normalize a compiler, runtime, or static-audit error into a stable signature.

    Strips volatile file paths, line/column numbers, and hex addresses so
    identical root-cause errors across files map to the same repair entry.
    """
    text = (error_text or "").strip()
    if not text:
        return ""
    text = _ERROR_PATH_LINE_RE.sub("<file>:<line>:", text)
    text = _ERROR_LINE_COL_RE.sub("line <n>", text)
    text = _ERROR_HEX_RE.sub("<hex>", text)
    text = _ERROR_WHITESPACE_RE.sub(" ", text).strip().lower()
    return text[:512]


def hash_error_signature(error_text: str) -> str:
    """Compute SHA256 hash of a normalized error signature."""
    sig = normalize_error_signature(error_text)
    return hashlib.sha256(sig.encode("utf-8")).hexdigest()


# ============================================================
# Translation memory store
# ============================================================

def default_translation_memory_path() -> Path:
    """Resolve the default SQLite path outside site-packages."""
    data_dir = (
        os.environ.get("CROSSFIRE_DATA_DIR")
        or settings.crossfire_data_dir
        or str(Path.home() / ".cache" / "crossfire")
    )
    return Path(data_dir) / "translation_memory.db"


class TranslationMemory:
    """SQLite-backed translation memory and failure-mode repair cache."""

    def __init__(self, db_path: str | Path | None = None):
        if db_path is None:
            db_path = default_translation_memory_path()
        resolved_path = str(db_path)
        self.db_path = resolved_path
        self._local = threading.local()
        Path(resolved_path).parent.mkdir(parents=True, exist_ok=True)
        self._init_db()
        logger.info(f"TranslationMemory initialized at {resolved_path}")

    def _get_conn(self) -> sqlite3.Connection:
        """Get a thread-local connection configured with WAL and busy timeout."""
        if not hasattr(self._local, "conn"):
            conn = sqlite3.connect(self.db_path, timeout=5.0)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("PRAGMA busy_timeout=5000")
            conn.execute("PRAGMA temp_store=MEMORY")
            self._local.conn = conn
        return self._local.conn

    def _init_db(self):
        """Initialize the database schema."""
        conn = self._get_conn()
        conn.executescript(SCHEMA_SQL)
        conn.commit()

    def lookup(self, cuda_source: str) -> dict | None:
        """Look up a cached translation.

        Returns dict with cached translation info, or None if not found.
        Updates hit_count and last_accessed on hit.
        """
        cache_key = _hash_source(cuda_source)

        conn = self._get_conn()
        row = conn.execute(
            "SELECT * FROM translation_memory WHERE cache_key = ?",
            (cache_key,),
        ).fetchone()

        if row is None:
            return None

        # Update hit count
        conn.execute(
            "UPDATE translation_memory SET hit_count = hit_count + 1, last_accessed = ? WHERE cache_key = ?",
            (datetime.now(UTC).isoformat(), cache_key),
        )
        conn.commit()

        logger.info(f"Translation memory HIT for key {cache_key[:8]}... (hits: {row['hit_count'] + 1})")
        return {
            "cache_key": row["cache_key"],
            "cuda_source": row["cuda_source"],
            "rocm_source": row["rocm_source"],
            "filename": row["filename"],
            "patterns": json.loads(row["patterns"]) if row["patterns"] else [],
            "difficulty_score": row["difficulty_score"],
            "iterations": row["iterations"],
            "tokens_used": row["tokens_used"],
            "cost_usd": row["cost_usd"],
            "latency_ms": row["latency_ms"],
            "model_used": row["model_used"],
            "max_abs_error": row["max_abs_error"],
            "created_at": row["created_at"],
            "hit_count": row["hit_count"] + 1,
        }

    def store(
        self,
        cuda_source: str,
        rocm_source: str,
        filename: str = "",
        patterns: list[str] | None = None,
        difficulty_score: float = 0.0,
        iterations: int = 0,
        tokens_used: int = 0,
        cost_usd: float = 0.0,
        latency_ms: int = 0,
        model_used: str = "local",
        max_abs_error: float | None = None,
    ) -> str:
        """Store a successful translation in memory.

        Returns the cache_key.
        """
        cache_key = _hash_source(cuda_source)
        now = datetime.now(UTC).isoformat()

        conn = self._get_conn()
        conn.execute(
            """
            INSERT OR REPLACE INTO translation_memory
            (cache_key, cuda_source_hash, cuda_source, rocm_source, filename,
             patterns, difficulty_score, iterations, tokens_used, cost_usd,
             latency_ms, model_used, max_abs_error, created_at, hit_count, last_accessed)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?)
            """,
            (
                cache_key,
                cache_key,
                cuda_source,
                rocm_source,
                filename,
                json.dumps(patterns or []),
                difficulty_score,
                iterations,
                tokens_used,
                cost_usd,
                latency_ms,
                model_used,
                max_abs_error,
                now,
                now,
            ),
        )
        conn.commit()

        logger.info(f"Translation memory STORED for key {cache_key[:8]}...")
        return cache_key

    # ------------------------------------------------------------
    # Failure-mode repair memory (error signature -> proven patch)
    # ------------------------------------------------------------

    def store_repair(
        self,
        error_text: str,
        failed_snippet: str,
        repaired_snippet: str,
        *,
        rule_id: str | None = None,
        fix_notes: str = "",
    ) -> str:
        """Store a proven `(error_signature -> working_repair)` pair.

        Returns the error_sig_hash (or empty string if error_text is blank).
        """
        sig = normalize_error_signature(error_text)
        if not sig or not repaired_snippet.strip():
            return ""

        sig_hash = hashlib.sha256(sig.encode("utf-8")).hexdigest()
        now = datetime.now(UTC).isoformat()

        conn = self._get_conn()
        conn.execute(
            """
            INSERT OR REPLACE INTO failure_repair_memory
            (error_sig_hash, error_signature, rule_id, failed_snippet,
             repaired_snippet, fix_notes, created_at, hit_count, last_accessed)
            VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?)
            """,
            (
                sig_hash,
                sig,
                rule_id,
                failed_snippet[:2000],
                repaired_snippet[:2000],
                fix_notes[:500],
                now,
                now,
            ),
        )
        conn.commit()
        logger.info(f"Failure-repair memory STORED for sig {sig_hash[:8]}... (rule={rule_id})")
        return sig_hash

    def lookup_repair(
        self,
        error_text: str,
        *,
        rule_id: str | None = None,
    ) -> dict | None:
        """Look up a proven repair patch by normalized error signature or rule ID.

        Tries exact normalized error signature first; if not found and `rule_id`
        is given, falls back to the highest-hit repair recorded for that rule.
        """
        sig = normalize_error_signature(error_text)
        conn = self._get_conn()
        row = None

        if sig:
            sig_hash = hashlib.sha256(sig.encode("utf-8")).hexdigest()
            row = conn.execute(
                "SELECT * FROM failure_repair_memory WHERE error_sig_hash = ?",
                (sig_hash,),
            ).fetchone()

        if row is None and rule_id:
            row = conn.execute(
                "SELECT * FROM failure_repair_memory WHERE rule_id = ? "
                "ORDER BY hit_count DESC, created_at DESC LIMIT 1",
                (rule_id,),
            ).fetchone()

        if row is None:
            return None

        conn.execute(
            "UPDATE failure_repair_memory SET hit_count = hit_count + 1, last_accessed = ? "
            "WHERE error_sig_hash = ?",
            (datetime.now(UTC).isoformat(), row["error_sig_hash"]),
        )
        conn.commit()

        logger.info(
            f"Failure-repair memory HIT for sig {row['error_sig_hash'][:8]}... "
            f"(hits: {row['hit_count'] + 1})"
        )
        return {
            "error_sig_hash": row["error_sig_hash"],
            "error_signature": row["error_signature"],
            "rule_id": row["rule_id"],
            "failed_snippet": row["failed_snippet"],
            "repaired_snippet": row["repaired_snippet"],
            "fix_notes": row["fix_notes"] or "",
            "created_at": row["created_at"],
            "hit_count": row["hit_count"] + 1,
        }

    def list(self, limit: int = 50) -> list[dict]:
        """List recent cached translations (most recent first)."""
        conn = self._get_conn()
        rows = conn.execute(
            "SELECT cache_key, filename, patterns, difficulty_score, iterations, "
            "tokens_used, cost_usd, latency_ms, model_used, max_abs_error, "
            "created_at, hit_count, last_accessed "
            "FROM translation_memory ORDER BY created_at DESC LIMIT ?",
            (limit,),
        ).fetchall()

        return [
            {
                "cache_key": row["cache_key"][:16] + "...",
                "filename": row["filename"],
                "patterns": json.loads(row["patterns"]) if row["patterns"] else [],
                "difficulty_score": row["difficulty_score"],
                "iterations": row["iterations"],
                "tokens_used": row["tokens_used"],
                "cost_usd": row["cost_usd"],
                "latency_ms": row["latency_ms"],
                "model_used": row["model_used"],
                "max_abs_error": row["max_abs_error"],
                "created_at": row["created_at"],
                "hit_count": row["hit_count"],
                "last_accessed": row["last_accessed"],
            }
            for row in rows
        ]

    def stats(self) -> dict:
        """Get memory statistics."""
        conn = self._get_conn()
        row = conn.execute(
            "SELECT COUNT(*) as count, "
            "COALESCE(SUM(hit_count), 0) as total_hits, "
            "AVG(latency_ms) as avg_latency, "
            "COALESCE(SUM(tokens_used * hit_count), 0) as total_tokens, "
            "COALESCE(SUM(cost_usd * hit_count), 0.0) as total_cost "
            "FROM translation_memory"
        ).fetchone()
        repair_row = conn.execute(
            "SELECT COUNT(*) as count, COALESCE(SUM(hit_count), 0) as total_hits "
            "FROM failure_repair_memory"
        ).fetchone()

        return {
            "total_entries": row["count"] or 0,
            "total_hits": row["total_hits"] or 0,
            "avg_latency_ms": round(row["avg_latency"], 2) if row["avg_latency"] else 0,
            "total_tokens_saved": row["total_tokens"] or 0,
            "total_cost_saved_usd": round(row["total_cost"], 4) if row["total_cost"] else 0.0,
            "total_repair_entries": repair_row["count"] or 0,
            "total_repair_hits": repair_row["total_hits"] or 0,
        }

    def clear(self) -> int:
        """Clear all entries. Returns translation_memory count deleted."""
        conn = self._get_conn()
        result = conn.execute("DELETE FROM translation_memory")
        conn.execute("DELETE FROM failure_repair_memory")
        conn.commit()
        count = result.rowcount
        logger.info(f"Translation memory cleared: {count} entries deleted")
        return count

    def count(self) -> int:
        """Count total entries."""
        conn = self._get_conn()
        row = conn.execute("SELECT COUNT(*) FROM translation_memory").fetchone()
        return row[0]


# ============================================================
# Singleton
# ============================================================

_memory: TranslationMemory | None = None


def get_memory() -> TranslationMemory:
    """Get the singleton TranslationMemory instance."""
    global _memory
    if _memory is None:
        _memory = TranslationMemory()
    return _memory
