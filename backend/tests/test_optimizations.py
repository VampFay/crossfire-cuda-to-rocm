"""Tests verifying v1.0.0 performance optimizations and thread safety."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace


def test_audit_path_parallel_matches_serial_order(tmp_path: Path) -> None:
    """Parallel audit_path() must match serial output identically and safely."""
    from crossfire.analyzers.wave64_auditor import audit_path

    for i in range(12):
        (tmp_path / f"kernel_{i:02d}.cu").write_text(
            f"__global__ void k{i}(int* out) {{\n"
            f"    out[0] = __ballot_sync(0xffffffff, 1);\n"
            f"}}\n",
            encoding="utf-8",
        )

    serial = audit_path(tmp_path, target="cdna", max_workers=1)
    parallel = audit_path(tmp_path, target="cdna", max_workers=4)

    assert len(parallel) == len(serial) >= 12
    assert [(f.file, f.line, f.rule_id) for f in parallel] == [
        (f.file, f.line, f.rule_id) for f in serial
    ]


def test_get_rag_retriever_caches_instance_and_resets(tmp_path: Path) -> None:
    """get_rag_retriever() must return a cached instance until reset."""
    from crossfire.rag.retriever import get_rag_retriever, reset_rag_retriever_cache

    reset_rag_retriever_cache()
    try:
        persist = str(tmp_path / "rag_cache_test")
        r1 = get_rag_retriever(persist_dir=persist)
        r2 = get_rag_retriever(persist_dir=persist)
        assert r1 is r2

        reset_rag_retriever_cache()
        r3 = get_rag_retriever(persist_dir=persist)
        assert r3 is not r1
    finally:
        reset_rag_retriever_cache()


def test_load_translation_prompts_is_cached() -> None:
    """load_translation_prompts() must cache disk prompt reads."""
    from crossfire.models.openai_compat_client import load_translation_prompts

    load_translation_prompts.cache_clear()
    first = load_translation_prompts()
    second = load_translation_prompts()
    assert first == second
    info = load_translation_prompts.cache_info()
    assert info.hits >= 1
    assert info.misses == 1


def test_translation_memory_enables_wal_and_busy_timeout(tmp_path: Path) -> None:
    """TranslationMemory SQLite connections must use WAL mode and busy_timeout."""
    from crossfire.memory.store import TranslationMemory

    db_path = tmp_path / "mem.db"
    mem = TranslationMemory(db_path=db_path)
    conn = mem._get_conn()
    journal_mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
    busy_timeout = conn.execute("PRAGMA busy_timeout").fetchone()[0]
    assert str(journal_mode).lower() == "wal"
    assert int(busy_timeout) == 5000


def test_sandbox_is_available_ttl_cache(monkeypatch) -> None:
    """SandboxClient.is_available() must cache Docker probes within TTL."""
    from crossfire.sandbox.compiler import SandboxClient

    SandboxClient.reset_availability_cache()
    calls = 0

    def fake_run(cmd, **_kwargs):
        nonlocal calls
        calls += 1
        if cmd[:2] == ["docker", "--version"]:
            return SimpleNamespace(returncode=0, stdout="Docker version 27.0.0\n")
        if cmd[:2] == ["docker", "ps"]:
            return SimpleNamespace(returncode=0, stdout="abc123def456\n")
        return SimpleNamespace(returncode=1, stdout="")

    monkeypatch.setattr("crossfire.sandbox.compiler.subprocess.run", fake_run)

    try:
        c1 = SandboxClient(container="test-crossfire-ttl")
        assert c1.is_available() is True
        first_calls = calls
        assert first_calls == 2

        c2 = SandboxClient(container="test-crossfire-ttl")
        assert c2.is_available() is True
        assert calls == first_calls  # served from TTL cache

        SandboxClient.reset_availability_cache()
        assert c2.is_available() is True
        assert calls == first_calls + 2
    finally:
        SandboxClient.reset_availability_cache()


def test_planner_prunes_ignored_dirs_early(tmp_path: Path) -> None:
    """inventory_repository() and resolve_dependency_dag() must prune ignored dirs."""
    from crossfire.migration.planner import inventory_repository, resolve_dependency_dag

    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "main.cu").write_text(
        '#include "helper.cuh"\n__global__ void k() {}\n',
        encoding="utf-8",
    )
    (tmp_path / "src" / "helper.cuh").write_text(
        "__device__ inline int add1(int x) { return x + 1; }\n",
        encoding="utf-8",
    )
    for ignored in (".git", "build", "node_modules", "vendor"):
        d = tmp_path / ignored / "nested"
        d.mkdir(parents=True)
        (d / "skip.cu").write_text("__global__ void skip() {}\n", encoding="utf-8")

    inv = inventory_repository(tmp_path)
    inv_names = {item.path.name for item in inv}
    assert inv_names == {"main.cu", "helper.cuh"}

    dag = resolve_dependency_dag(tmp_path)
    assert len(dag) == 1
    assert dag[0]["path"] == "src/main.cu"
    assert dag[0]["dependencies"] == ["src/helper.cuh"]


def test_audit_source_parses_tree_sitter_once(monkeypatch) -> None:
    """audit_source() must invoke tree-sitter parser.parse() at most once per file."""
    from crossfire.analyzers import wave64_auditor

    real_parser = wave64_auditor._get_tree_sitter_parser()
    if real_parser is None:
        return

    calls = 0

    class CountingParser:
        def parse(self, data: bytes):
            nonlocal calls
            calls += 1
            return real_parser.parse(data)

    monkeypatch.setattr(wave64_auditor, "_get_tree_sitter_parser", lambda: CountingParser())
    src = (
        '__global__ void k(int* out) {\n'
        '    // __ballot_sync(0xffffffff, 1)\n'
        '    const char* s = "__ballot_sync(0xffffffff, 1)";\n'
        '    out[0] = __ballot_sync(0xffffffff, 1);\n'
        '}\n'
    )
    findings = wave64_auditor.audit_source(src, filename="k.cu", target="cdna")
    assert calls == 1
    assert any(f.rule_id == "CF-W64-002" for f in findings)


def test_cpp_comment_and_string_maskers_preserve_newlines() -> None:
    """Regex-based comment/string maskers must preserve line count and string literals."""
    from crossfire.analyzers.wave64_auditor import (
        _mask_cpp_comments_only,
        _strip_cpp_comments_and_strings,
    )

    src = (
        'int a = 1; // comment\n'
        '/* multi\nline */\n'
        'const char* s = "hello /* not comment */";\n'
        'const char* r = R"DELIM(raw\nstring)DELIM";\n'
    )
    code_only = _strip_cpp_comments_and_strings(src)
    comments_only = _mask_cpp_comments_only(src)

    assert len(code_only) == len(src)
    assert len(comments_only) == len(src)
    assert code_only.count("\n") == src.count("\n")
    assert comments_only.count("\n") == src.count("\n")
    assert "comment" not in code_only
    assert "hello" not in code_only
    assert '"hello /* not comment */"' in comments_only
    assert "multi" not in comments_only


def test_job_store_memory_fallback_is_bounded() -> None:
    """JobStore in-memory fallback must evict oldest entries past _memory_max_entries."""
    from crossfire.jobs.store import JobStore
    from crossfire.schemas import JobStatus, TranslationResult

    store = JobStore.__new__(JobStore)
    import threading
    from collections import OrderedDict

    store._redis = None
    store._pool = None
    store._sync_redis = None
    store._use_redis = False
    store._lock = threading.Lock()
    store._memory = OrderedDict()
    store._memory_max_entries = 3
    store._memory_ttl_seconds = 86400.0

    for i in range(5):
        res = TranslationResult(job_id=f"job-{i}", status=JobStatus.DONE, cuda_source="int x;", filename="k.cu")
        store.set(f"job-{i}", res)

    assert len(store._memory) == 3
    assert store.get("job-0") is None
    assert store.get("job-1") is None
    assert store.get("job-4") is not None
