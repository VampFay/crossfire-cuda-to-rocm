"""Edge-case hardening tests: forked-PR comment safety, HTML/Markdown escaping, and optional dependency isolation."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from crossfire.analyzers.wave64_auditor import (
    AuditFinding,
    format_html,
    format_markdown,
)
from crossfire.cli import main as cli_main

REPO_ROOT = Path(__file__).resolve().parents[2]


class TestForkedPrAndActionEscaping:
    def test_action_yml_skips_forked_prs_and_escapes_html_in_markdown(self):
        action_path = REPO_ROOT / ".github" / "actions" / "audit" / "action.yml"
        content = action_path.read_text(encoding="utf-8")
        assert "PR_HEAD_REPO: ${{ github.event.pull_request.head.repo.full_name }}" in content
        assert "if pr_head_repo and repo and pr_head_repo != repo:" in content
        assert "Skipping PR summary comment on forked pull request" in content
        assert "import html" in content
        assert "html.escape(" in content


class TestHtmlAndMarkdownEscaping:
    def test_escapes_cpp_templates_cuda_launches_and_script_tags(self):
        finding = AuditFinding(
            rule_id="CF-CDNA-001",
            severity="warning",
            file="kernels/<bad>&file.cu",
            line=15,
            column=5,
            snippet='std::vector<float> v; my_kernel<<<grid, block>>>(tex2D<float>(t, x, y) & 1); <script>alert("x")</script>',
            message="Detected tex2D<float> & <<<grid, block>>> | pipe",
            suggestion="Replace tex2D<float> with buffer[idx] & bounds check.",
        )

        md = format_markdown([finding])
        assert "<float>" not in md
        assert "<<<grid" not in md
        assert "<script>" not in md
        assert "&lt;float&gt;" in md
        assert "&lt;&lt;&lt;grid, block&gt;&gt;&gt;" in md
        assert "&amp;" in md
        assert "\\|" in md

        html_out = format_html([finding])
        assert "<float>" not in html_out
        assert "<<<grid" not in html_out
        assert "<script>" not in html_out
        assert "&lt;float&gt;" in html_out
        assert "&lt;&lt;&lt;grid, block&gt;&gt;&gt;" in html_out
        assert "&lt;script&gt;alert(&quot;x&quot;)&lt;/script&gt;" in html_out

    def test_cli_audit_markdown_and_html_formats(self, capsys):
        rc_md = cli_main(
            ["audit", str(REPO_ROOT / "samples" / "cuda" / "19_textures.cu"), "--format", "markdown", "--fail-on", "none"]
        )
        assert rc_md == 0
        md_out = capsys.readouterr().out
        assert "# Crossfire Wave64 & ROCm Audit Report" in md_out
        assert "&lt;float&gt;" in md_out
        assert "<float>" not in md_out

        rc_html = cli_main(
            ["audit", str(REPO_ROOT / "samples" / "cuda" / "19_textures.cu"), "--format", "html", "--fail-on", "none"]
        )
        assert rc_html == 0
        html_out = capsys.readouterr().out
        assert "<!DOCTYPE html>" in html_out
        assert "&lt;float&gt;" in html_out
        assert "<float>" not in html_out


class TestOptionalDependencyIsolation:
    def test_audit_and_schema_work_without_server_rag_or_llm_extras(self):
        script = r"""
import importlib.abc
import sys

BLOCKED = {
    "fastapi", "uvicorn", "chromadb", "sentence_transformers",
    "langgraph", "langchain_core", "openai", "redis", "numpy", "httpx", "torch",
}

class _Blocker(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname.split(".")[0] in BLOCKED:
            raise ImportError(f"Blocked optional dependency: {fullname}")
        return None

sys.meta_path.insert(0, _Blocker())

from crossfire.cli import main

for fmt in ("terminal", "json", "sarif", "markdown", "html"):
    rc = main(["audit", "samples/cuda/06_custom_reduce.cu", "--format", fmt, "--fail-on", "none"])
    assert rc == 0, f"audit --format {fmt} failed with rc={rc}"

rc_schema = main(["schema", "audit-report"])
assert rc_schema == 0, f"schema failed with rc={rc_schema}"
print("ISOLATION_OK")
"""
        proc = subprocess.run(
            [sys.executable, "-c", script],
            cwd=str(REPO_ROOT),
            env={"PYTHONPATH": str(REPO_ROOT / "src")},
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
        assert "ISOLATION_OK" in proc.stdout
