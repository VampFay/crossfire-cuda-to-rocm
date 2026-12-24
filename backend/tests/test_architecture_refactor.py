"""Tests for modular wave64 package, BaseModelClient async context manager, structured CLI exit codes, and Python 3.13 CI."""

from __future__ import annotations

from pathlib import Path

import pytest

from crossfire.analyzers import wave64_auditor
from crossfire.analyzers.wave64 import ast_checks, auditor, masking, rules, sarif
from crossfire.cli import (
    EXIT_FINDINGS,
    EXIT_OK,
    EXIT_SANDBOX_UNAVAILABLE,
    EXIT_USAGE_OR_CONFIG,
    build_parser,
)
from crossfire.models.base import BaseModelClient, ModelResponse

REPO_ROOT = Path(__file__).resolve().parents[2]


class TestWave64Modularization:
    def test_submodules_and_facade_reexport_identical_symbols(self):
        assert wave64_auditor.AuditFinding is rules.AuditFinding
        assert wave64_auditor.AuditConfig is rules.AuditConfig
        assert wave64_auditor._RULE_CATALOG is rules._RULE_CATALOG
        assert wave64_auditor.load_audit_config is rules.load_audit_config
        assert wave64_auditor.filter_against_baseline is rules.filter_against_baseline
        assert wave64_auditor._get_tree_sitter_parser is masking._get_tree_sitter_parser
        assert wave64_auditor._strip_cpp_comments_and_strings is masking._strip_cpp_comments_and_strings
        assert wave64_auditor._run_tree_sitter_audit is ast_checks._run_tree_sitter_audit
        assert wave64_auditor._run_regex_audit is ast_checks._run_regex_audit
        assert wave64_auditor.format_sarif is sarif.format_sarif
        assert wave64_auditor.format_markdown is sarif.format_markdown
        assert wave64_auditor.format_html is sarif.format_html
        assert wave64_auditor.audit_source is auditor.audit_source
        assert wave64_auditor.audit_path is auditor.audit_path


class TestBaseModelClientAsyncContext:
    @pytest.mark.asyncio
    async def test_async_with_closes_on_normal_exit_and_exception(self):
        class _DummyClient(BaseModelClient):
            def __init__(self) -> None:
                self.closed = 0

            async def translate(self, cuda_source: str, rag_context: str = "", error_feedback: str | None = None) -> ModelResponse:
                return ModelResponse(code=cuda_source)

            async def aclose(self) -> None:
                self.closed += 1

        c1 = _DummyClient()
        async with c1 as client:
            resp = await client.translate("__global__ void k() {}")
            assert resp.code == "__global__ void k() {}"
        assert c1.closed == 1

        c2 = _DummyClient()
        with pytest.raises(RuntimeError, match="boom"):
            async with c2:
                raise RuntimeError("boom")
        assert c2.closed == 1


class TestExitCodesAndCiMatrix:
    def test_structured_exit_code_constants_and_help_epilog(self):
        assert (EXIT_OK, EXIT_FINDINGS, EXIT_USAGE_OR_CONFIG, EXIT_SANDBOX_UNAVAILABLE) == (0, 1, 2, 3)
        help_text = build_parser().format_help()
        assert "Exit codes:" in help_text
        assert "ROCm/Docker sandbox unavailable" in help_text

    def test_ci_matrix_includes_python_313(self):
        ci_text = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
        assert '"3.13"' in ci_text
