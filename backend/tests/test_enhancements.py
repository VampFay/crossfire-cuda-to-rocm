"""Tests for v1.0.0 enhancements: JSON Schema export, VS Code problemMatcher, and GitHub Action PR comment support."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from crossfire.analyzers.wave64_auditor import audit_path, format_json
from crossfire.cli import main as cli_main
from crossfire.schemas import (
    EXPORTABLE_SCHEMAS,
    JSON_SCHEMA_DRAFT,
    AuditFindingSchema,
    AuditReportSchema,
    export_json_schema,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


class TestJsonSchemaExport:
    def test_audit_report_schema_validates_real_audit_json(self):
        findings = audit_path(REPO_ROOT / "samples" / "cuda")
        assert len(findings) > 0
        raw_json = format_json(findings)
        parsed = AuditReportSchema.model_validate_json(raw_json)
        assert parsed.summary.total == len(findings)
        assert len(parsed.findings) == len(findings)
        assert isinstance(parsed.findings[0], AuditFindingSchema)

    def test_export_json_schema_all_and_individual(self):
        bundle = export_json_schema("all")
        assert bundle["$schema"] == JSON_SCHEMA_DRAFT
        assert set(bundle["schemas"].keys()) == set(EXPORTABLE_SCHEMAS.keys())

        for key in EXPORTABLE_SCHEMAS:
            single = export_json_schema(key)
            assert single["$schema"] == JSON_SCHEMA_DRAFT
            assert "properties" in single

    def test_export_json_schema_unknown_raises(self):
        with pytest.raises(ValueError, match="Unknown schema"):
            export_json_schema("does-not-exist")

    def test_cli_schema_stdout_and_file(self, tmp_path: Path, capsys):
        rc = cli_main(["schema", "migration-plan"])
        assert rc == 0
        out = json.loads(capsys.readouterr().out)
        assert out["$schema"] == JSON_SCHEMA_DRAFT
        assert "total_files" in out["properties"]

        out_file = tmp_path / "schemas.json"
        rc2 = cli_main(["schema", "all", "--output", str(out_file)])
        assert rc2 == 0
        saved = json.loads(out_file.read_text(encoding="utf-8"))
        assert "audit-report" in saved["schemas"]
        assert "migration-plan" in saved["schemas"]


class TestVsCodeProblemMatcher:
    def test_template_is_valid_json_and_matches_real_audit_output(self, capsys):
        template_path = REPO_ROOT / "docs" / "templates" / "vscode-tasks.json"
        data = json.loads(template_path.read_text(encoding="utf-8"))
        assert data["version"] == "2.0.0"
        assert len(data["tasks"]) >= 2

        pattern_cfg = data["tasks"][0]["problemMatcher"]["pattern"]
        regex = re.compile(pattern_cfg["regexp"])

        findings = audit_path(REPO_ROOT / "samples" / "cuda")
        rc = cli_main(["audit", str(REPO_ROOT / "samples" / "cuda"), "--fail-on", "none"])
        assert rc == 0
        rendered = capsys.readouterr().out

        matches = []
        for line in rendered.splitlines():
            m = regex.match(line)
            if m:
                matches.append(m)

        assert len(matches) == len(findings)
        first = matches[0]
        assert first.group(pattern_cfg["file"]).endswith(".cu")
        assert int(first.group(pattern_cfg["line"])) >= 1
        assert int(first.group(pattern_cfg["column"])) >= 1
        assert first.group(pattern_cfg["severity"]) in {"ERROR", "WARNING", "INFO"}
        assert first.group(pattern_cfg["code"]).startswith("CF-")
        assert len(first.group(pattern_cfg["message"])) > 5


class TestGitHubActionPrComment:
    def test_action_yml_defines_comment_pr_inputs_and_step(self):
        action_path = REPO_ROOT / ".github" / "actions" / "audit" / "action.yml"
        content = action_path.read_text(encoding="utf-8")
        assert "comment-pr:" in content
        assert "github-token:" in content
        assert "<!-- crossfire-wave64-audit -->" in content
        assert "Post PR summary comment" in content

        try:
            import yaml
        except ImportError:
            return

        parsed = yaml.safe_load(content)
        assert "comment-pr" in parsed["inputs"]
        assert parsed["inputs"]["comment-pr"]["default"] == "false"
        assert "github-token" in parsed["inputs"]
        step_names = [s.get("name") for s in parsed["runs"]["steps"]]
        assert "Post PR summary comment" in step_names
