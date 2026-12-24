"""Tests for v1.0.0 launch triggers: Marketplace action.yml, pre-commit, README badges, and release notes."""

from __future__ import annotations

from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_root_action_is_valid_and_no_duplicate_nested_action() -> None:
    root_action = yaml.safe_load((REPO_ROOT / "action.yml").read_text(encoding="utf-8"))
    assert not (REPO_ROOT / ".github/actions/audit/action.yml").exists()

    assert root_action["name"] == "Crossfire Wave64 & ROCm Audit"
    assert "branding" in root_action
    assert root_action["branding"]["icon"] == "shield"
    assert root_action["branding"]["color"] == "red"
    assert root_action["runs"]["using"] == "composite"


def test_pre_commit_hooks_yaml_exposes_crossfire_audit() -> None:
    hooks = yaml.safe_load((REPO_ROOT / ".pre-commit-hooks.yaml").read_text(encoding="utf-8"))
    assert isinstance(hooks, list) and len(hooks) >= 1
    ids = {h["id"] for h in hooks}
    assert "crossfire-audit" in ids


def test_readme_contains_launch_badges_and_proof_of_value() -> None:
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "https://pypi.org/project/crossfire-rocm/" in readme
    assert "benchmarks/BENCHMARKS.md#0-one-command-proof-of-value-5-flagship-cuda-repos" in readme
    assert "id: crossfire-audit" in readme
    assert "Wave64%20Audited-Crossfire" in readme


def test_benchmarks_and_release_notes_link_pypi_and_flagship_repos() -> None:
    bench = (REPO_ROOT / "benchmarks/BENCHMARKS.md").read_text(encoding="utf-8")
    assert "## 0. One-Command Proof of Value (5 Flagship CUDA Repos)" in bench
    for repo_name in (
        "vllm-project/vllm",
        "ggml-org/llama.cpp",
        "facebookresearch/faiss",
        "NVIDIA/cutlass",
        "Dao-AILab/flash-attention",
    ):
        assert repo_name in bench

    release = (REPO_ROOT / "docs/RELEASE_v1.0.0.md").read_text(encoding="utf-8")
    assert "https://pypi.org/project/crossfire-rocm/" in release
    assert "pip install crossfire-rocm" in release
