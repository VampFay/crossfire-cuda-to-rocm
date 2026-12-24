"""Verify requirements.txt stays in sync with pyproject.toml and Dockerfile comments match FROM tags."""

from __future__ import annotations

import re
import sys
import tomllib
from pathlib import Path

_REQ_NAME_RE = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)")
_FROM_PYTORCH_RE = re.compile(r"^FROM\s+\S*pytorch_(\d+\.\d+)", re.IGNORECASE | re.MULTILINE)
_COMMENT_PYTORCH_RE = re.compile(r"^#\s*.*PyTorch\s+(\d+\.\d+)", re.IGNORECASE | re.MULTILINE)


def _normalize_dep(spec: str) -> tuple[str, str]:
    cleaned = spec.split("#", 1)[0].strip()
    match = _REQ_NAME_RE.match(cleaned)
    if not match:
        return "", cleaned
    name = re.sub(r"[-_.]+", "-", match.group(1)).lower()
    return name, cleaned


def check_repo_sync(repo_root: Path) -> list[str]:
    """Return a list of drift errors across pyproject.toml, requirements.txt, and Dockerfile."""
    errors: list[str] = []

    pyproject_path = repo_root / "pyproject.toml"
    requirements_path = repo_root / "requirements.txt"
    dockerfile_path = repo_root / "Dockerfile"

    data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    core_deps = data.get("project", {}).get("dependencies", [])

    req_map: dict[str, str] = {}
    for line in requirements_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith(("#", "-")):
            continue
        name, full = _normalize_dep(stripped)
        if name:
            req_map[name] = full

    for dep in core_deps:
        name, full = _normalize_dep(dep)
        if not name:
            continue
        if name not in req_map:
            errors.append(
                f"Dependency '{full}' in pyproject.toml is missing from requirements.txt."
            )

    if dockerfile_path.is_file():
        df_text = dockerfile_path.read_text(encoding="utf-8")
        from_match = _FROM_PYTORCH_RE.search(df_text)
        comment_match = _COMMENT_PYTORCH_RE.search(df_text)
        if from_match and comment_match and from_match.group(1) != comment_match.group(1):
            errors.append(
                f"Dockerfile comment mentions PyTorch {comment_match.group(1)} "
                f"but FROM image uses pytorch_{from_match.group(1)}."
            )

    return errors


def main() -> int:
    repo_root = Path(__file__).resolve().parents[1]
    errors = check_repo_sync(repo_root)
    if errors:
        for err in errors:
            sys.stderr.write(f"ERROR: {err}\n")
        return 1
    print("OK: requirements.txt and Dockerfile are in sync with pyproject.toml.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
