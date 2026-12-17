# Contributing to Crossfire

Thank you for your interest in contributing to Crossfire!

## Development Setup

Crossfire requires Python 3.11+. You do **not** need an AMD GPU or an LLM API key to run the Wave64 static auditor, CLI, or full unit test suite.

```bash
git clone https://github.com/VampFay/crossfire-cuda-to-rocm.git
cd crossfire-cuda-to-rocm
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Running Lint & Tests

```bash
# Lint the entire repository
ruff check .

# Run the backend test suite in stub mode (zero GPU / API keys needed)
PYTHONPATH=backend FIREWORKS_API_KEY=test ALLOW_STUB_FALLBACK=true ALLOW_STUB_SANDBOX=true pytest backend/tests/ -v

# Try the zero-GPU Wave64 static auditor CLI
crossfire audit samples/cuda/ --format terminal
```

## Contribution Guidelines

1. **Branch from `main`** with a descriptive branch name (`feat/...`, `fix/...`, `docs/...`).
2. **Keep changes scoped**: add unit tests for every bug fix, new audit rule, or provider integration.
3. **Zero stub-pass tests**: tests must assert deterministic, specific outcomes (never `assert status in (DONE, FAILED)`).
4. **Preserve security boundaries**: never relax filename validation, ephemeral container flags (`--network=none`, `--read-only`, `--cap-drop=ALL`), or path traversal checks without explicit review.
5. **Run `ruff check .` and `pytest backend/tests/ -v`** before opening a pull request.
