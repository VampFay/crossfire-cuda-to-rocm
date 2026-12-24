# Editor Diagnostics, JSON Schema Export, and PR Comments

Crossfire's deterministic Wave64 & ROCm auditor runs with zero GPU required, making it easy to wire directly into VS Code, Neovim, CI pipelines, and pull request reviews.

## 1. VS Code Problems Panel Integration

Copy `docs/templates/vscode-tasks.json` into your repository's `.vscode/tasks.json`:

```bash
mkdir -p .vscode
cp docs/templates/vscode-tasks.json .vscode/tasks.json
```

Then press `Cmd+Shift+P` / `Ctrl+Shift+P` → **Tasks: Run Test Task** (or **Tasks: Run Task** → **Crossfire: Audit Current CUDA File** / **Crossfire: Audit Workspace**).

Every finding appears directly in VS Code's **Problems** panel with clickable file/line/column navigation, severity badges (`ERROR` / `WARNING` / `INFO`), and rule codes (e.g. `CF-W64-001`).

The bundled `problemMatcher` parses Crossfire's default compiler-style diagnostic lines:

```text
samples/cuda/06_custom_reduce.cu:8:1: ERROR [CF-W64-001] Hardcoded warp size macro set to 32. (CDNA Wave64)
```

## 2. Piping `--format json` into Other Editors & Tools

For structured consumers (Neovim quickfix, Emacs Flymake, custom IDE plugins, or shell pipelines), run `crossfire audit --format json`:

```bash
# Quickfix / grep-friendly format via jq
crossfire audit src/ --format json --fail-on none \
  | jq -r '.findings[] | "\(.file):\(.line):\(.column): [\(.severity | ascii_upcase)] [\(.rule_id)] \(.message)"'
```

In **Neovim**, load findings directly into the quickfix list:

```vim
:cexpr system('crossfire audit . --format json --fail-on none | jq -r ".findings[] | \"\(.file):\(.line):\(.column): \(.severity): [\(.rule_id)] \(.message)\""')
:copen
```

## 3. JSON Schema Export (`crossfire schema`)

IDE plugins, linters, and CI validators can export Draft 2020-12 JSON Schemas for Crossfire's public models directly from the CLI:

```bash
# Export all public schemas (audit-finding, audit-report, migration-plan, translation-result)
crossfire schema --output crossfire-schemas.json

# Export a single model schema to stdout
crossfire schema audit-report
crossfire schema audit-finding
crossfire schema migration-plan
crossfire schema translation-result
```

Or programmatically in Python (with full PEP 561 type hints):

```python
from crossfire.schemas import AuditReportSchema, MigrationPlan, export_json_schema

schema = export_json_schema("audit-report")
```

## 4. GitHub Action PR Summary Comments

To post (and automatically update) a compact Wave64 findings summary table on pull requests alongside inline annotations and SARIF uploads, set `comment-pr: true` and grant `pull-requests: write`:

```yaml
permissions:
  contents: read
  pull-requests: write

jobs:
  wave64-audit:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
        with:
          fetch-depth: 0

      - uses: VampFay/crossfire-cuda-to-rocm/.github/actions/audit@main
        with:
          fail-on: error
          comment-pr: "true"
```
