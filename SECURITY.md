# Security Policy

## Reporting a Vulnerability

Please **do not** report security vulnerabilities through public GitHub issues, pull requests, or discussions.

If you discover a security issue in Crossfire, please report it privately using **GitHub Security Advisories**:

1. Navigate to the repository's **Security** tab on GitHub.
2. Select **Report a vulnerability** (`Advisories -> New draft security advisory`).
3. Include a clear description of the issue, reproduction steps, affected files or endpoints, and potential impact.

You can expect an initial acknowledgment within 72 hours and coordinated disclosure once a fix is verified.

## Security Model & Sandboxed GPU Compilation Boundaries

Crossfire compiles and executes untrusted translated CUDA/HIP source code on AMD GPUs. Its execution architecture enforces the following boundaries:

- **Isolated Compilation & Execution (`SandboxClient`)**:
  - **Docker Sandbox Mode**: Compilation (`hipcc`) and execution run inside a dedicated container (`crossfire-sandbox`) with constrained memory (`sandbox_memory_gb`) and execution timeouts (`sandbox_timeout`).
  - **Direct Container Mode**: Intended only when the API server itself runs inside an isolated ROCm container; direct `hipcc` execution writes sources to UUID-prefixed temporary files under `/tmp` and cleans up binaries after execution.
- **Filename & Path Sanitization**:
  - Input filenames are strictly validated against `^[A-Za-z0-9_.-]+$` and checked against path traversal sequences (`..`, `/`, `\`) before constructing file paths or invoking subprocesses.
  - Subprocesses are invoked via argument arrays (`create_subprocess_exec` / `subprocess.run`) rather than unvalidated user shell strings.
- **Repository Cloning Limits**:
  - Multi-file repository ingestion validates GitHub URLs (`owner/repo`), performs shallow clones (`--depth 1`) into isolated temporary directories, skips hidden/build directories, and enforces per-file size limits (100 KB).
- **API Access & Abuse Controls**:
  - Optional HTTP Basic Auth (`DEMO_BASIC_AUTH_USER` / `DEMO_BASIC_AUTH_PASS`) using constant-time credential comparison (`secrets.compare_digest`).
  - Per-IP token-bucket rate limiting (`RateLimitMiddleware`) to protect GPU compilation and LLM inference endpoints from abuse.
  - Strict CORS origin allowlists (`CORS_ORIGINS`) and secrets loaded solely via environment variables / `.env` (never committed).
