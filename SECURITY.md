# Security Policy

## Reporting a Vulnerability

Please **do not** report security vulnerabilities through public GitHub issues, pull requests, or discussions.

If you discover a security issue in Crossfire, please report it privately using **GitHub Security Advisories**:

1. Navigate to the repository's **Security** tab on GitHub.
2. Select **Report a vulnerability** (`Advisories -> New draft security advisory`).
3. Include a clear description of the issue, reproduction steps, affected files or endpoints, and potential impact.

You can expect an initial acknowledgment within 72 hours and coordinated disclosure once a fix is verified.

## Security Model & Implemented Controls

Crossfire compiles and executes untrusted translated CUDA/HIP source code. Every control documented below corresponds directly to the implementation in this repository:

- **Ephemeral Container Sandbox (`src/crossfire/sandbox/compiler.py`, `Dockerfile`, `docker-compose.yml`)**:
  - **Ephemeral `docker run --rm` Execution**: `SandboxClient.compile()` and `SandboxClient.run()` launch isolated single-job containers with `--network=none`, `--read-only`, `--cap-drop=ALL`, `--security-opt=no-new-privileges:true`, `--pids-limit=64`, `--memory={SANDBOX_MEMORY_GB}g`, `--user 65534:65534`, and `--tmpfs /tmp:rw,noexec,nosuid,nodev,size=512m`. Only the job's temporary directory (`crossfire_job_*`, optionally aligned via `SANDBOX_HOST_WORKDIR` for Docker-out-of-Docker) and validated read-only `-I` header directories are bind-mounted—never `/app/.env` or the host filesystem.
  - **`include_dirs` Path Validation**: `SandboxClient._validate_include_dirs()` verifies that every `include_dir` resolves strictly to an existing directory inside `sandbox_workdir` or explicit `allowed_include_roots` passed by the caller—rejecting arbitrary host paths (such as `/etc`), sibling temp directories, and symlink escapes with `ValueError`.
  - **Docker Compose Hardening**: The `crossfire` container image installs `crossfire-rocm[server]` and runs as non-root `USER crossfire` (`10001:10001`). In `docker-compose.yml`, the API binds to loopback (`127.0.0.1:8000:8000`), `vllm` and `chromadb` (`0.5.23`) are internal-only (`expose`, no host ports), `api` and `worker` intentionally do **not** mount `/var/run/docker.sock` (live GPU sandbox isolation requires running on a dedicated ROCm host or via the local CLI), and the `sandbox` service drops all capabilities (`cap_drop: [ALL]`), enforces `read_only: true`, `pids_limit: 64`, hard memory `limits`, and attaches only to an internal Docker network (`sandbox-net`, `internal: true`).
  - **Kernel & GPU Driver Threat-Model Note**: Container namespaces and capability drops restrict filesystem/network access inside the container, **but Docker containers still share the Linux host kernel and `/dev/kfd` + `/dev/dri` GPU driver stack**. Treat untrusted kernel compilation/execution as requiring dedicated single-tenant GPU hosts or stronger VM/hypervisor isolation for adversarial multi-tenant workloads.
  - **Direct Execution Gate**: `compile_direct()` and `run_direct()` are disabled by default and strictly require `ALLOW_UNSAFE_LOCAL_EXEC=true`.
  - **Process-Group Timeout Termination**: Async subprocesses (`compiler.py`, `gpu_metrics.py`, `hipify_adapter.py`, `profiler.py`, `repo_cloner.py`) are spawned with `start_new_session=True` and terminated with `os.killpg(proc.pid, signal.SIGKILL)` on timeout, with temporary files/directories cleaned up in `finally` blocks.
- **Filename, Path & Subprocess Sanitization**:
  - Input filenames are validated against `^[A-Za-z0-9_.-]+$` and checked against `..`, `/`, and `\` in `TranslateRequest`, `SandboxClient._sanitize_filename()`, and `/api/stream/translate`.
  - Subprocesses use explicit argument arrays (`create_subprocess_exec` / `subprocess.run`) with no `bash -c` or user-controlled shell interpolation.
- **Repository Cloning Limits (`src/crossfire/utils/repo_cloner.py`, `src/crossfire/routers/translate.py`)**:
  - GitHub `owner` and `repo` segments are validated against `^[A-Za-z0-9_.-]+$` (rejecting `.` and `..`).
  - `git clone` runs shallowly (`--depth 1`, `--filter=blob:limit=100k`) with `-c core.symlinks=false --` into an isolated `crossfire_repo_*` temporary directory, enforces `MAX_CLONED_DIR_BYTES = 50 MiB` immediately after clone (cleaning up on breach), and deletes temporary directories in `try/finally` by `/api/translate-repo`.
  - `find_cuda_files()` and `fetch_repo_contents()` reject `..` or absolute paths in `file_pattern`, skip symlinks (`is_symlink()`), verify `resolved.is_relative_to(repo_root)`, skip hidden/build directories, and enforce caps of `100 KB` per file, `MAX_REPO_FILES = 200`, and `MAX_TOTAL_SOURCE_BYTES = 10 MiB`.
- **Numerical Diff Integrity (`src/crossfire/sandbox/compiler.py`)**:
  - `SandboxClient.diff()` rejects `bool`, `NaN`, `Inf`, and `-Inf` values as immediate mismatches and treats empty baselines or zero numeric comparisons as failures.
- **API, WebSocket & UI Controls (`src/crossfire/middleware/`, `main.py`, `ws/handler.py`, `ui/index.html`)**:
  - **Middleware Ordering (Starlette LIFO)**: `RateLimitMiddleware` runs outside `BasicAuthMiddleware`, while `RequestSizeLimitMiddleware` (1 MiB body limit) runs inside `BasicAuthMiddleware`.
  - **Authentication (Fail-Closed Default)**: HTTP Basic Auth (`DEMO_BASIC_AUTH_USER` / `DEMO_BASIC_AUTH_PASS`) fails closed (`RuntimeError` on middleware init, HTTP 401 / WS 1008 in verification) if only one credential env var is set, and fails closed when neither credential is set unless `ALLOW_UNAUTHENTICATED_API=true` is explicitly configured. Validations use `secrets.compare_digest`, strict base64 decoding (`validate=True`), and strip CR/LF/control characters before logging usernames on HTTP routes (except `/health`) and `/ws/jobs/{job_id}` WebSocket handshakes.
  - **Rate Limiting**: `RateLimitMiddleware` ignores `X-Forwarded-For` unless `TRUST_PROXY_HEADERS=true` and bounds bucket memory with an `OrderedDict` (max 10,000 entries + TTL pruning).
  - **Error Handling & XSS**: Unhandled HTTP 500 responses return generic error JSON without internal exception strings or types, and the Web UI escapes untrusted strings or assigns them via `textContent` / `createTextNode`.
