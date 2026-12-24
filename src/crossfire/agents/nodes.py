"""
LangGraph node implementations.

Each node is an async function that takes AgentState and returns a partial
state update. The graph in graph.py wires these together.


  - stub_mode propagated from model client to state
  - GPU attestation captured at compile time (not just runtime metrics)
  - Baseline I/O moved to asyncio.to_thread (no event-loop blocking)
  - debug_node broadcasts the correct (next) iteration number
  - Per-iteration strategy tracked (mechanical vs. agent_repaired vs. llm_only)
"""
import asyncio
import hashlib
import re
import time
from pathlib import Path
from typing import Any

from langchain_core.runnables import RunnableConfig
from loguru import logger

from crossfire.agents.routing import ModelRouter
from crossfire.agents.state import AgentState
from crossfire.analyzers.cuda_analyzer import CudaAnalyzer
from crossfire.config import settings
from crossfire.rag.retriever import get_rag_retriever
from crossfire.sandbox.compiler import SandboxClient
from crossfire.schemas import (
    CompilerDiagnostic,
    JobBudget,
    MigrationStrategy,
    ModelChoice,
)
from crossfire.ws.handler import broadcast

_DIAGNOSTIC_WITH_COL_RE = re.compile(
    r"^(?P<file>[^:\n]+):(?P<line>\d+):(?P<column>\d+):\s*"
    r"(?P<severity>fatal error|error|warning|note):\s*(?P<message>.+)$"
)
_DIAGNOSTIC_NO_COL_RE = re.compile(
    r"^(?P<file>[^:\n]+):(?P<line>\d+):\s*"
    r"(?P<severity>fatal error|error|warning|note):\s*(?P<message>.+)$"
)
_STATIC_AUDIT_HEADER = "## Static Portability Audit Findings (Must Fix for CDNA)"


def _build_static_audit_guidance(
    source_code: str,
    filename: str,
    max_findings: int = 15,
) -> str:
    """Run the Wave64/CDNA static auditor in-process and format LLM guidance."""
    try:
        from crossfire.analyzers.wave64_auditor import audit_source

        findings = audit_source(source_code, filename=filename, target="cdna")
        if not findings:
            return ""
        lines = [
            f"- [{f.rule_id}] line {f.line}: {f.message} -> {f.suggestion}"
            for f in findings[:max_findings]
        ]
        if len(findings) > max_findings:
            lines.append(f"- ... and {len(findings) - max_findings} more findings")
        return f"{_STATIC_AUDIT_HEADER}\n" + "\n".join(lines)
    except Exception as exc:  # noqa: BLE001
        logger.debug(f"Static audit guidance skipped for {filename}: {exc}")
        return ""


def _enforce_budget(
    action: str,
    state: AgentState,
    config: RunnableConfig | None = None,
) -> None:
    """Enforce JobBudget before executing a graph node."""
    configurable = (config or {}).get("configurable") or {}
    budget: JobBudget | None = configurable.get("budget")
    if budget is None:
        budget = JobBudget(max_attempts=state.get("max_iterations", settings.agent_max_iterations))

    start_time = configurable.get("start_time")
    wall_time_seconds = (
        max(0.0, time.monotonic() - start_time)
        if start_time is not None
        else (state.get("total_latency_ms", 0) / 1000.0)
    )
    runtime_usage = configurable.get("runtime_usage") or {}
    iteration = state.get("iteration", 0)

    if action in ("translate", "debug"):
        attempts = iteration
    elif action == "analyze":
        attempts = 0
    else:
        attempts = max(0, iteration - 1)

    model_calls = runtime_usage.get("model_calls", 0) if action == "translate" else 0

    budget.assert_available(
        action,
        {
            "attempts": attempts,
            "model_calls": model_calls,
            "tokens": state.get("total_tokens", 0),
            "cost_usd": state.get("total_cost_usd", 0.0),
            "wall_time_seconds": wall_time_seconds,
        },
    )


def _record_progress(config: RunnableConfig | None, updates: dict[str, Any]) -> None:
    """Mirror incremental state updates so partial progress survives BudgetExceeded."""
    configurable = (config or {}).get("configurable") or {}
    latest = configurable.get("latest_state")
    if isinstance(latest, dict):
        latest.update(updates)


def _extract_code_snippet(
    source_code: str | None,
    line: int | None,
    context_lines: int = 5,
) -> str | None:
    """Extract +/- context_lines around a 1-indexed line number from source_code."""
    if not source_code or not line or line < 1:
        return None
    lines = source_code.splitlines()
    if line > len(lines):
        return None
    start = max(1, line - context_lines)
    end = min(len(lines), line + context_lines)
    snippet_lines = []
    for lineno in range(start, end + 1):
        marker = ">>>" if lineno == line else "   "
        snippet_lines.append(f"{marker} {lineno:4d} | {lines[lineno - 1]}")
    return "\n".join(snippet_lines)


def parse_compiler_diagnostics(
    errors_text: str | None,
    source_code: str | None = None,
    existing_diagnostics: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Parse hipcc stderr or enrich existing diagnostics with +/-5 line snippets."""
    parsed: list[dict[str, Any]] = []

    if existing_diagnostics:
        for raw in existing_diagnostics:
            line = raw.get("line")
            snippet = raw.get("code_snippet") or _extract_code_snippet(source_code, line)
            severity = raw.get("severity", "error")
            if severity not in ("error", "warning", "note"):
                severity = "error"
            diag = CompilerDiagnostic(
                file=raw.get("file"),
                line=line,
                column=raw.get("column"),
                severity=severity,
                message=raw.get("message", ""),
                code_snippet=snippet,
            )
            parsed.append(diag.model_dump())
        return parsed

    if not errors_text:
        return []

    for raw_line in errors_text.splitlines():
        stripped = raw_line.strip()
        match = _DIAGNOSTIC_WITH_COL_RE.match(stripped) or _DIAGNOSTIC_NO_COL_RE.match(stripped)
        if not match:
            continue
        groups = match.groupdict()
        severity_raw = groups["severity"]
        severity = "error" if severity_raw == "fatal error" else severity_raw
        line_num = int(groups["line"])
        col_num = int(groups["column"]) if groups.get("column") else None
        diag = CompilerDiagnostic(
            file=groups["file"],
            line=line_num,
            column=col_num,
            severity=severity,  # type: ignore[arg-type]
            message=groups["message"].strip(),
            code_snippet=_extract_code_snippet(source_code, line_num),
        )
        parsed.append(diag.model_dump())

    return parsed


def _format_diagnostics_for_prompt(
    diagnostics: list[dict[str, Any]],
    max_items: int = 10,
) -> str:
    """Format structured diagnostics with code snippets for LLM repair prompts."""
    formatted: list[str] = []
    for diag in diagnostics[:max_items]:
        loc_parts = [diag.get("file") or "<source>"]
        if diag.get("line") is not None:
            loc_parts.append(str(diag["line"]))
        if diag.get("column") is not None:
            loc_parts.append(str(diag["column"]))
        loc = ":".join(loc_parts)
        header = f"{loc} [{diag.get('severity', 'error')}] {diag.get('message', '')}"
        snippet = diag.get("code_snippet")
        if snippet:
            formatted.append(f"{header}\n{snippet}")
        else:
            formatted.append(header)
    return "\n\n".join(formatted)


def _normalize_error(error_text: str) -> str:
    """Normalize transient paths and whitespace for oscillation hashing."""
    normalized = re.sub(r"/(?:tmp|work)/[A-Za-z0-9_.-]+", "/work/src", error_text)
    normalized = re.sub(r"\s+", " ", normalized).strip()
    return normalized


def is_sandbox_unavailable_error(errors: str | None) -> bool:
    """Return True when compile failed solely because the ROCm sandbox is unavailable."""
    if not errors:
        return False
    lowered = errors.lower()
    if "[stub mode]" in lowered:
        return True
    if "sandbox container" in lowered and (
        "not running" in lowered or "not available" in lowered or "unavailable" in lowered
    ):
        return True
    return ("sandbox" in lowered or "hipcc" in lowered) and (
        "not available" in lowered or "unavailable" in lowered
    )


def _compute_attempt_hash(translated_code: str, error_text: str) -> str:
    """Compute a stable SHA-256 hash of (normalized_code, normalized_error)."""
    from crossfire.memory.store import _normalize_source

    normalized_code = "\n".join(
        line for line in _normalize_source(translated_code or "").splitlines() if line.strip()
    )
    payload = f"{normalized_code}\n---\n{_normalize_error(error_text)}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _detect_oscillation(
    state: AgentState,
    translated_code: str,
    error_text: str,
) -> dict[str, Any]:
    """Detect repeated (translated_code, error) pairs and escalate once or terminate."""
    attempt_hash = _compute_attempt_hash(translated_code, error_text)
    prev_hashes = state.get("attempt_hashes") or []
    new_hashes = [*prev_hashes, attempt_hash]

    if attempt_hash not in prev_hashes:
        return {"attempt_hashes": new_hashes}

    current_model = state.get("model_used", ModelChoice.LOCAL)
    already_escalated = bool(state.get("escalated", False))
    remote_available = ModelRouter()._has_remote_provider()

    if current_model == ModelChoice.LOCAL and not already_escalated and remote_available:
        logger.warning(
            f"[{state['job_id']}] Oscillation detected (hash={attempt_hash[:12]}): "
            "escalating from LOCAL to REMOTE"
        )
        return {"attempt_hashes": new_hashes, "escalated": True}

    logger.warning(
        f"[{state['job_id']}] Oscillation detected (hash={attempt_hash[:12]}): "
        "terminating repair loop early"
    )
    return {
        "attempt_hashes": new_hashes,
        "status": "failed",
        "error": (
            "Oscillation detected: identical failing translation and error repeated; "
            "terminating early."
        ),
    }


def _build_iteration_record(
    state: AgentState,
    *,
    compile_success: bool,
    run_success: bool,
    diff_success: bool,
    error_feedback: str | None = None,
) -> dict[str, Any]:
    """Build an immutable iteration history record from the current state."""
    model_used_raw = state.get("model_used", ModelChoice.LOCAL)
    model_used_val = (
        model_used_raw.value
        if hasattr(model_used_raw, "value")
        else str(model_used_raw)
    )
    strategy_raw = state.get("migration_strategy", MigrationStrategy.LLM_ONLY)
    strategy_val = (
        strategy_raw.value
        if hasattr(strategy_raw, "value")
        else str(strategy_raw)
    )
    return {
        "iteration": state.get("iteration", 1),
        "model_used": model_used_val,
        "compile_success": compile_success,
        "run_success": run_success,
        "diff_success": diff_success,
        "tokens_used": state.get("last_iter_tokens", 0),
        "cost_usd": state.get("last_iter_cost", 0.0),
        "latency_ms": state.get("last_iter_latency", 0),
        "error_feedback": error_feedback if error_feedback is not None else state.get("error_feedback"),
        "strategy": strategy_val,
    }


async def _collect_attestation(sandbox: SandboxClient) -> dict[str, Any] | None:
    """Collect GPU attestation using async method when available, else off-thread."""
    collect_async = getattr(sandbox, "collect_attestation_async", None)
    if callable(collect_async):
        return await collect_async()
    return await asyncio.to_thread(sandbox.collect_attestation)

# ============================================================
# Node 1: ANALYZE
# ============================================================

async def analyze_node(
    state: AgentState,
    config: RunnableConfig | None = None,
) -> dict[str, Any]:
    """Analyze the CUDA source code statically."""
    _enforce_budget("analyze", state, config)
    job_id = state["job_id"]
    logger.info(f"[{job_id}] ANALYZE: {state['filename']}")

    await broadcast(job_id, "status", {"state": "analyzing", "iteration": 0})

    analyzer = CudaAnalyzer()
    analysis = analyzer.analyze(state["cuda_source"], state["filename"])

    logger.info(
        f"[{job_id}] Analysis: difficulty={analysis.difficulty_score:.2f}, "
        f"patterns={[p.value for p in analysis.patterns]}, "
        f"kernels={analysis.kernel_count}"
    )

    update = {"analysis": analysis}
    _record_progress(config, update)
    return update


# ============================================================
# Node 2: TRANSLATE
# ============================================================

async def translate_node(
    state: AgentState,
    config: RunnableConfig | None = None,
) -> dict[str, Any]:
    """Translate CUDA to ROCm using hybrid routing.

    Iteration 0 attempts deterministic HIPIFY first and persists `hipified_code`.
    Iteration >= 1 passes the previous failing `translated_code`, structured
    `compiler_diagnostics` (+/-5 line snippets), and original `cuda_source`
    into the repair prompt with `MigrationStrategy.AGENT_REPAIRED`.
    """
    _enforce_budget("translate", state, config)
    job_id = state["job_id"]
    iteration = state.get("iteration", 0)
    logger.info(f"[{job_id}] TRANSLATE: iteration={iteration + 1}")

    await broadcast(job_id, "status", {
        "state": "translating",
        "iteration": iteration + 1,
    })

    # ---- Try HIPIFY first on iteration 0 (deterministic mechanical pass) ----
    hipified_code = state.get("hipified_code")
    strategy = MigrationStrategy.LLM_ONLY
    if iteration == 0:
        try:
            from crossfire.migration.hipify_adapter import hipify_file
            hipified_code = await hipify_file(state["cuda_source"], state["filename"])
            if hipified_code is not None:
                strategy = MigrationStrategy.MECHANICAL
                logger.info(f"[{job_id}] HIPIFY succeeded — using mechanical translation")
            else:
                logger.info(f"[{job_id}] HIPIFY returned None — using LLM")
        except ImportError:
            logger.debug(f"[{job_id}] HIPIFY adapter not available — using LLM only")
        except (OSError, RuntimeError, ValueError) as e:
            logger.warning(f"[{job_id}] HIPIFY failed: {e} — falling back to LLM")

    # If hipify succeeded on iteration 0 and we have no prior error feedback, skip the LLM
    if iteration == 0 and hipified_code is not None and not state.get("error_feedback"):
        update = {
            "hipified_code": hipified_code,
            "translated_code": hipified_code,
            "model_used": ModelChoice.LOCAL,
            "iteration": iteration + 1,
            "total_tokens": state["total_tokens"],
            "total_cost_usd": state["total_cost_usd"],
            "total_latency_ms": state["total_latency_ms"],
            "last_iter_tokens": 0,
            "last_iter_cost": 0.0,
            "last_iter_latency": 0,
            "migration_strategy": strategy,
            "stub_mode": False,
            "compile_result": None,
            "run_result": None,
            "diff_result": None,
            "static_advisories": [],
        }
        _record_progress(config, update)
        return update

    # ---- LLM translation (first pass fallback or iteration >= 1 repair) ----
    rag_context = state.get("rag_context", "")
    if not rag_context:
        retriever = get_rag_retriever()
        try:
            chunks = await asyncio.to_thread(retriever.retrieve, state["cuda_source"], top_k=settings.rag_top_k)
            rag_context = "\n\n---\n\n".join(chunks)
        except Exception as e:  # noqa: BLE001
            logger.warning(f"[{job_id}] RAG retrieval failed: {e}")
            rag_context = ""

    cuda_source_for_llm = state["cuda_source"]
    if _STATIC_AUDIT_HEADER not in rag_context:
        audit_section = _build_static_audit_guidance(
            cuda_source_for_llm,
            state["filename"],
        )
        if audit_section:
            rag_context = f"{rag_context}\n\n{audit_section}" if rag_context else audit_section

    repair_feedback = state.get("error_feedback") or ""
    compile_errors = (state.get("compile_result") or {}).get("errors")
    sandbox_unavailable = is_sandbox_unavailable_error(compile_errors)

    if iteration >= 1 and sandbox_unavailable:
        # Upgrade mechanical HIPIFY output with a single Wave64-aware LLM pass
        # without injecting missing-sandbox noise as a compile error.
        strategy = MigrationStrategy.AGENT_REPAIRED
        repair_feedback = ""
    elif iteration >= 1:
        strategy = MigrationStrategy.AGENT_REPAIRED
        prev_code = state.get("translated_code") or hipified_code or ""
        diagnostics = state.get("compiler_diagnostics") or []
        feedback_sections: list[str] = []

        if diagnostics:
            feedback_sections.append(
                "STRUCTURED COMPILER DIAGNOSTICS:\n"
                + _format_diagnostics_for_prompt(diagnostics)
            )
        if repair_feedback and (not diagnostics or "RUNTIME ERRORS:" in repair_feedback or "OUTPUT MISMATCH:" in repair_feedback):
            feedback_sections.append(repair_feedback)
        elif not diagnostics and not repair_feedback:
            feedback_sections.append("Previous translation attempt failed verification.")

        static_advisories = state.get("static_advisories") or []
        if static_advisories and not any("ADVISORY STATIC" in sec for sec in feedback_sections):
            advisory_lines = [
                f"- {d.get('file', 'translated.hip')}:{d.get('line', 0)}: {d.get('message', '')}"
                for d in static_advisories[:8]
            ]
            feedback_sections.append(
                "ADVISORY STATIC WAVE64/CDNA HINTS (heuristic, non-blocking — verify before applying):\n"
                + "\n".join(advisory_lines)
            )
        if prev_code:
            feedback_sections.append(
                f"PREVIOUS FAILING HIP TRANSLATION:\n```cpp\n{prev_code}\n```"
            )
        if state.get("escalated"):
            feedback_sections.append(
                "ESCALATION NOTE: Local model repeated the previous failure. "
                "Fix the root cause cleanly."
            )
        repair_feedback = "\n\n".join(feedback_sections)
    elif hipified_code is not None and repair_feedback:
        cuda_source_for_llm = state["cuda_source"]
        repair_feedback = (
            f"{repair_feedback}\n\n"
            f"MECHANICALLY HIPIFIED CODE TO REPAIR:\n```cpp\n{hipified_code}\n```"
        )
        strategy = MigrationStrategy.AGENT_REPAIRED

    router = ModelRouter()
    analysis = state["analysis"]
    force_remote = state.get("force_remote", False)
    configurable = (config or {}).get("configurable") or {}
    explicit_provider = configurable.get("provider")
    if state.get("escalated") and router._has_remote_provider():
        model_choice = ModelChoice.REMOTE
    else:
        model_choice = router.route(analysis, force_remote=force_remote)

    logger.info(f"[{job_id}] Routing to: {model_choice.value}")

    runtime_usage = configurable.get("runtime_usage")
    if isinstance(runtime_usage, dict):
        runtime_usage["model_calls"] = runtime_usage.get("model_calls", 0) + 1

    start = time.time()
    import inspect

    if (
        explicit_provider
        and explicit_provider != "auto"
        and "provider" in inspect.signature(router.get_model).parameters
    ):
        model = router.get_model(model_choice, provider=explicit_provider)
    else:
        model = router.get_model(model_choice)
    response = await model.translate(
        cuda_source=cuda_source_for_llm,
        rag_context=rag_context,
        error_feedback=repair_feedback or None,
    )
    latency_ms = int((time.time() - start) * 1000)

    translated = response.code
    new_tokens = state["total_tokens"] + response.tokens_used
    new_cost = state["total_cost_usd"] + response.cost_usd
    new_latency = state["total_latency_ms"] + latency_ms
    stub_mode = response.used_stub

    logger.info(
        f"[{job_id}] Translation done: {len(translated)} chars, "
        f"{response.tokens_used} tokens, ${response.cost_usd:.4f}, {latency_ms}ms, "
        f"stub={stub_mode}, strategy={strategy.value}"
    )

    update = {
        "hipified_code": hipified_code,
        "translated_code": translated,
        "rag_context": rag_context,
        "model_used": model_choice,
        "iteration": iteration + 1,
        "total_tokens": new_tokens,
        "total_cost_usd": new_cost,
        "total_latency_ms": new_latency,
        "last_iter_tokens": response.tokens_used,
        "last_iter_cost": response.cost_usd,
        "last_iter_latency": latency_ms,
        "migration_strategy": strategy,
        "stub_mode": stub_mode,
        "compile_result": None,
        "run_result": None,
        "diff_result": None,
        "static_advisories": [],
    }
    _record_progress(config, update)
    return update


def _run_post_translate_static_check(
    translated_code: str,
    filename: str = "translated.hip",
) -> tuple[str, list[dict[str, Any]]]:
    """Run fast in-memory Wave64/CDNA static audit as non-blocking advisory context.

    Never blocks `hipcc` compilation. Returns `(formatted_advisory_text, advisories_list)`
    for high-signal (`error`-level) static findings to pass as optional hints to
    `debug_node` only if compilation or verification fails.
    """
    if not translated_code or not translated_code.strip():
        return "", []
    try:
        from crossfire.analyzers.wave64_auditor import audit_source

        findings = audit_source(translated_code, filename=filename, target="cdna")
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        logger.debug(f"Pre-compile advisory static check skipped due to error: {exc}")
        return "", []

    high_signal = [f for f in findings if f.severity == "error"]
    if not high_signal:
        return "", []

    lines: list[str] = []
    advisories: list[dict[str, Any]] = []
    for finding in high_signal[:8]:
        msg = f"[{finding.rule_id}] {finding.message} -> {finding.suggestion}"
        lines.append(f"{filename}:{finding.line}:1: warning: {msg}")
        advisories.append(
            {
                "file": filename,
                "line": finding.line,
                "column": 1,
                "rule_id": finding.rule_id,
                "severity": "warning",
                "unverified": True,
                "message": msg,
                "code_snippet": _extract_code_snippet(translated_code, finding.line),
            }
        )
    return "\n".join(lines), advisories


# ============================================================
# Node 3: COMPILE
# ============================================================

async def compile_node(
    state: AgentState,
    config: RunnableConfig | None = None,
) -> dict[str, Any]:
    """Compile the translated code with hipcc."""
    _enforce_budget("compile", state, config)
    job_id = state["job_id"]
    logger.info(f"[{job_id}] COMPILE")

    await broadcast(job_id, "status", {
        "state": "compiling",
        "iteration": state["iteration"],
    })

    translated_code = state.get("translated_code") or ""
    hip_filename = Path(state["filename"]).with_suffix(".hip").name

    # Non-blocking pre-compile static audit: collect heuristic Wave64/CDNA hints
    # without ever blocking hipcc (passed to debug_node only if compile/verify fails).
    _static_advisory_text, static_advisories = _run_post_translate_static_check(
        translated_code, filename=hip_filename
    )
    if static_advisories:
        logger.info(
            f"[{job_id}] Pre-compile static audit noted {len(static_advisories)} "
            "advisory Wave64/CDNA hint(s) — proceeding to hipcc"
        )

    sandbox = SandboxClient()
    configurable = (config or {}).get("configurable") or {}
    include_dirs = configurable.get("include_dirs") or []
    allowed_include_roots = configurable.get("allowed_include_roots") or []
    if include_dirs:
        result = await sandbox.compile(
            translated_code,
            filename=hip_filename,
            include_dirs=include_dirs,
            allowed_include_roots=allowed_include_roots,
        )
    else:
        result = await sandbox.compile(
            translated_code,
            filename=hip_filename,
        )

    logger.info(f"[{job_id}] Compile: success={result.success}")

    # Capture GPU attestation at compile time (proves which toolchain ran)
    gpu_attestation = None
    try:
        gpu_attestation = await _collect_attestation(sandbox)
    except (OSError, RuntimeError) as e:
        logger.warning(f"[{job_id}] GPU attestation collection failed: {e}")

    compile_dict = result.model_dump()
    diagnostics = parse_compiler_diagnostics(
        result.errors,
        source_code=translated_code,
        existing_diagnostics=compile_dict.get("diagnostics") or None,
    )

    update: dict[str, Any] = {
        "compile_result": compile_dict,
        "gpu_attestation": gpu_attestation,
        "compiler_diagnostics": diagnostics,
        "static_advisories": static_advisories,
    }

    if not result.success:
        err_text = result.errors or "Compilation failed"
        record = _build_iteration_record(
            state,
            compile_success=False,
            run_success=False,
            diff_success=False,
            error_feedback=err_text,
        )
        update["history"] = [*state.get("history", []), record]
        if not is_sandbox_unavailable_error(err_text):
            update.update(_detect_oscillation(state, translated_code, err_text))

    _record_progress(config, update)
    return update


# ============================================================
# Node 4: RUN
# ============================================================

async def run_node(
    state: AgentState,
    config: RunnableConfig | None = None,
) -> dict[str, Any]:
    """Run the compiled binary on AMD GPU with sample inputs."""
    _enforce_budget("run", state, config)
    job_id = state["job_id"]
    logger.info(f"[{job_id}] RUN")

    await broadcast(job_id, "status", {
        "state": "running",
        "iteration": state["iteration"],
    })

    sandbox = SandboxClient()
    compile_result = state["compile_result"]

    if not compile_result or not compile_result.get("success"):
        update = {"run_result": {"success": False, "stderr": "Compile failed"}}
        _record_progress(config, update)
        return update

    binary_path = compile_result["binary_path"]
    inputs = await _load_baseline_inputs(state["filename"])

    result = await sandbox.run(binary_path, inputs, timeout=settings.sandbox_timeout)

    logger.info(f"[{job_id}] Run: success={result.success}")

    # Collect GPU metrics (real rocm-smi data)
    gpu_metrics_dict = None
    try:
        from crossfire.sandbox.gpu_metrics import collect_gpu_metrics
        gpu_metrics = await collect_gpu_metrics()
        if gpu_metrics is not None:
            gpu_metrics_dict = gpu_metrics.to_dict()
            logger.info(
                f"[{job_id}] GPU: {gpu_metrics.gpu_name} ({gpu_metrics.gpu_arch}), "
                f"VRAM {gpu_metrics.vram_used_mb}/{gpu_metrics.vram_total_mb} MB"
            )
        else:
            gpu_metrics_dict = {
                "gpu_name": "Demo Mode",
                "gpu_arch": "",
                "vram_total_mb": 0,
                "vram_used_mb": 0,
                "vram_free_mb": 0,
                "gpu_utilization_pct": 0.0,
                "temperature_c": 0.0,
                "power_draw_w": 0.0,
                "captured_at": "",
                "stub_mode": True,
            }
    except (OSError, RuntimeError, ValueError) as e:
        logger.warning(f"[{job_id}] GPU metrics collection failed: {e}")
        gpu_metrics_dict = {
            "gpu_name": "Demo Mode",
            "gpu_arch": "",
            "vram_total_mb": 0,
            "vram_used_mb": 0,
            "vram_free_mb": 0,
            "gpu_utilization_pct": 0.0,
            "temperature_c": 0.0,
            "power_draw_w": 0.0,
            "captured_at": "",
            "stub_mode": True,
        }

    # Cleanup binary to avoid /tmp filling up (when local helper exists)
    if binary_path and hasattr(sandbox, "_cleanup_files"):
        sandbox._cleanup_files(binary_path)

    update = {
        "run_result": result.model_dump(),
        "gpu_metrics": gpu_metrics_dict,
    }
    _record_progress(config, update)
    return update


# ============================================================
# Node 5: DIFF
# ============================================================

async def diff_node(
    state: AgentState,
    config: RunnableConfig | None = None,
) -> dict[str, Any]:
    """Numerically diff run outputs against CUDA baseline."""
    _enforce_budget("diff", state, config)
    job_id = state["job_id"]
    logger.info(f"[{job_id}] DIFF")

    await broadcast(job_id, "status", {
        "state": "diffing",
        "iteration": state["iteration"],
    })

    sandbox = SandboxClient()
    run_result = state["run_result"]
    compile_result = state.get("compile_result", {}) or {}
    translated_code = state.get("translated_code") or ""
    baseline_outputs = await _load_baseline_outputs(state["filename"])

    if not run_result or not run_result.get("success"):
        err_text = (run_result or {}).get("stderr") or "Runtime failed"
        record = _build_iteration_record(
            state,
            compile_success=compile_result.get("success", False),
            run_success=False,
            diff_success=False,
            error_feedback=err_text,
        )
        update: dict[str, Any] = {
            "diff_result": {
                "success": False,
                "threshold": settings.agent_diff_threshold,
                "baseline_source": "analytical",
            },
            "history": [*state.get("history", []), record],
        }
        update.update(_detect_oscillation(state, translated_code, err_text))
        _record_progress(config, update)
        return update

    diff = sandbox.diff(
        run_result.get("outputs", {}),
        baseline_outputs,
        threshold=settings.agent_diff_threshold,
        baseline_source="analytical",  # our baselines are analytically computed
    )

    logger.info(f"[{job_id}] Diff: success={diff.success}, max_err={diff.max_abs_error}")

    record = _build_iteration_record(
        state,
        compile_success=compile_result.get("success", False),
        run_success=run_result.get("success", False),
        diff_success=diff.success,
        error_feedback=state.get("error_feedback"),
    )
    update = {
        "diff_result": diff.model_dump(),
        "history": [*state.get("history", []), record],
    }
    if not diff.success:
        err_summary = (
            f"OUTPUT MISMATCH: max_abs_error={diff.max_abs_error}, "
            f"mse={diff.mse}, mismatched={diff.mismatched_keys}"
        )
        update.update(_detect_oscillation(state, translated_code, err_summary))
    else:
        prior_failures = [
            h for h in state.get("history", [])
            if (not h.get("compile_success") or not h.get("diff_success"))
            and h.get("error_feedback")
        ]
        if prior_failures and translated_code:
            try:
                from crossfire.memory.store import get_memory
                from crossfire.rag.corpus import extract_rule_ids

                mem = get_memory()
                if hasattr(mem, "store_repair"):
                    last_err = str(prior_failures[-1]["error_feedback"])
                    rules = extract_rule_ids(last_err)
                    mem.store_repair(
                        error_text=last_err,
                        failed_snippet=state.get("cuda_source", "")[:1200],
                        repaired_snippet=translated_code[:1500],
                        rule_id=rules[0] if rules else None,
                        fix_notes=f"Verified repair for {state.get('filename', 'kernel.cu')}",
                    )
            except (ImportError, OSError, RuntimeError, ValueError) as exc:
                logger.debug(f"[{job_id}] Failure-repair memory store skipped: {exc}")

    _record_progress(config, update)
    return update


# ============================================================
# Node 6: DEBUG (formats error feedback)
# ============================================================

async def debug_node(
    state: AgentState,
    config: RunnableConfig | None = None,
) -> dict[str, Any]:
    """Format compile/run/diff errors as feedback for the next iteration."""
    _enforce_budget("debug", state, config)
    job_id = state["job_id"]
    logger.info(f"[{job_id}] DEBUG")

    # Broadcast the NEXT iteration number (the one about to start)
    await broadcast(job_id, "status", {
        "state": "debugging",
        "iteration": state["iteration"] + 1,
    })

    feedback_parts = []

    compile_result = state.get("compile_result", {})
    compile_errors = (compile_result or {}).get("errors")
    if compile_result and not compile_result.get("success"):
        if is_sandbox_unavailable_error(compile_errors):
            logger.debug(f"[{job_id}] Sandbox unavailable — omitting missing-sandbox feedback")
            update = {"error_feedback": None, "compiler_diagnostics": []}
            _record_progress(config, update)
            return update
        diagnostics = state.get("compiler_diagnostics") or parse_compiler_diagnostics(
            compile_result.get("errors"),
            source_code=state.get("translated_code"),
        )
        if diagnostics:
            feedback_parts.append(
                f"COMPILE ERRORS:\n{_format_diagnostics_for_prompt(diagnostics)}"
            )
        else:
            errors = compile_result.get("errors", "")
            feedback_parts.append(f"COMPILE ERRORS:\n{errors}")

    run_result = state.get("run_result", {})
    if run_result and not run_result.get("success"):
        stderr = run_result.get("stderr", "")
        feedback_parts.append(f"RUNTIME ERRORS:\n{stderr}")

    diff_result = state.get("diff_result", {})
    if diff_result and not diff_result.get("success"):
        max_err = diff_result.get("max_abs_error", "?")
        mse = diff_result.get("mse", "?")
        feedback_parts.append(
            f"OUTPUT MISMATCH: max_abs_error={max_err}, mse={mse}, "
            f"threshold={diff_result.get('threshold', 1e-5)}"
        )

    static_advisories = state.get("static_advisories") or []
    if static_advisories and feedback_parts:
        advisory_lines = [
            f"- {d.get('file', 'translated.hip')}:{d.get('line', 0)}: {d.get('message', '')}"
            for d in static_advisories[:8]
        ]
        feedback_parts.append(
            "ADVISORY STATIC WAVE64/CDNA HINTS (heuristic, non-blocking — verify before applying):\n"
            + "\n".join(advisory_lines)
        )

    raw_error_text = "\n\n".join(feedback_parts) if feedback_parts else ""
    if raw_error_text:
        from crossfire.rag.corpus import extract_rule_ids, get_targeted_chunks

        rule_ids = extract_rule_ids(raw_error_text)

        # 1. Check failure-mode repair memory for a proven prior fix
        try:
            from crossfire.memory.store import get_memory

            mem = get_memory()
            if hasattr(mem, "lookup_repair"):
                prior_fix = mem.lookup_repair(
                    raw_error_text,
                    rule_id=rule_ids[0] if rule_ids else None,
                )
                if prior_fix:
                    notes = f" ({prior_fix['fix_notes']})" if prior_fix.get("fix_notes") else ""
                    feedback_parts.append(
                        f"PROVEN PRIOR FIX FROM MEMORY{notes}:\n"
                        f"```cpp\n{prior_fix['repaired_snippet'][:1000]}\n```"
                    )
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            logger.debug(f"[{job_id}] Failure-repair memory lookup skipped: {exc}")

        # 2. Attach compact, deterministic per-rule / per-diagnostic ROCm reference chunks
        targeted_chunks = get_targeted_chunks(raw_error_text, rule_ids=rule_ids, max_chunks=2)
        if targeted_chunks:
            chunk_blocks = [
                f"### {chunk['id']}\n{chunk['text'].strip()}"
                for chunk in targeted_chunks
            ]
            feedback_parts.append(
                "TARGETED ROCM REFERENCE:\n" + "\n\n".join(chunk_blocks)
            )

    feedback = "\n\n".join(feedback_parts) if feedback_parts else "Unknown error"
    logger.debug(f"[{job_id}] Feedback: {feedback[:200]}...")

    update = {"error_feedback": feedback}
    _record_progress(config, update)
    return update


# ============================================================
# Helper functions (async — no event-loop blocking)
# ============================================================

async def _load_baseline_inputs(filename: str) -> dict[str, Any]:
    """Load cached sample inputs for a CUDA filename (async, non-blocking)."""
    import json
    from pathlib import Path

    def _read():
        baselines_dir = Path(__file__).parent.parent.parent.parent / "samples" / "baselines"
        inputs_file = baselines_dir / f"{Path(filename).stem}_inputs.json"
        if inputs_file.exists():
            with open(inputs_file) as f:
                return json.load(f)
        return {"N": 1024, "seed": 42}

    import asyncio
    return await asyncio.to_thread(_read)


async def _load_baseline_outputs(filename: str) -> dict[str, Any]:
    """Load cached CUDA baseline outputs for diffing (async, non-blocking)."""
    import json
    from pathlib import Path

    def _read():
        baselines_dir = Path(__file__).parent.parent.parent.parent / "samples" / "baselines"
        outputs_file = baselines_dir / f"{Path(filename).stem}_outputs.json"
        if outputs_file.exists():
            with open(outputs_file) as f:
                return json.load(f)
        logger.warning(f"No baseline outputs for {filename}, validation will fail")
        return {}

    import asyncio
    return await asyncio.to_thread(_read)
