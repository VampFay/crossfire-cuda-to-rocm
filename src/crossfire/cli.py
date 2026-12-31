"""Command-line interface for Crossfire (crossfire-rocm).

Uses only the Python standard library for argument parsing and lazy-imports
heavy subcommand dependencies so ``crossfire --version`` and
``crossfire audit`` execute with zero GPU and zero API keys required.
"""
from __future__ import annotations

import argparse
import asyncio
import inspect
import json
import logging
import os
import sys
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from crossfire import __version__

# Stable CLI exit codes for CI pipelines
EXIT_OK = 0
EXIT_FINDINGS = 1
EXIT_USAGE_OR_CONFIG = 2
EXIT_SANDBOX_UNAVAILABLE = 3
EXIT_INCOMPLETE = 4

PROVIDER_CHOICES = (
    "auto",
    "anthropic",
    "vllm",
    "fireworks",
    "ollama",
    "openai",
    "gemini",
    "openrouter",
)


def _write_output(content: str, output_path: str | None) -> None:
    """Write CLI output to a file path or stdout."""
    if output_path and output_path != "-":
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    else:
        sys.stdout.write(content)
        if not content.endswith("\n"):
            sys.stdout.write("\n")


def _finding_severity(finding: Any) -> str:
    """Extract normalized lowercase severity from a finding object or dict."""
    if isinstance(finding, dict):
        return str(finding.get("severity", "")).lower()
    return str(getattr(finding, "severity", "")).lower()


def _should_fail(findings: Sequence[Any], fail_on: str) -> bool:
    """Return True if any finding meets the configured --fail-on threshold."""
    if fail_on == "none":
        return False
    severities = {_finding_severity(f) for f in findings}
    if fail_on == "error":
        return "error" in severities
    if fail_on == "warning":
        return bool(severities & {"error", "warning"})
    return False


def _handle_audit(args: argparse.Namespace) -> int:
    """Execute ``crossfire audit`` against one or more paths."""
    from crossfire.analyzers.wave64_auditor import (
        audit_path,
        filter_against_baseline,
        format_html,
        format_json,
        format_markdown,
        format_sarif,
        format_terminal,
    )

    targets = [Path(p) for p in args.paths]
    missing = [str(p) for p in targets if not p.exists()]
    if missing:
        sys.stderr.write(f"Error: path not found: {', '.join(missing)}\n")
        return 2

    if args.baseline and not Path(args.baseline).is_file():
        sys.stderr.write(f"Error: baseline file not found: {args.baseline}\n")
        return 2

    compile_commands = getattr(args, "compile_commands", None)
    if compile_commands and not Path(compile_commands).is_file():
        sys.stderr.write(f"Error: compile_commands file not found: {compile_commands}\n")
        return 2

    ignore_rules: list[str] = []
    for raw_item in args.ignore or []:
        for part in str(raw_item).split(","):
            cleaned = part.strip().upper()
            if cleaned:
                ignore_rules.append(cleaned)

    effective_target = args.target
    arch_arg = getattr(args, "arch", None)
    if arch_arg:
        from crossfire.analyzers.wave64.rules import resolve_arches_to_target
        raw_arches = [a.strip() for item in arch_arg for a in str(item).split(",") if a.strip()]
        try:
            effective_target = resolve_arches_to_target(raw_arches)
        except ValueError as exc:
            sys.stderr.write(f"Error: {exc}\n")
            return EXIT_USAGE_OR_CONFIG

    findings: list[Any] = []
    for target in targets:
        findings.extend(
            audit_path(
                target,
                target=effective_target,
                ignore_rules=ignore_rules or None,
                compile_commands=compile_commands,
            )
        )

    if args.baseline:
        try:
            findings = filter_against_baseline(findings, args.baseline)
        except (OSError, TypeError, ValueError, json.JSONDecodeError) as exc:
            sys.stderr.write(f"Error loading baseline {args.baseline}: {exc}\n")
            return 2

    formatters = {
        "terminal": format_terminal,
        "json": format_json,
        "sarif": format_sarif,
        "markdown": format_markdown,
        "html": format_html,
    }
    rendered = formatters[args.format](findings)
    _write_output(rendered, args.output)

    if any(f.rule_id == "CF-SCAN-001" for f in findings):
        return 4
    return 1 if _should_fail(findings, args.fail_on) else 0


def _default_hip_output(source_path: Path) -> Path:
    """Compute default .hip output path next to the input file."""
    if source_path.suffix == ".hip":
        return source_path.with_name(f"{source_path.stem}.ported.hip")
    return source_path.with_suffix(".hip")


def _retrieve_rag_context(cuda_source: str) -> str:
    """Best-effort RAG context lookup; returns empty string when unavailable."""
    try:
        from crossfire.config import settings
        from crossfire.rag.retriever import get_rag_retriever

        retriever = get_rag_retriever()
        chunks = retriever.retrieve(cuda_source, top_k=settings.rag_top_k)
        return "\n\n---\n\n".join(chunks)
    except Exception:  # noqa: BLE001
        return ""


def _validate_explicit_client_credentials(client: Any, provider: str) -> None:
    """Raise ValueError when an explicit remote provider client lacks credentials."""
    if hasattr(client, "_resolve_api_key"):
        if getattr(client, "requires_api_key", True) and not client._resolve_api_key():
            raise ValueError(
                f"API key for provider '{provider}' is not set. "
                "Set it in your environment or .env."
            )
    elif type(client).__name__ == "FireworksClient":
        from crossfire.config import settings

        allow_stub = os.environ.get("ALLOW_STUB_FALLBACK", "").lower() == "true"
        if not settings.fireworks_api_key and not allow_stub:
            raise ValueError(
                "API key for provider 'fireworks' is not set. "
                "Set FIREWORKS_API_KEY in your environment or .env."
            )


def _collect_unverified_static_advisories(
    hip_code: str,
    filename: str,
) -> list[dict[str, Any]]:
    """Run non-blocking Wave64/CDNA static audit on ported HIP output."""
    try:
        from crossfire.agents.nodes import _run_post_translate_static_check

        _text, advisories = _run_post_translate_static_check(hip_code, filename)
        return advisories
    except Exception:  # noqa: BLE001
        return []


async def _port_no_sandbox(
    cuda_source: str,
    filename: str,
    provider: str,
) -> tuple[str, dict[str, Any]]:
    """Translate CUDA to HIP without Docker/GPU sandbox execution."""
    prev_allow_stub = os.environ.get("ALLOW_STUB_SANDBOX")
    os.environ["ALLOW_STUB_SANDBOX"] = "true"
    try:
        explicit_client = None
        if provider != "auto":
            from crossfire.models.registry import ProviderRegistry

            # Validate provider credentials/config BEFORE initializing RAG/chromadb
            explicit_client = ProviderRegistry().get_client(provider=provider)
            _validate_explicit_client_credentials(explicit_client, provider)

        rag_context = _retrieve_rag_context(cuda_source)
        try:
            from crossfire.agents.nodes import _build_static_audit_guidance

            audit_section = _build_static_audit_guidance(cuda_source, filename)
            if audit_section:
                rag_context = (
                    f"{rag_context}\n\n{audit_section}" if rag_context else audit_section
                )
        except Exception as exc:  # noqa: BLE001
            logging.getLogger(__name__).debug(
                "Static audit guidance skipped in --no-sandbox mode: %s", exc
            )

        if explicit_client is not None:
            from crossfire.models.base import managed_client

            async with managed_client(explicit_client) as client:
                response = await client.translate(cuda_source, rag_context=rag_context)
            return response.code, {
                "provider": provider,
                "model": response.model_name or provider,
                "strategy": "llm",
                "stub_mode": response.used_stub,
                "tokens_used": response.tokens_used,
                "cost_usd": response.cost_usd,
                "sandbox": "disabled",
                "static_advisories": _collect_unverified_static_advisories(response.code, filename),
            }

        # In auto mode without sandbox, try ProviderRegistry first if configured
        # with a real (non-stub) backend, otherwise fall back to deterministic HIPIFY.
        try:
            from crossfire.models.base import managed_client
            from crossfire.models.registry import ProviderRegistry

            async with managed_client(ProviderRegistry().get_client(provider="auto")) as client:
                response = await client.translate(cuda_source, rag_context=rag_context)
            if response.code and not response.used_stub:
                return response.code, {
                    "provider": "auto",
                    "model": response.model_name or "auto",
                    "strategy": "llm",
                    "stub_mode": False,
                    "tokens_used": response.tokens_used,
                    "cost_usd": response.cost_usd,
                    "sandbox": "disabled",
                    "static_advisories": _collect_unverified_static_advisories(response.code, filename),
                }
        except Exception as exc:  # noqa: BLE001
            logging.getLogger(__name__).debug("Auto provider lookup fell back to HIPIFY: %s", exc)

        from crossfire.migration.hipify_adapter import hipify_file

        hipified = await hipify_file(cuda_source, filename)
        if hipified is None:
            raise RuntimeError("No LLM provider available and HIPIFY returned no output.")

        return hipified, {
            "provider": "hipify",
            "model": "deterministic",
            "strategy": "mechanical",
            "stub_mode": False,
            "tokens_used": 0,
            "cost_usd": 0.0,
            "sandbox": "disabled",
            "static_advisories": _collect_unverified_static_advisories(hipified, filename),
        }
    finally:
        if prev_allow_stub is None:
            os.environ.pop("ALLOW_STUB_SANDBOX", None)
        else:
            os.environ["ALLOW_STUB_SANDBOX"] = prev_allow_stub


def _port_directory(source_dir: Path, args: argparse.Namespace) -> int:
    """Port a multi-file CUDA directory using dependency DAG + build migration."""
    from crossfire.migration.build_migrator import generate_build_patches
    from crossfire.migration.planner import plan_migration, resolve_dependency_dag

    plan = plan_migration(source_dir)
    dag = resolve_dependency_dag(source_dir)
    build_res = generate_build_patches(source_dir)

    out_root = Path(args.output) if args.output and args.output != "-" else source_dir
    out_root.mkdir(parents=True, exist_ok=True)

    async def _run_all_units() -> tuple[list[dict[str, Any]], bool]:
        ported: list[dict[str, Any]] = []
        ok_all = True
        for unit in dag:
            rel_path = Path(unit["path"])
            cu_path = source_dir / rel_path
            if not cu_path.is_file():
                continue
            cuda_source = cu_path.read_text(encoding="utf-8", errors="replace")
            include_dirs = unit.get("include_dirs", [])

            if args.no_sandbox:
                try:
                    translated_code, meta = await _port_no_sandbox(
                        cuda_source, cu_path.name, args.provider
                    )
                    ok = bool(translated_code.strip())
                except Exception as exc:  # noqa: BLE001
                    sys.stderr.write(f"Error porting {cu_path}: {exc}\n")
                    translated_code = ""
                    meta = {"error": str(exc)}
                    ok = False
            else:
                from crossfire.agents.graph import run_agent

                prev_env_provider = os.environ.get("CROSSFIRE_PROVIDER")
                prev_settings_provider = None
                settings_obj = None
                if args.provider != "auto":
                    from crossfire.config import settings as settings_obj

                    prev_settings_provider = settings_obj.crossfire_provider
                    os.environ["CROSSFIRE_PROVIDER"] = args.provider
                    settings_obj.crossfire_provider = args.provider
                try:
                    job_id = f"cli-{uuid.uuid4().hex[:8]}"
                    result = await run_agent(
                        job_id=job_id,
                        cuda_source=cuda_source,
                        filename=cu_path.name,
                        force_remote=args.provider not in ("auto", "vllm", "ollama"),
                        max_iterations=args.max_iters,
                        include_dirs=include_dirs,
                        allowed_include_roots=[str(source_dir)],
                        provider=args.provider,
                    )
                finally:
                    if settings_obj is not None:
                        settings_obj.crossfire_provider = prev_settings_provider
                    if args.provider != "auto":
                        if prev_env_provider is None:
                            os.environ.pop("CROSSFIRE_PROVIDER", None)
                        else:
                            os.environ["CROSSFIRE_PROVIDER"] = prev_env_provider
                translated_code = result.translated_code or ""
                ok = result.status.value == "done"
                meta = {
                    "job_id": result.job_id,
                    "status": result.status.value,
                    "verification_level": result.verification_level.value,
                    "static_advisories": list(getattr(result, "static_advisories", []) or []),
                }
                if result.error:
                    meta["error"] = result.error

            out_hip = out_root / rel_path.with_suffix(".hip")
            if translated_code:
                _write_output(translated_code, str(out_hip))

            ported.append({
                "source": unit["path"],
                "output": str(out_hip),
                "dependencies": unit.get("dependencies", []),
                "include_dirs": include_dirs,
                "success": ok,
                **meta,
            })
            if not ok:
                ok_all = False
        return ported, ok_all

    ported_files, all_ok = asyncio.run(_run_all_units())

    patch_path = None
    if build_res.combined_patch:
        patch_path = str(out_root / "build_migration.patch")
        _write_output(build_res.combined_patch, patch_path)

    summary = {
        "directory": str(source_dir),
        "migration_plan": plan.model_dump(mode="json"),
        "files": ported_files,
        "build_patch_file": patch_path,
        "build_notes": build_res.notes,
    }
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")
    return 0 if all_ok else 1


def _handle_port(args: argparse.Namespace) -> int:
    """Execute ``crossfire port`` on a CUDA source file or directory."""
    source_path = Path(args.file)
    if source_path.is_dir():
        return _port_directory(source_path, args)
    if not source_path.is_file():
        sys.stderr.write(f"Error: source path not found: {source_path}\n")
        return 2

    cuda_source = source_path.read_text(encoding="utf-8", errors="replace")
    out_target = args.output or str(_default_hip_output(source_path))

    if args.no_sandbox:
        try:
            translated_code, summary = asyncio.run(
                _port_no_sandbox(cuda_source, source_path.name, args.provider)
            )
        except ValueError as exc:
            sys.stderr.write(f"Configuration error porting {source_path}: {exc}\n")
            return 2
        except Exception as exc:  # noqa: BLE001
            sys.stderr.write(f"Error porting {source_path}: {exc}\n")
            return 1
        success = bool(translated_code.strip())
    else:
        from crossfire.agents.graph import run_agent

        prev_env_provider = os.environ.get("CROSSFIRE_PROVIDER")
        prev_settings_provider = None
        settings_obj = None
        if args.provider != "auto":
            from crossfire.config import settings as settings_obj

            prev_settings_provider = settings_obj.crossfire_provider
            os.environ["CROSSFIRE_PROVIDER"] = args.provider
            settings_obj.crossfire_provider = args.provider

        try:
            job_id = f"cli-{uuid.uuid4().hex[:8]}"
            kwargs: dict[str, Any] = {
                "job_id": job_id,
                "cuda_source": cuda_source,
                "filename": source_path.name,
                "force_remote": args.provider not in ("auto", "vllm", "ollama"),
                "max_iterations": args.max_iters,
            }
            if "provider" in inspect.signature(run_agent).parameters:
                kwargs["provider"] = args.provider

            result = asyncio.run(run_agent(**kwargs))
        finally:
            if settings_obj is not None:
                settings_obj.crossfire_provider = prev_settings_provider
            if args.provider != "auto":
                if prev_env_provider is None:
                    os.environ.pop("CROSSFIRE_PROVIDER", None)
                else:
                    os.environ["CROSSFIRE_PROVIDER"] = prev_env_provider
        translated_code = result.translated_code or ""
        success = result.status.value == "done"
        summary = {
            "job_id": result.job_id,
            "status": result.status.value,
            "verification_level": result.verification_level.value,
            "provider": args.provider,
            "iterations": len(result.iterations),
            "tokens_used": result.total_tokens,
            "cost_usd": result.total_cost_usd,
            "stub_mode": result.stub_mode,
            "static_advisories": list(getattr(result, "static_advisories", []) or []),
        }
        if result.error:
            summary["error"] = result.error

    advisories = summary.get("static_advisories") or []
    if advisories:
        sys.stderr.write(
            f"Advisory: {len(advisories)} unverified static Wave64/CDNA finding(s) in translated output:\n"
        )
        for adv in advisories:
            sys.stderr.write(
                f"  - [unverified] {adv.get('file', out_target)}:{adv.get('line', 0)}: "
                f"{adv.get('message', '')}\n"
            )
    if translated_code:
        _write_output(translated_code, out_target)
    if out_target != "-":
        summary["output"] = out_target
        sys.stdout.write(json.dumps(summary, indent=2) + "\n")

    return 0 if success else 1


def _load_verify_fixtures(
    hip_path: Path,
    baseline_arg: str | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load inputs and expected baseline outputs for ``crossfire verify``."""
    baselines_dir = Path(__file__).resolve().parent.parent.parent / "samples" / "baselines"
    stem = hip_path.stem

    inputs: dict[str, Any] = {"N": 1024, "seed": 42}
    inputs_file = baselines_dir / f"{stem}_inputs.json"
    if inputs_file.is_file():
        inputs = json.loads(inputs_file.read_text(encoding="utf-8"))

    baseline_outputs: dict[str, Any] = {}
    if baseline_arg:
        raw = json.loads(Path(baseline_arg).read_text(encoding="utf-8"))
        if isinstance(raw, dict) and "outputs" in raw and isinstance(raw["outputs"], dict):
            baseline_outputs = raw["outputs"]
            if isinstance(raw.get("inputs"), dict):
                inputs = raw["inputs"]
        elif isinstance(raw, dict):
            baseline_outputs = raw
    else:
        outputs_file = baselines_dir / f"{stem}_outputs.json"
        if outputs_file.is_file():
            baseline_outputs = json.loads(outputs_file.read_text(encoding="utf-8"))

    return inputs, baseline_outputs


async def _run_verify(
    hip_path: Path,
    baseline_arg: str | None,
    arch: str,
    hip_platform: str = "amd",
) -> tuple[dict[str, Any], bool]:
    """Compile, run, and optionally diff a HIP file in SandboxClient."""
    from crossfire.config import settings
    from crossfire.sandbox.compiler import SandboxClient

    prev_env_arch = os.environ.get("PYTORCH_ROCM_ARCH")
    prev_settings_arch = settings.pytorch_rocm_arch
    os.environ["PYTORCH_ROCM_ARCH"] = arch
    settings.pytorch_rocm_arch = arch

    try:
        hip_source = hip_path.read_text(encoding="utf-8")
        inputs, baseline_outputs = _load_verify_fixtures(hip_path, baseline_arg)

        sandbox = SandboxClient()
        use_direct = not sandbox.is_available() and sandbox.is_direct_mode()
        compile_kwargs: dict[str, Any] = {"filename": hip_path.name}
        if hip_platform != "amd":
            compile_kwargs["hip_platform"] = hip_platform

        compile_result = (
            await sandbox.compile_direct(hip_source, **compile_kwargs)
            if use_direct
            else await sandbox.compile(hip_source, **compile_kwargs)
        )
    finally:
        settings.pytorch_rocm_arch = prev_settings_arch
        if prev_env_arch is None:
            os.environ.pop("PYTORCH_ROCM_ARCH", None)
        else:
            os.environ["PYTORCH_ROCM_ARCH"] = prev_env_arch

    run_result = None
    diff_result = None
    baseline_available = bool(baseline_outputs)
    baseline_source: str | None = (
        ("user_baseline" if baseline_arg else "analytical") if baseline_available else None
    )

    if compile_result.success and compile_result.binary_path:
        try:
            run_result = (
                await sandbox.run_direct(
                    compile_result.binary_path,
                    inputs,
                    timeout=settings.sandbox_timeout,
                )
                if use_direct
                else await sandbox.run(
                    compile_result.binary_path,
                    inputs,
                    timeout=settings.sandbox_timeout,
                )
            )
        finally:
            if hasattr(sandbox, "_cleanup_files"):
                sandbox._cleanup_files(compile_result.binary_path)

        if run_result.success and baseline_available:
            diff_result = sandbox.diff(
                run_result.outputs or {},
                baseline_outputs,
                threshold=settings.agent_diff_threshold,
                baseline_source=baseline_source or "analytical",
            )

    compile_success = bool(compile_result.success)
    execution_success = bool(run_result is not None and run_result.success)
    differentially_verified = bool(
        baseline_available and execution_success and diff_result is not None and diff_result.success
    )
    verified = (
        compile_success
        and execution_success
        and (differentially_verified if baseline_available else True)
    )

    if not compile_success:
        verification_level = "failed"
        verification_summary = "Verification failed during hipcc compilation."
    elif not execution_success:
        verification_level = "compiled"
        verification_summary = "Compiled cleanly, but kernel execution failed."
    elif baseline_available and differentially_verified:
        verification_level = "differentially_verified"
        verification_summary = (
            f"Compiled, executed, and differentially verified against {baseline_source} baseline."
        )
    elif baseline_available:
        verification_level = "failed"
        verification_summary = (
            f"Compiled and executed, but differential verification against {baseline_source} baseline failed."
        )
    else:
        verification_level = "executed"
        verification_summary = (
            "Compiled and executed without a baseline (differential verification was NOT performed)."
        )

    payload: dict[str, Any] = {
        "file": str(hip_path),
        "arch": arch,
        "success": verified,
        "compile_success": compile_success,
        "execution_success": execution_success,
        "baseline_available": baseline_available,
        "baseline_source": baseline_source,
        "differentially_verified": differentially_verified,
        "verification_level": verification_level,
        "verification_summary": verification_summary,
        "compile": compile_result.model_dump(mode="json"),
        "run": run_result.model_dump(mode="json") if run_result is not None else None,
        "diff": diff_result.model_dump(mode="json") if diff_result is not None else None,
    }
    return payload, verified


def _is_sandbox_unavailable_for_cli(errors: str | None) -> bool:
    """Return True when verify/port failed because Docker or ROCm sandbox is unavailable."""
    if not errors:
        return False
    from crossfire.agents.nodes import is_sandbox_unavailable_error

    if is_sandbox_unavailable_error(errors):
        return True
    lowered = errors.lower()
    return "docker" in lowered and any(
        tok in lowered
        for tok in ("not installed", "not running", "not found", "cannot connect", "daemon", "unavailable")
    )


def _handle_verify(args: argparse.Namespace) -> int:
    """Execute ``crossfire verify`` on a HIP file."""
    hip_path = Path(args.hip_file)
    if not hip_path.is_file():
        sys.stderr.write(f"Error: HIP file not found: {hip_path}\n")
        return 2
    if args.baseline and not Path(args.baseline).is_file():
        sys.stderr.write(f"Error: baseline file not found: {args.baseline}\n")
        return 2

    payload, verified = asyncio.run(
        _run_verify(hip_path, args.baseline, args.arch, args.hip_platform)
    )
    sys.stderr.write(
        f"[{payload['verification_level']}] {payload['verification_summary']}\n"
    )
    sys.stdout.write(json.dumps(payload, indent=2) + "\n")
    if verified:
        return 0
    compile_errors = (payload.get("compile") or {}).get("errors")
    if _is_sandbox_unavailable_for_cli(compile_errors):
        return 3
    return 1


def _handle_serve(args: argparse.Namespace) -> int:
    """Execute ``crossfire serve`` to launch the FastAPI server."""
    try:
        import fastapi  # noqa: F401
        import uvicorn
    except ImportError:
        sys.stderr.write(
            "Server dependencies are not installed. "
            'Install them with: pip install "crossfire-rocm[server]"\n'
        )
        return 1

    uvicorn.run("crossfire.main:app", host=args.host, port=args.port)
    return 0


def _handle_schema(args: argparse.Namespace) -> int:
    """Execute ``crossfire schema`` to export Pydantic JSON Schemas."""
    from crossfire.schemas import export_json_schema

    try:
        payload = export_json_schema(args.model)
    except ValueError as exc:
        sys.stderr.write(f"Error: {exc}\n")
        return 1

    rendered = json.dumps(payload, indent=2) + "\n"
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered, encoding="utf-8")
    else:
        sys.stdout.write(rendered)
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Construct the top-level ArgumentParser for ``crossfire``."""
    parser = argparse.ArgumentParser(
        prog="crossfire",
        description="Crossfire — CUDA-to-ROCm Wave64 auditor, translation agent, and verifier",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Exit codes:\n"
            "  0  Clean / verification passed\n"
            "  1  Audit findings threshold hit or verification failed\n"
            "  2  CLI usage, missing path, or configuration error\n"
            "  3  ROCm/Docker sandbox unavailable"
        ),
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"crossfire-rocm {__version__}",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    # audit
    audit_parser = subparsers.add_parser(
        "audit",
        help="Audit CUDA/HIP source files for Wave64 & ROCm portability hazards",
    )
    audit_parser.add_argument(
        "paths",
        nargs="+",
        metavar="PATH",
        help="File(s) or directory(ies) to audit",
    )
    audit_parser.add_argument(
        "--format",
        choices=("terminal", "json", "sarif", "markdown", "html"),
        default="terminal",
        help="Output format (default: terminal)",
    )
    audit_parser.add_argument(
        "--output",
        metavar="FILE",
        default=None,
        help="Write output to FILE instead of stdout",
    )
    audit_parser.add_argument(
        "--fail-on",
        choices=("error", "warning", "none"),
        default="error",
        help="Minimum finding severity that triggers a non-zero exit code (default: error)",
    )
    audit_parser.add_argument(
        "--target",
        choices=("cdna", "rdna", "all"),
        default=None,
        help="Target AMD GPU family (cdna=Wave64 CDNA 1-4, rdna=Wave32 RDNA/CDNA 5, or all)",
    )
    audit_parser.add_argument(
        "--arch",
        action="append",
        default=[],
        metavar="GFX[,GFX]",
        help="Explicit AMD gfx target(s), e.g. gfx942 (Wave64) or gfx1250 (CDNA 5 Wave32)",
    )
    audit_parser.add_argument(
        "--ignore",
        action="append",
        default=[],
        metavar="RULE_ID[,RULE_ID]",
        help="Rule ID(s) to ignore (comma-separated or repeated)",
    )
    audit_parser.add_argument(
        "--baseline",
        metavar="JSON",
        default=None,
        help="Path to a crossfire audit JSON baseline; suppress pre-existing findings",
    )
    audit_parser.add_argument(
        "--compile-commands",
        metavar="JSON",
        default=None,
        help="Path to compile_commands.json for build-aware translation-unit and header reachability",
    )
    audit_parser.set_defaults(handler=_handle_audit)

    # port
    port_parser = subparsers.add_parser(
        "port",
        help="Translate a CUDA file to ROCm HIP",
    )
    port_parser.add_argument("file", help="Path to the CUDA (.cu/.cuh) source file")
    port_parser.add_argument(
        "--provider",
        choices=PROVIDER_CHOICES,
        default="auto",
        help="LLM provider to use (default: auto)",
    )
    port_parser.add_argument(
        "--output",
        metavar="FILE",
        default=None,
        help="Output .hip file path (default: <input>.hip)",
    )
    port_parser.add_argument(
        "--max-iters",
        type=int,
        default=5,
        metavar="N",
        help="Maximum repair iterations in agent mode (default: 5)",
    )
    port_parser.add_argument(
        "--no-sandbox",
        action="store_true",
        help="Skip Docker/GPU compile-run-diff loop and translate only",
    )
    port_parser.set_defaults(handler=_handle_port)

    # verify
    verify_parser = subparsers.add_parser(
        "verify",
        help="Compile, run, and numerically diff a HIP file in the ROCm sandbox",
    )
    verify_parser.add_argument("hip_file", help="Path to the .hip file to verify")
    verify_parser.add_argument(
        "--baseline",
        metavar="JSON",
        default=None,
        help="Path to baseline outputs JSON (or {inputs, outputs} fixture)",
    )
    verify_parser.add_argument(
        "--arch",
        default="gfx942",
        help="Target AMD GPU architecture (default: gfx942)",
    )
    verify_parser.add_argument(
        "--hip-platform",
        choices=("amd", "nvidia"),
        default="amd",
        help="HIP_PLATFORM target for pre-validation (default: amd)",
    )
    verify_parser.set_defaults(handler=_handle_verify)

    # serve
    serve_parser = subparsers.add_parser(
        "serve",
        help="Start the Crossfire FastAPI server",
    )
    serve_parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Bind address (default: 127.0.0.1)",
    )
    serve_parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Bind port (default: 8000)",
    )
    serve_parser.set_defaults(handler=_handle_serve)

    # schema
    schema_parser = subparsers.add_parser(
        "schema",
        help="Export JSON Schema (Draft 2020-12) for Crossfire audit and migration models",
    )
    schema_parser.add_argument(
        "model",
        nargs="?",
        default="all",
        choices=("all", "audit-finding", "audit-report", "migration-plan", "translation-result"),
        help="Schema to export (default: all)",
    )
    schema_parser.add_argument(
        "--output",
        metavar="FILE",
        default=None,
        help="Write schema JSON to FILE instead of stdout",
    )
    schema_parser.set_defaults(handler=_handle_schema)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint registered as ``crossfire = crossfire.cli:main``."""
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        if exc.code is None:
            return 0
        return exc.code if isinstance(exc.code, int) else 1

    try:
        return int(args.handler(args))
    except ModuleNotFoundError as exc:
        cmd = getattr(args, "command", None)
        extra = "server" if cmd == "serve" else "agent"
        print(
            f"error: 'crossfire {cmd or ''}' requires optional dependencies "
            f"(missing '{exc.name}'). Install with: pip install 'crossfire-rocm[{extra}]'",
            file=sys.stderr,
        )
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
