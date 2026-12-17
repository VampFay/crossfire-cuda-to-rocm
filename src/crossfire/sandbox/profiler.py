"""ROCm profiler integration (rocprofv3) with graceful NOT_INSTALLED fallback."""
from __future__ import annotations

import asyncio
import csv
import io
import json
import os
import shutil
import signal
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from loguru import logger

from crossfire.schemas import BenchmarkResult


@dataclass
class ProfilerResult:
    """Result from running rocprofv3 or checking profiler availability."""

    status: str  # "ok" | "NOT_INSTALLED" | "error"
    benchmark: BenchmarkResult | None = None
    raw_summary: dict[str, Any] = field(default_factory=dict)
    message: str = ""


def _percentile(sorted_vals: list[float], pct: float) -> float:
    """Compute percentile using linear interpolation on a non-empty sorted list."""
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    rank = (len(sorted_vals) - 1) * pct
    low = int(rank)
    high = min(low + 1, len(sorted_vals) - 1)
    frac = rank - low
    return sorted_vals[low] + (sorted_vals[high] - sorted_vals[low]) * frac


def _extract_durations_ms_from_csv(raw_text: str) -> list[float]:
    """Extract kernel durations in milliseconds from rocprofv3 CSV output."""
    reader = csv.DictReader(io.StringIO(raw_text.strip()))
    durations_ms: list[float] = []
    for row in reader:
        if not row:
            continue
        norm = {str(k).strip().lower(): str(v).strip() for k, v in row.items() if k}
        if norm.get("durationns"):
            durations_ms.append(float(norm["durationns"]) / 1_000_000.0)
        elif norm.get("duration_ns"):
            durations_ms.append(float(norm["duration_ns"]) / 1_000_000.0)
        elif (
            "start_timestamp" in norm
            and "end_timestamp" in norm
            and norm["start_timestamp"]
            and norm["end_timestamp"]
        ):
            delta_ns = float(norm["end_timestamp"]) - float(norm["start_timestamp"])
            if delta_ns >= 0:
                durations_ms.append(delta_ns / 1_000_000.0)
        elif norm.get("average_ns"):
            durations_ms.append(float(norm["average_ns"]) / 1_000_000.0)
    return durations_ms


def _extract_durations_ms_from_json(raw_text: str) -> list[float]:
    """Extract kernel durations in milliseconds from rocprofv3 JSON output."""
    payload = json.loads(raw_text)
    records: list[dict[str, Any]] = []
    if isinstance(payload, list):
        records = [r for r in payload if isinstance(r, dict)]
    elif isinstance(payload, dict):
        for key in ("kernels", "kernel_dispatch", "traceEvents", "results", "records"):
            val = payload.get(key)
            if isinstance(val, list):
                records.extend(r for r in val if isinstance(r, dict))

    durations_ms: list[float] = []
    for rec in records:
        if "duration_ns" in rec:
            durations_ms.append(float(rec["duration_ns"]) / 1_000_000.0)
        elif "DurationNs" in rec:
            durations_ms.append(float(rec["DurationNs"]) / 1_000_000.0)
        elif "start_timestamp" in rec and "end_timestamp" in rec:
            delta_ns = float(rec["end_timestamp"]) - float(rec["start_timestamp"])
            if delta_ns >= 0:
                durations_ms.append(delta_ns / 1_000_000.0)
        elif "dur" in rec:
            # Chrome traceEvents use microseconds by convention
            durations_ms.append(float(rec["dur"]) / 1_000.0)
    return durations_ms


def parse_rocprofv3_output(raw_text: str, fmt: str = "auto") -> BenchmarkResult:
    """Parse rocprofv3 CSV or JSON output into a ``BenchmarkResult``."""
    stripped = raw_text.strip()
    if not stripped:
        raise ValueError("Empty rocprofv3 output")

    chosen = fmt.lower()
    if chosen == "auto":
        chosen = "json" if stripped.startswith(("{", "[")) else "csv"

    if chosen == "json":
        durations = _extract_durations_ms_from_json(stripped)
    elif chosen == "csv":
        durations = _extract_durations_ms_from_csv(stripped)
    else:
        raise ValueError(f"Unsupported rocprofv3 format: {fmt!r}")

    if not durations:
        raise ValueError("No kernel duration records found in rocprofv3 output")

    sorted_d = sorted(durations)
    return BenchmarkResult(
        rocm_median_ms=_percentile(sorted_d, 0.50),
        rocm_p90_ms=_percentile(sorted_d, 0.90),
        rocm_p95_ms=_percentile(sorted_d, 0.95),
        repetitions=len(sorted_d),
        notes=f"Parsed {len(sorted_d)} kernel sample(s) from rocprofv3 ({chosen}).",
    )


async def profile_binary(
    binary_path: str,
    timeout: int = 60,
) -> ProfilerResult:
    """Run ``rocprofv3`` on a compiled binary; degrades gracefully if not installed."""
    if shutil.which("rocprofv3") is None:
        return ProfilerResult(
            status="NOT_INSTALLED",
            message="rocprofv3 not found on PATH; skipping hardware profiling.",
        )

    out_dir = tempfile.mkdtemp(prefix="crossfire_prof_")
    try:
        proc = await asyncio.create_subprocess_exec(
            "rocprofv3",
            "--kernel-trace",
            "-d",
            out_dir,
            "--output-format",
            "json",
            "--",
            binary_path,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,
        )
        try:
            _stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout)
        except TimeoutError:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            await proc.wait()
            return ProfilerResult(
                status="error",
                message=f"rocprofv3 timed out after {timeout}s",
            )

        if proc.returncode != 0:
            err_msg = stderr.decode(errors="replace").strip() if stderr else "rocprofv3 failed"
            return ProfilerResult(status="error", message=err_msg)

        for candidate in sorted(Path(out_dir).rglob("*")):
            if candidate.is_file() and candidate.suffix.lower() in (".json", ".csv"):
                raw = candidate.read_text(encoding="utf-8", errors="replace")
                try:
                    bench = parse_rocprofv3_output(raw)
                    return ProfilerResult(
                        status="ok",
                        benchmark=bench,
                        raw_summary={"file": candidate.name, "samples": bench.repetitions},
                        message="rocprofv3 profiling complete",
                    )
                except ValueError:
                    continue

        return ProfilerResult(
            status="error",
            message="rocprofv3 completed but produced no parseable trace output.",
        )
    except OSError as exc:
        logger.warning(f"rocprofv3 execution error: {exc}")
        return ProfilerResult(status="error", message=str(exc))
    finally:
        shutil.rmtree(out_dir, ignore_errors=True)
