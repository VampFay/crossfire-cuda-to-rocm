"""Reproducible head-to-head benchmark: Crossfire Wave64 Auditor vs ``rocm-check``.

Runs both ``crossfire audit`` (CDNA target + case target) and ``rocm-check`` against
the exact 48-case labeled ground-truth corpus from ``run_accuracy_benchmark.py``,
measuring per-bucket detection rates and negative-control false-positive rates
without fabrication.

Usage:
    python benchmarks/run_competitor_benchmark.py --rocm-check-bin /path/to/rocm-check
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
BENCH_DIR = REPO_ROOT / "benchmarks"
for p in (SRC_DIR, BENCH_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from run_accuracy_benchmark import CORPUS, BenchmarkCase

from crossfire.analyzers.wave64_auditor import audit_path

# Generic rocm-check file-extension / generic CUDA runtime rules that do not
# diagnose specific Wave64, CDNA, FP8, TMA, PTX, WMMA, or ROCm 7.x hazards.
_GENERIC_ROCM_CHECK_RULES = frozenset({
    "cuda-source-file",
})

# Substantive hazard-specific rocm-check rules (excluding generic .cu file/runtime noise)
_NON_TRIVIAL_ROCM_CHECK_RULES = frozenset({
    "cuda-arch-flags",
    "cuda-nvcc",
    "cuda-only-import",
    "nccl-reference",
    "dep-cudnn",
    "dep-cupy",
    "dep-flash-attn",
    "dep-bitsandbytes",
    "torch-cuda-extension",
})

_BUCKETS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    (
        "wave64_rules",
        "Wave64 hazards (CF-W64-001..007)",
        (
            "CF-W64-001",
            "CF-W64-002",
            "CF-W64-003",
            "CF-W64-004",
            "CF-W64-005",
            "CF-W64-006",
            "CF-W64-007",
        ),
    ),
    ("cdna_textures", "CDNA unsupported textures (CF-CDNA-001)", ("CF-CDNA-001",)),
    ("fp8_precision", "FP8 FN vs FNUZ format mismatch (CF-FP8-001)", ("CF-FP8-001",)),
    ("tma_cp_async", "Hopper TMA / cp.async (CF-ARCH-001)", ("CF-ARCH-001",)),
    ("inline_ptx", "Inline PTX assembly (CF-PTX-001)", ("CF-PTX-001",)),
    ("tensor_wmma", "CUDA WMMA / mma.sync (CF-WMMA-001)", ("CF-WMMA-001",)),
    ("rocm_deprecated", "Deprecated ROCm 7.x macro (CF-ROCM-001)", ("CF-ROCM-001",)),
    ("launch_bounds", "__launch_bounds__ 2nd arg semantics (CF-ATTR-001)", ("CF-ATTR-001",)),
    ("coop_groups", "Sub-warp tiled_partition<32|16> (CF-CG-001)", ("CF-CG-001",)),
    ("libs_and_nvcc", "CUDA libraries & nvcc flags (CF-LIB-001)", ("CF-LIB-001",)),
)


def _run_rocm_check_on_file(
    rocm_check_bin: str,
    case_dir: Path,
) -> tuple[list[dict[str, Any]], float]:
    """Execute ``rocm-check`` on a temporary directory containing one snippet."""
    t0 = time.perf_counter()
    env = dict(os.environ)
    env["NO_COLOR"] = "1"
    proc = subprocess.run(
        [rocm_check_bin, "--format", "json", "--output", "-", "--fail-on", "none", str(case_dir)],
        capture_output=True,
        text=True,
        env=env,
        check=False,
        timeout=30,
    )
    elapsed = time.perf_counter() - t0
    if proc.returncode not in (0, 1):
        raise RuntimeError(
            f"rocm-check exited {proc.returncode}: stderr={proc.stderr!r}"
        )
    payload = json.loads(proc.stdout)
    return payload.get("findings", []), elapsed


def _rocm_check_detected_hazard(
    case: BenchmarkCase,
    rc_rule_ids: set[str],
) -> bool:
    """True when rocm-check detected a relevant non-file-extension hazard for positive cases."""
    expected = set(case.expected_rules)
    # Remove file-extension only rule (`cuda-source-file`)
    substantive = rc_rule_ids - _GENERIC_ROCM_CHECK_RULES
    if not substantive:
        return False
    # For library / nvcc cases, count if rocm-check flagged arch/nvcc/nccl/cudnn/cuda-include
    if expected & {"CF-LIB-001"}:
        return bool(substantive & {"cuda-include", "cuda-arch-flags", "cuda-nvcc", "nccl-reference", "dep-cudnn"})
    # For CDNA/FP8/Wave64/TMA/PTX/WMMA/CG/ROCm7 rules, `cuda-include` or `cuda-runtime-api`
    # alone does not catch the hazard unless a domain-specific rule fired.
    return bool(substantive & _NON_TRIVIAL_ROCM_CHECK_RULES)


def run_competitor_benchmark(rocm_check_bin: str) -> dict[str, Any]:
    """Benchmark Crossfire vs rocm-check across all 48 labeled corpus cases."""
    ver_proc = subprocess.run(
        [rocm_check_bin, "--version"],
        capture_output=True,
        text=True,
        check=True,
        timeout=10,
    )
    rocm_check_version = ver_proc.stdout.strip() or ver_proc.stderr.strip()

    from crossfire import __version__ as crossfire_version

    case_results: list[dict[str, Any]] = []
    crossfire_time_s = 0.0
    rocm_check_time_s = 0.0

    with tempfile.TemporaryDirectory(prefix="crossfire_vs_rocm_check_") as tmp:
        tmp_root = Path(tmp)
        for case in CORPUS:
            case_dir = tmp_root / case.case_id
            case_dir.mkdir(parents=True, exist_ok=True)
            fpath = case_dir / case.filename
            fpath.write_text(case.source, encoding="utf-8")

            # Crossfire using case.target AND uniform --target cdna
            t0 = time.perf_counter()
            cf_target_findings = audit_path(fpath, target=case.target)
            crossfire_time_s += time.perf_counter() - t0
            cf_cdna_findings = (
                cf_target_findings if case.target == "cdna" else audit_path(fpath, target="cdna")
            )

            cf_rules = sorted({f.rule_id for f in cf_target_findings})
            cf_cdna_rules = sorted({f.rule_id for f in cf_cdna_findings})

            # rocm-check
            rc_findings, rc_dt = _run_rocm_check_on_file(rocm_check_bin, case_dir)
            rocm_check_time_s += rc_dt
            rc_rules = sorted({str(item.get("rule_id", "")) for item in rc_findings})
            rc_substantive = sorted(set(rc_rules) - _GENERIC_ROCM_CHECK_RULES)

            expected = set(case.expected_rules)
            cf_hit = expected.issubset(set(cf_rules)) if expected else bool(cf_rules)
            cf_cdna_hit = expected.issubset(set(cf_cdna_rules)) if expected else bool(cf_cdna_rules)
            rc_any_hit = bool(rc_rules)
            rc_substantive_hit = bool(rc_substantive)
            rc_hazard_hit = (
                _rocm_check_detected_hazard(case, set(rc_rules))
                if expected
                else rc_substantive_hit
            )

            case_results.append(
                {
                    "case_id": case.case_id,
                    "category": case.category,
                    "filename": case.filename,
                    "target": case.target,
                    "expected_rules": list(case.expected_rules),
                    "crossfire": {
                        "target_rules": cf_rules,
                        "cdna_rules": cf_cdna_rules,
                        "hit": cf_hit,
                        "cdna_hit": cf_cdna_hit,
                    },
                    "rocm_check": {
                        "all_rules": rc_rules,
                        "substantive_rules": rc_substantive,
                        "finding_count": len(rc_findings),
                        "any_hit": rc_any_hit,
                        "substantive_hit": rc_substantive_hit,
                        "hazard_specific_hit": rc_hazard_hit,
                    },
                }
            )

    pos_cases = [c for c in case_results if c["category"] == "positive"]
    neg_cases = [c for c in case_results if c["category"] == "negative_control"]

    buckets_summary: list[dict[str, Any]] = []
    for key, label, rule_ids in _BUCKETS:
        rule_set = set(rule_ids)
        matching = [c for c in pos_cases if set(c["expected_rules"]) & rule_set]
        n = len(matching)
        cf_tp = sum(1 for c in matching if set(c["expected_rules"]).issubset(set(c["crossfire"]["cdna_rules"])))
        rc_any_tp = sum(1 for c in matching if c["rocm_check"]["any_hit"])
        rc_sub_tp = sum(1 for c in matching if c["rocm_check"]["substantive_hit"])
        rc_spec_tp = sum(1 for c in matching if c["rocm_check"]["hazard_specific_hit"])
        buckets_summary.append(
            {
                "bucket": key,
                "label": label,
                "cases": n,
                "crossfire_cdna_detected": cf_tp,
                "crossfire_cdna_rate": round(cf_tp / n, 4) if n else 0.0,
                "rocm_check_any_detected": rc_any_tp,
                "rocm_check_substantive_detected": rc_sub_tp,
                "rocm_check_hazard_specific_detected": rc_spec_tp,
                "rocm_check_hazard_specific_rate": round(rc_spec_tp / n, 4) if n else 0.0,
            }
        )

    neg_cdna_eligible = [c for c in neg_cases if c["target"] == "cdna"]
    cf_target_fp = sum(1 for c in neg_cases if c["crossfire"]["hit"])
    cf_cdna_eligible_fp = sum(1 for c in neg_cdna_eligible if c["crossfire"]["cdna_hit"])
    rc_neg_any_fp = sum(1 for c in neg_cases if c["rocm_check"]["any_hit"])
    rc_neg_sub_fp = sum(1 for c in neg_cases if c["rocm_check"]["substantive_hit"])

    pos_cf_cdna_tp = sum(1 for c in pos_cases if c["crossfire"]["cdna_hit"])
    pos_cf_target_tp = sum(1 for c in pos_cases if c["crossfire"]["hit"])
    pos_rc_any_tp = sum(1 for c in pos_cases if c["rocm_check"]["any_hit"])
    pos_rc_sub_tp = sum(1 for c in pos_cases if c["rocm_check"]["substantive_hit"])
    pos_rc_spec_tp = sum(1 for c in pos_cases if c["rocm_check"]["hazard_specific_hit"])

    return {
        "generated_at": datetime.now(UTC).isoformat(),
        "corpus_size": len(case_results),
        "positive_cases": len(pos_cases),
        "negative_control_cases": len(neg_cases),
        "tools": {
            "crossfire": {
                "version": crossfire_version,
                "scan_time_seconds": round(crossfire_time_s, 4),
            },
            "rocm_check": {
                "version": rocm_check_version,
                "scan_time_seconds": round(rocm_check_time_s, 4),
            },
        },
        "overall": {
            "crossfire_case_target": {
                "positive_detected": pos_cf_target_tp,
                "positive_recall": round(pos_cf_target_tp / len(pos_cases), 4),
                "negative_fp": cf_target_fp,
                "negative_fpr": round(cf_target_fp / len(neg_cases), 4),
            },
            "crossfire_cdna": {
                "positive_detected": pos_cf_cdna_tp,
                "positive_recall": round(pos_cf_cdna_tp / len(pos_cases), 4),
                "cdna_negative_controls_count": len(neg_cdna_eligible),
                "cdna_negative_fp": cf_cdna_eligible_fp,
                "cdna_negative_fpr": round(cf_cdna_eligible_fp / len(neg_cdna_eligible), 4),
            },
            "rocm_check": {
                "positive_any_finding": pos_rc_any_tp,
                "positive_any_rate": round(pos_rc_any_tp / len(pos_cases), 4),
                "positive_substantive_finding": pos_rc_sub_tp,
                "positive_substantive_rate": round(pos_rc_sub_tp / len(pos_cases), 4),
                "positive_hazard_specific": pos_rc_spec_tp,
                "positive_hazard_specific_rate": round(pos_rc_spec_tp / len(pos_cases), 4),
                "negative_any_fp": rc_neg_any_fp,
                "negative_any_fpr": round(rc_neg_any_fp / len(neg_cases), 4),
                "negative_substantive_fp": rc_neg_sub_fp,
                "negative_substantive_fpr": round(rc_neg_sub_fp / len(neg_cases), 4),
            },
        },
        "buckets": buckets_summary,
        "cases": case_results,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark Crossfire vs rocm-check.")
    parser.add_argument(
        "--rocm-check-bin",
        default=shutil.which("rocm-check") or "/tmp/rocm-check-venv/bin/rocm-check",
        help="Path to rocm-check executable",
    )
    parser.add_argument(
        "--output",
        default=str(REPO_ROOT / "benchmarks" / "competitor_comparison.json"),
        help="Output JSON path",
    )
    args = parser.parse_args(argv)

    rocm_bin = Path(args.rocm_check_bin)
    if not rocm_bin.is_file():
        sys.stderr.write(f"Error: rocm-check binary not found at {rocm_bin}\n")
        return 2

    results = run_competitor_benchmark(str(rocm_bin))
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    ov = results["overall"]
    print(
        f"Corpus: {results['corpus_size']} ({results['positive_cases']} pos, "
        f"{results['negative_control_cases']} neg)"
    )
    print(
        f"Crossfire (--target cdna): pos={ov['crossfire_cdna']['positive_detected']}/{results['positive_cases']} "
        f"({ov['crossfire_cdna']['positive_recall']:.1%}), "
        f"neg_fp={ov['crossfire_cdna']['cdna_negative_fp']}/{ov['crossfire_cdna']['cdna_negative_controls_count']} | "
        f"case-target neg_fp={ov['crossfire_case_target']['negative_fp']}/{results['negative_control_cases']} | "
        f"time={results['tools']['crossfire']['scan_time_seconds']:.3f}s"
    )
    print(
        f"rocm-check ({results['tools']['rocm_check']['version']}): "
        f"hazard_specific={ov['rocm_check']['positive_hazard_specific']}/{results['positive_cases']} "
        f"({ov['rocm_check']['positive_hazard_specific_rate']:.1%}), "
        f"substantive={ov['rocm_check']['positive_substantive_finding']}/{results['positive_cases']}, "
        f"any={ov['rocm_check']['positive_any_finding']}/{results['positive_cases']}, "
        f"neg_fp(any)={ov['rocm_check']['negative_any_fp']}/{results['negative_control_cases']}, "
        f"neg_fp(substantive)={ov['rocm_check']['negative_substantive_fp']}/{results['negative_control_cases']} | "
        f"time={results['tools']['rocm_check']['scan_time_seconds']:.3f}s"
    )
    for b in results["buckets"]:
        print(
            f"  - {b['label']}: Crossfire={b['crossfire_cdna_detected']}/{b['cases']} | "
            f"rocm-check hazard_specific={b['rocm_check_hazard_specific_detected']}/{b['cases']} "
            f"(any={b['rocm_check_any_detected']}/{b['cases']})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
