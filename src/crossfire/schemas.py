"""
Pydantic schemas for API request/response models.


Every result carries a VerificationLevel that maps to actual evidence.
No stub or cached result can masquerade as a GPU-validated result.
"""
from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

# ============================================================
# Enums
# ============================================================

class JobStatus(str, Enum):
    QUEUED = "queued"
    ANALYZING = "analyzing"
    TRANSLATING = "translating"
    COMPILING = "compiling"
    RUNNING = "running"
    DIFFING = "diffing"
    DEBUGGING = "debugging"
    DONE = "done"
    FAILED = "failed"
    BLOCKED = "blocked"  # unsupported input, cannot proceed


class VerificationLevel(str, Enum):
    """
    What evidence backs this result? Monotonically increasing strength.

    The UI MUST NOT show "Validated" unless the level is at least
    DIFFERENTIALLY_VERIFIED. The API always returns the exact level.
    """
    ANALYZED = "analyzed"                        # static analysis only
    TRANSLATED = "translated"                    # code produced, not compiled
    COMPILED = "compiled"                        # hipcc success, not run
    EXECUTED = "executed"                        # ran on AMD GPU, no baseline
    TEST_VERIFIED = "test_verified"              # ran + matched analytical baseline
    DIFFERENTIALLY_VERIFIED = "differentially_verified"  # ran + matched live CUDA reference
    BENCHMARKED = "benchmarked"                  # differentially verified + perf measured
    BLOCKED = "blocked"                          # unsupported input


class ModelChoice(str, Enum):
    LOCAL = "local"      # Gemma 4 12B via vLLM on MI300X
    REMOTE = "remote"    # Gemma 27B via Fireworks


class TranslationPattern(str, Enum):
    """CUDA patterns identified by the static analyzer."""
    KERNEL = "kernel"
    CUBLAS = "cuBLAS"
    CUDNN = "cuDNN"
    THRUST = "Thrust"
    TRITON = "Triton"
    WARP_SHUFFLE = "warp_shuffle"
    SHARED_MEMORY = "shared_memory"
    PYTORCH_EXTENSION = "pytorch_extension"
    STREAMS = "streams"
    EVENTS = "events"


class MigrationStrategy(str, Enum):
    """How a file was migrated."""
    MECHANICAL = "mechanical"        # hipify-clang succeeded, no LLM needed
    AGENT_REPAIRED = "agent_repaired"  # hipify + LLM repair loop
    LLM_ONLY = "llm_only"            # no hipify (e.g., .cu without CUDA headers)
    BLOCKED = "blocked"              # unsupported construct


# ============================================================
# Request Models
# ============================================================

# Filename whitelist — prevents command injection and path traversal.
# Matches the safest subset: letters, digits, underscore, hyphen, dot.
_SAFE_FILENAME_RE = r"^[A-Za-z0-9_\-\.]+$"


class TranslateRequest(BaseModel):
    """Request to translate a single CUDA file."""
    cuda_source: str = Field(..., description="CUDA source code", min_length=1, max_length=200_000)
    filename: str = Field(default="input.cu", description="Original filename")
    force_remote: bool = Field(default=False, description="Force remote model usage")
    max_iterations: int | None = Field(default=None, ge=1, le=10)

    @field_validator("filename")
    @classmethod
    def validate_filename(cls, v: str) -> str:
        import re
        if not re.match(_SAFE_FILENAME_RE, v):
            raise ValueError(
                "filename must contain only letters, digits, underscores, hyphens, and dots"
            )
        # Reject path traversal attempts explicitly
        if ".." in v or "/" in v or "\\" in v:
            raise ValueError("filename must not contain path separators or traversal sequences")
        return v


class TranslateRepoRequest(BaseModel):
    """Request to translate an entire GitHub repo."""
    repo_url: str = Field(..., description="GitHub repo URL or user/repo")
    file_pattern: str = Field(default="**/*.cu", description="Glob pattern for CUDA files")


# ============================================================
# Job Budget
# ============================================================

class JobBudget(BaseModel):
    """
    Hard limits enforced before every node. The agent loop CANNOT exceed these.

    Default values are calibrated for single-file translation on MI300X.
    Repository migrations should override with higher limits.
    """
    max_attempts: int = Field(default=5, ge=1, le=20,
                              description="Max translation attempts (iterations)")
    max_model_calls: int = Field(default=12, ge=1, le=50,
                                 description="Max LLM API calls across all iterations")
    max_wall_time_seconds: int = Field(default=1800, ge=30, le=7200,
                                       description="Max wall-clock time per job")
    max_generated_tokens: int = Field(default=50_000, ge=1000, le=500_000,
                                      description="Max total tokens generated by LLM")
    max_compile_seconds: int = Field(default=300, ge=10, le=1800,
                                     description="Max single compile timeout")
    max_run_seconds: int = Field(default=120, ge=5, le=600,
                                 description="Max single binary execution timeout")
    max_cost_usd: Decimal = Field(default=Decimal("5.00"), ge=Decimal(0),
                                  description="Max USD spend on remote model calls")

    def assert_available(self, action: str = "", usage: dict[str, Any] | None = None) -> None:
        """
        Raise BudgetExceeded if the requested action would exceed limits.
        Call BEFORE every node.
        """
        from crossfire.exceptions import BudgetExceeded
        if usage is None:
            usage = {}
        attempts = usage.get("attempts") or 0
        model_calls = usage.get("model_calls") or 0
        tokens = (
            usage.get("tokens")
            if usage.get("tokens") is not None
            else (usage.get("generated_tokens") or 0)
        )
        cost_usd = Decimal(str(usage.get("cost_usd") if usage.get("cost_usd") is not None else "0"))
        wall_time = usage.get("wall_time_seconds") or 0

        if attempts >= self.max_attempts:
            raise BudgetExceeded(
                f"max_attempts ({self.max_attempts}) reached",
                details={"action": action, "attempts": attempts, "limit": self.max_attempts},
            )
        if model_calls >= self.max_model_calls:
            raise BudgetExceeded(
                f"max_model_calls ({self.max_model_calls}) reached",
                details={"action": action, "model_calls": model_calls, "limit": self.max_model_calls},
            )
        if tokens >= self.max_generated_tokens:
            raise BudgetExceeded(
                f"max_generated_tokens ({self.max_generated_tokens}) reached",
                details={"action": action, "generated_tokens": tokens, "limit": self.max_generated_tokens},
            )
        if (self.max_cost_usd == 0 and cost_usd > 0) or (
            self.max_cost_usd > 0 and cost_usd >= self.max_cost_usd
        ):
            raise BudgetExceeded(
                f"max_cost_usd ({self.max_cost_usd}) reached",
                details={"action": action, "cost_usd": str(cost_usd), "limit": str(self.max_cost_usd)},
            )
        if wall_time >= self.max_wall_time_seconds:
            raise BudgetExceeded(
                f"max_wall_time_seconds ({self.max_wall_time_seconds}) reached",
                details={"action": action, "wall_time_seconds": wall_time, "limit": self.max_wall_time_seconds},
            )


# ============================================================
# Response Models
# ============================================================

class AnalysisResult(BaseModel):
    """Output of the static analyzer."""
    patterns: list[TranslationPattern] = Field(default_factory=list)
    difficulty_score: float = Field(..., ge=0.0, le=1.0)
    kernel_count: int = 0
    has_shared_memory: bool = False
    has_warp_primitives: bool = False
    library_calls: list[str] = Field(default_factory=list)
    file_dependencies: list[str] = Field(default_factory=list)
    notes: str = ""


class CompilerDiagnostic(BaseModel):
    """Structured compiler diagnostic parsed from hipcc output."""
    file: str | None = None
    line: int | None = None
    column: int | None = None
    severity: Literal["error", "warning", "note"]
    message: str
    code_snippet: str | None = None


class CompileResult(BaseModel):
    success: bool
    errors: str | None = None
    warnings: str | None = None
    diagnostics: list[CompilerDiagnostic] = Field(default_factory=list)
    binary_path: str | None = None
    compile_time_ms: int | None = None
    compiler_version: str | None = None  # hipcc version string
    compiler_flags: list[str] = Field(default_factory=list)


class RunResult(BaseModel):
    success: bool
    outputs: dict[str, Any] | None = None
    stderr: str | None = None
    runtime_ms: int | None = None
    gpu_memory_used_mb: int | None = None
    exit_code: int | None = None


class DiffResult(BaseModel):
    success: bool
    max_abs_error: float | None = None
    mse: float | None = None
    threshold: float = 1e-5
    mismatched_keys: list[str] = Field(default_factory=list)
    baseline_source: str = "analytical"  # "analytical" | "cuda_live" | "signed_artifact"


class IterationRecord(BaseModel):
    """One iteration of the agent loop."""
    iteration: int
    model_used: ModelChoice
    compile_success: bool
    run_success: bool
    diff_success: bool
    tokens_used: int
    cost_usd: float
    latency_ms: int
    error_feedback: str | None = None
    strategy: MigrationStrategy = MigrationStrategy.LLM_ONLY


class GPUAttestation(BaseModel):
    """
    Hardware and toolchain evidence captured at compile time.
    Captured at compile + run time, stored with every result.
    """
    gpu_model: str = ""
    architecture: str = ""
    rocm_version: str = ""
    hipcc_version: str = ""
    driver_version: str = ""
    compiler_flags: list[str] = Field(default_factory=list)
    captured_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    stub_mode: bool = False  # True = no real GPU, demo mode only


class GPUMetrics(BaseModel):
    """GPU metrics captured during translation run."""
    gpu_name: str = ""
    gpu_arch: str = ""
    vram_total_mb: int = 0
    vram_used_mb: int = 0
    vram_free_mb: int = 0
    gpu_utilization_pct: float = 0.0
    temperature_c: float = 0.0
    power_draw_w: float = 0.0
    captured_at: str = ""
    stub_mode: bool = False


class BenchmarkResult(BaseModel):
    """Benchmark results from repeated runs."""
    cuda_median_ms: float | None = None
    cuda_p90_ms: float | None = None
    cuda_p95_ms: float | None = None
    rocm_median_ms: float | None = None
    rocm_p90_ms: float | None = None
    rocm_p95_ms: float | None = None
    relative_performance: float | None = None  # cuda_median / rocm_median
    repetitions: int = 0
    warmup_runs: int = 0
    notes: str = ""


class MigrationPlan(BaseModel):
    """Plan returned before any code is modified."""
    total_files: int = 0
    cuda_translation_units: int = 0
    libraries: list[str] = Field(default_factory=list)
    risk_items: list[dict[str, Any]] = Field(default_factory=list)
    strategy_counts: dict[str, int] = Field(default_factory=dict)
    supported: bool = True
    block_reason: str | None = None


class TranslationResult(BaseModel):
    """Final result of a translation job."""
    job_id: str
    status: JobStatus
    verification_level: VerificationLevel = VerificationLevel.ANALYZED
    cuda_source: str
    translated_code: str | None = None
    iterations: list[IterationRecord] = Field(default_factory=list)
    total_tokens: int = 0
    total_cost_usd: float = 0.0
    total_latency_ms: int = 0
    analysis: AnalysisResult | None = None
    diff: DiffResult | None = None
    gpu_metrics: GPUMetrics | None = None
    gpu_attestation: GPUAttestation | None = None
    benchmark: BenchmarkResult | None = None
    migration_plan: MigrationPlan | None = None
    migration_strategy: MigrationStrategy = MigrationStrategy.LLM_ONLY
    cache_hit: bool = False
    stub_mode: bool = False  # True if any part used stub fallback
    budget: JobBudget | None = None
    static_advisories: list[dict[str, Any]] = Field(default_factory=list)
    error: str | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    completed_at: datetime | None = None


class JobStatusResponse(BaseModel):
    """Polled job status."""
    job_id: str
    status: JobStatus
    verification_level: VerificationLevel = VerificationLevel.ANALYZED
    progress: float = Field(..., ge=0.0, le=1.0, description="0-1 progress indicator")
    current_state: str
    iteration: int = 0
    message: str | None = None
    stub_mode: bool = False


class JobStatsResponse(BaseModel):
    """Response schema for GET /api/jobs/stats."""
    total_jobs: int = 0
    by_status: dict[str, int] = Field(default_factory=dict)
    by_verification_level: dict[str, int] = Field(default_factory=dict)
    storage: str = "memory"
    median_max_error: float | None = None
    median_latency_ms: float | None = None


class HealthResponse(BaseModel):
    """Health check response."""
    status: str = "ok"
    version: str
    amd_gpu_available: bool
    vllm_available: bool
    fireworks_configured: bool
    chroma_available: bool
    sandbox_available: bool
    hipify_available: bool
    uptime_seconds: float


# ============================================================
# WebSocket Messages
# ============================================================

class WSMessage(BaseModel):
    """WebSocket message envelope."""
    type: str  # "status", "log", "result", "error"
    job_id: str
    data: dict[str, Any]
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))


# ============================================================
# Wave64 Audit & JSON Schema Export Models
# ============================================================

class AuditFindingSchema(BaseModel):
    """Pydantic schema matching ``crossfire audit --format json`` finding items."""
    rule_id: str = Field(..., description="Rule identifier (e.g. CF-W64-001)")
    severity: Literal["error", "warning", "info"] = Field(..., description="Finding severity")
    file: str = Field(..., description="Source file path")
    line: int = Field(..., ge=1, description="1-based line number")
    column: int = Field(..., ge=1, description="1-based column number")
    snippet: str = Field(..., description="Source line snippet")
    message: str = Field(..., description="Human-readable diagnostic message")
    suggestion: str = Field(..., description="Recommended remediation")


class AuditSummarySchema(BaseModel):
    """Aggregate finding counts in a ``crossfire audit --format json`` report."""
    total: int = Field(..., ge=0)
    errors: int = Field(..., ge=0)
    warnings: int = Field(..., ge=0)
    info: int = Field(..., ge=0)


class AuditReportSchema(BaseModel):
    """Top-level payload emitted by ``crossfire audit --format json``."""
    findings: list[AuditFindingSchema] = Field(default_factory=list)
    summary: AuditSummarySchema


JSON_SCHEMA_DRAFT = "https://json-schema.org/draft/2020-12/schema"

EXPORTABLE_SCHEMAS: dict[str, type[BaseModel]] = {
    "audit-finding": AuditFindingSchema,
    "audit-report": AuditReportSchema,
    "migration-plan": MigrationPlan,
    "translation-result": TranslationResult,
}


def export_json_schema(name: str | None = None) -> dict[str, Any]:
    """Export JSON Schema (Draft 2020-12) for one or all public Crossfire models."""
    if name is None or name == "all":
        return {
            "$schema": JSON_SCHEMA_DRAFT,
            "title": "Crossfire Public JSON Schemas",
            "schemas": {
                key: model.model_json_schema()
                for key, model in EXPORTABLE_SCHEMAS.items()
            },
        }
    model = EXPORTABLE_SCHEMAS.get(name)
    if model is None:
        valid = ", ".join(sorted(EXPORTABLE_SCHEMAS))
        raise ValueError(f"Unknown schema '{name}'. Choose from: all, {valid}")
    schema = model.model_json_schema()
    return {"$schema": JSON_SCHEMA_DRAFT, **schema}
