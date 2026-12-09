"""Migration engine — repository-level CUDA→ROCm migration."""
from app.migration.hipify_adapter import hipify_available, hipify_file, regex_hipify
from app.migration.planner import (
    BLOCKED_LIBRARIES,
    BLOCKED_PATTERNS,
    SUPPORTED_LIBRARIES,
    SUPPORTED_PATTERNS,
    generate_patch_bundle,
    generate_unified_diff,
    inventory_repository,
    plan_migration,
)

__all__ = [
    "BLOCKED_LIBRARIES",
    "BLOCKED_PATTERNS",
    "SUPPORTED_LIBRARIES",
    "SUPPORTED_PATTERNS",
    "generate_patch_bundle",
    "generate_unified_diff",
    "hipify_available",
    "hipify_file",
    "inventory_repository",
    "plan_migration",
    "regex_hipify",
]
