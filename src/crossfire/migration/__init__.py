"""Migration engine — repository-level CUDA→ROCm migration."""
from crossfire.migration.build_migrator import (
    BuildMigrationResult,
    BuildPatch,
    generate_build_patches,
    migrate_cmake,
    migrate_setup_py,
)
from crossfire.migration.hipify_adapter import (
    hipify_available,
    hipify_file,
    regex_hipify,
)
from crossfire.migration.planner import (
    BLOCKED_LIBRARIES,
    BLOCKED_PATTERNS,
    SUPPORTED_LIBRARIES,
    SUPPORTED_PATTERNS,
    generate_patch_bundle,
    generate_unified_diff,
    inventory_repository,
    plan_migration,
    resolve_dependency_dag,
)

__all__ = [
    "BLOCKED_LIBRARIES",
    "BLOCKED_PATTERNS",
    "SUPPORTED_LIBRARIES",
    "SUPPORTED_PATTERNS",
    "BuildMigrationResult",
    "BuildPatch",
    "generate_build_patches",
    "generate_patch_bundle",
    "generate_unified_diff",
    "hipify_available",
    "hipify_file",
    "inventory_repository",
    "migrate_cmake",
    "migrate_setup_py",
    "plan_migration",
    "regex_hipify",
    "resolve_dependency_dag",
]
