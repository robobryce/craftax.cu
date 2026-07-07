"""Build-time policy checks for benchmark submission sources."""

from pathlib import Path
import re


ACTIVE_SUBMISSION_SOURCES = (
    "craftax_ext.cu",
    "craftax.cu",
    "craftax.cuh",
    "bench.py",
    "setup.py",
)

# Submission-controlled persistent-L2 state survives across benchmark calls and
# invalidates cold/fair timing. Cache setup and scrubbing belong to the evaluator.
PERSISTING_L2_CONTROLS = (
    "cudaAccessPropertyPersisting",
    "cudaDevAttrMaxPersistingL2CacheSize",
    "cudaKernelNodeAttributeAccessPolicyWindow",
    "cudaLimitPersistingL2CacheSize",
    "cudaStreamAttributeAccessPolicyWindow",
    "persistingL2CacheMaxSize",
    "CU_ACCESS_PROPERTY_PERSISTING",
    "CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE",
    "CU_KERNEL_NODE_ATTRIBUTE_ACCESS_POLICY_WINDOW",
    "CU_LIMIT_PERSISTING_L2_CACHE_SIZE",
    "CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW",
)

_CUDA_COMMENT_OR_LITERAL = re.compile(
    r"//[^\n]*|/\*.*?\*/|\"(?:\\.|[^\"\\])*\"|'(?:\\.|[^'\\])*'",
    re.DOTALL,
)


def _cuda_code_only(source: str) -> str:
    """Drop CUDA comments and literals while preserving line structure."""

    def replace(match: re.Match[str]) -> str:
        return "\n" * match.group(0).count("\n")

    return _CUDA_COMMENT_OR_LITERAL.sub(replace, source)


def find_persisting_l2_controls(
    root: Path | str | None = None,
) -> dict[str, tuple[str, ...]]:
    """Return forbidden persistent-L2 controls used by active submission files."""

    source_root = Path(root) if root is not None else Path(__file__).resolve().parent
    violations: dict[str, tuple[str, ...]] = {}
    for relative_path in ACTIVE_SUBMISSION_SOURCES:
        path = source_root / relative_path
        if not path.is_file():
            continue
        source = path.read_text(encoding="utf-8")
        searchable = (
            _cuda_code_only(source) if path.suffix in {".cu", ".cuh"} else source
        )
        matches = tuple(
            token for token in PERSISTING_L2_CONTROLS if token in searchable
        )
        if matches:
            violations[relative_path] = matches
    return violations


def enforce_submission_policy(root: Path | str | None = None) -> None:
    """Reject active submission code that controls persistent L2 residency."""

    violations = find_persisting_l2_controls(root)
    if not violations:
        return
    details = "; ".join(
        f"{path}: {', '.join(tokens)}" for path, tokens in sorted(violations.items())
    )
    raise RuntimeError(
        "Persistent-L2 controls are forbidden in benchmark submission code; "
        f"cache policy is evaluator-owned ({details})"
    )
