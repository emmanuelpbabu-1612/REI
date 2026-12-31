"""Deterministic policy engine, confirmations, scope and taint."""

from .confirmations import (
    ConfirmationError,
    ConfirmationManager,
    ConfirmationResolution,
    PendingConfirmation,
    canonical_plan_hash,
)
from .engine import PolicyEngine
from .scope import (
    DeniedPath,
    PathEscape,
    ScopeError,
    check_domain,
    check_scope,
    resolve_scoped_path,
)
from .taint import (
    UNTRUSTED,
    Provenance,
    TaintSet,
    derive_argument_taint,
    escalate,
    is_tainted,
    merge_taint,
)
from .tiers import Decision, PolicyAction, PolicyRequest, RiskTier

__all__ = [
    "UNTRUSTED",
    "ConfirmationError",
    "ConfirmationManager",
    "ConfirmationResolution",
    "Decision",
    "DeniedPath",
    "PathEscape",
    "PendingConfirmation",
    "PolicyAction",
    "PolicyEngine",
    "PolicyRequest",
    "Provenance",
    "RiskTier",
    "ScopeError",
    "TaintSet",
    "canonical_plan_hash",
    "check_domain",
    "check_scope",
    "derive_argument_taint",
    "escalate",
    "is_tainted",
    "merge_taint",
    "resolve_scoped_path",
]
