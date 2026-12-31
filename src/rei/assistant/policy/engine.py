"""Pure deterministic policy engine."""

from __future__ import annotations

from typing import Any

from ..config.schema import PolicyConfig
from ..core.clock import Clock
from ..core.network import NetworkMode
from ..core.session import RateState
from ..memory.secrets import SecretDetector
from .confirmations import ConfirmationManager, canonical_json, canonical_plan_hash
from .scope import ScopeError, check_domain, resolve_scoped_path
from .taint import Provenance, escalate, is_tainted
from .tiers import Decision, PolicyAction, PolicyRequest, RiskTier


class PolicyEngine:
    """Decides allow/confirm/deny from validated inputs only."""

    def __init__(
        self,
        config: PolicyConfig,
        clock: Clock,
        *,
        network_mode: NetworkMode = NetworkMode.OFFLINE,
    ) -> None:
        self.config = config
        self.clock = clock
        self.network_mode = NetworkMode(network_mode)
        self._detector = SecretDetector()

    def _preview(
        self,
        request: PolicyRequest,
        tier: RiskTier,
        *,
        network: bool,
        tainted: bool,
        provenance: frozenset[Provenance],
    ) -> str:
        redacted_args = self._detector.redact_value(dict(request.args))
        payload: dict[str, Any] = {
            "tool": request.tool.name,
            "tier": tier.name,
            "args": redacted_args,
            "scope_paths": list(request.scope_paths),
            "domain": request.domain,
            "network": network,
            "tainted": tainted,
            "provenance": sorted(str(item.value) for item in provenance),
        }
        text = canonical_json(payload)
        if len(text) > 2000:
            text = text[:1997] + "..."
        return text

    def decide(
        self,
        request: PolicyRequest,
        *,
        rate_state: RateState | None = None,
        confirmations: ConfirmationManager | None = None,
    ) -> Decision:
        del confirmations  # confirmations are created/consumed by callers
        spec = request.tool
        enabled = (
            self.config.allowed_capabilities
            if request.enabled_capabilities is None
            else frozenset(request.enabled_capabilities)
        )
        provenance = frozenset(request.provenance)
        tainted = is_tainted(provenance)
        network = bool(spec.network)
        missing = tuple(
            sorted(set(spec.required_capabilities) - set(enabled))
        )
        if network and "network" not in enabled and "network" not in missing:
            missing = tuple(sorted((*missing, "network")))
        if network and self.network_mode is NetworkMode.OFFLINE:
            reason = "offline network mode forbids network-capable tools"
            base_tier = RiskTier(spec.risk_tier)
            return Decision(
                action=PolicyAction.DENY,
                effective_tier=base_tier,
                preview=self._preview(
                    request,
                    base_tier,
                    network=True,
                    tainted=tainted,
                    provenance=provenance,
                ),
                reason=reason,
                network=True,
                tainted=tainted,
                missing_capabilities=missing,
                tool_name=spec.name,
            )
        if missing:
            reason = "missing capability: " + ", ".join(missing)
            base_tier = RiskTier(spec.risk_tier)
            return Decision(
                action=PolicyAction.DENY,
                effective_tier=base_tier,
                preview=self._preview(
                    request,
                    base_tier,
                    network=network,
                    tainted=tainted,
                    provenance=provenance,
                ),
                reason=reason,
                network=network,
                tainted=tainted,
                missing_capabilities=missing,
                tool_name=spec.name,
            )

        now = self.clock.now()
        if rate_state is not None:
            recent = sum(
                1
                for timestamp in rate_state.minute_timestamps
                if timestamp > now - 60.0
            )
            if recent >= self.config.max_requests_per_minute:
                return self._deny(
                    request,
                    "per-minute tool call limit reached",
                    network=network,
                    tainted=tainted,
                    provenance=provenance,
                )
            if rate_state.turn_calls >= self.config.max_tool_calls_per_turn:
                return self._deny(
                    request,
                    "per-turn tool call limit reached",
                    network=network,
                    tainted=tainted,
                    provenance=provenance,
                )
        if spec.scope_kind == "paths":
            if not request.scope_paths:
                return self._deny(
                    request,
                    "path scope required but no paths supplied",
                    network=network,
                    tainted=tainted,
                    provenance=provenance,
                )
            try:
                for path in request.scope_paths:
                    resolve_scoped_path(
                        path,
                        self.config.workspace_roots,
                        self.config.deny_paths,
                    )
            except ScopeError as exc:
                return self._deny(
                    request,
                    str(exc),
                    network=network,
                    tainted=tainted,
                    provenance=provenance,
                )
        elif spec.scope_kind == "domains":
            if not check_domain(request.domain, self.config.allowed_domains):
                return self._deny(
                    request,
                    f"domain {request.domain!r} is not allow-listed",
                    network=network,
                    tainted=tainted,
                    provenance=provenance,
                )
        elif spec.scope_kind != "none":
            return self._deny(
                request,
                f"unknown scope kind {spec.scope_kind!r}",
                network=network,
                tainted=tainted,
                provenance=provenance,
            )

        base_tier = RiskTier(spec.risk_tier)
        tier = base_tier
        reasons: list[str] = []
        if network and tier < RiskTier.T2:
            tier = RiskTier.T2
            reasons.append("network-capable tool raised to T2")
        if tainted:
            tier = escalate(tier, provenance)
            reasons.append("untrusted provenance escalated tier")

        plan_hash = canonical_plan_hash(
            spec.name,
            request.args,
            scope_paths=request.scope_paths,
            domain=request.domain,
            steps=(request.trace_id,) if request.trace_id else (),
        )
        preview = self._preview(
            request,
            tier,
            network=network,
            tainted=tainted,
            provenance=provenance,
        )
        if tier <= RiskTier.T1:
            return Decision(
                action=PolicyAction.ALLOW,
                effective_tier=tier,
                preview=preview,
                reason="; ".join(reasons) or "auto-allowed by tier",
                requires_channel=None,
                plan_hash=plan_hash,
                network=network,
                tainted=tainted,
                tool_name=spec.name,
            )
        if tier is RiskTier.T2:
            channel = "trusted"
            if (
                spec.name in self.config.voice_confirmation_tools
                and not tainted
                and not network
            ):
                channel = "trusted_or_voice"
            return Decision(
                action=PolicyAction.CONFIRM,
                effective_tier=tier,
                preview=preview,
                reason="; ".join(reasons) or "confirmation required for T2",
                requires_channel=channel,
                plan_hash=plan_hash,
                network=network,
                tainted=tainted,
                tool_name=spec.name,
            )
        if not self.config.allow_t3:
            return Decision(
                action=PolicyAction.DENY,
                effective_tier=tier,
                preview=preview,
                reason="; ".join((*reasons, "tier 3 actions are disabled")),
                requires_channel=None,
                plan_hash=plan_hash,
                network=network,
                tainted=tainted,
                tool_name=spec.name,
            )
        return Decision(
            action=PolicyAction.CONFIRM,
            effective_tier=tier,
            preview=preview,
            reason="; ".join(reasons) or "trusted confirmation required for T3",
            requires_channel="trusted_fresh",
            plan_hash=plan_hash,
            network=network,
            tainted=tainted,
            tool_name=spec.name,
        )

    def _deny(
        self,
        request: PolicyRequest,
        reason: str,
        *,
        network: bool,
        tainted: bool,
        provenance: frozenset[Provenance],
    ) -> Decision:
        tier = RiskTier(request.tool.risk_tier)
        return Decision(
            action=PolicyAction.DENY,
            effective_tier=tier,
            preview=self._preview(
                request,
                tier,
                network=network,
                tainted=tainted,
                provenance=provenance,
            ),
            reason=reason,
            network=network,
            tainted=tainted,
            tool_name=request.tool.name,
        )
