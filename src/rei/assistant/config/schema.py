"""Typed configuration schema for the assistant."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from ..core.network import NetworkMode


class ConfigError(ValueError):
    """Raised when configuration is invalid."""


DEFAULT_DENY_PATHS: tuple[str, ...] = (
    ".ssh",
    ".gnupg",
    ".aws",
    ".kube",
    ".docker/config.json",
    ".netrc",
    ".git-credentials",
    ".env",
    ".env.local",
    "id_rsa",
    "id_ed25519",
    "authorized_keys",
    "known_hosts",
    "passwords",
    "password-store",
    "login data",
    "cookies",
    "key4.db",
    "logins.json",
    ".mozilla",
    ".config/google-chrome",
    ".config/chromium",
    "token.json",
    "credentials.json",
)


@dataclass(frozen=True)
class PolicyConfig:
    workspace_roots: tuple[Path, ...] = ()
    allowed_capabilities: frozenset[str] = field(
        default_factory=lambda: frozenset(
            {"fake", "read", "workspace", "network"}
        )
    )
    deny_paths: tuple[str, ...] = DEFAULT_DENY_PATHS
    max_requests_per_minute: int = 30
    max_tool_calls_per_turn: int = 8
    max_plan_steps: int = 8
    confirmation_ttl_s: float = 60.0
    allow_t3: bool = False
    allowed_domains: tuple[str, ...] = ()
    voice_confirmation_tools: frozenset[str] = field(default_factory=frozenset)

    def validate(self) -> None:
        if self.max_requests_per_minute <= 0:
            raise ConfigError("policy.max_requests_per_minute must be positive")
        if self.max_tool_calls_per_turn < 0:
            raise ConfigError("policy.max_tool_calls_per_turn must be >= 0")
        if self.max_plan_steps <= 0:
            raise ConfigError("policy.max_plan_steps must be positive")
        if self.confirmation_ttl_s <= 0:
            raise ConfigError("policy.confirmation_ttl_s must be positive")
        for root in self.workspace_roots:
            if not str(root):
                raise ConfigError("policy.workspace_roots entries must not be empty")


@dataclass(frozen=True)
class NetworkConfig:
    mode: NetworkMode = NetworkMode.OFFLINE
    allowed_providers: tuple[str, ...] = ()
    local_providers: tuple[str, ...] = ()

    def validate(self) -> None:
        if not isinstance(self.mode, NetworkMode):
            raise ConfigError("network.mode must be offline|allow_listed_providers|open")
        if self.mode is NetworkMode.OPEN and not self.allowed_providers:
            # Open mode is intentionally explicit; it may have no allow-list.
            return


@dataclass(frozen=True)
class MemoryConfig:
    persist_conversations: bool = False
    max_items: int = 10_000

    def validate(self) -> None:
        if self.max_items <= 0:
            raise ConfigError("memory.max_items must be positive")


@dataclass(frozen=True)
class VoiceConfig:
    enabled: bool = False
    sample_rate: int = 16_000
    frame_ms: int = 20
    input_device: str = ""
    output_device: str = ""
    barge_in: str = "ptt_only"

    def validate(self) -> None:
        if self.sample_rate <= 0:
            raise ConfigError("voice.sample_rate must be positive")
        if self.frame_ms not in (10, 20, 30):
            raise ConfigError("voice.frame_ms must be 10, 20 or 30")
        if self.barge_in not in ("off", "ptt_only", "aec"):
            raise ConfigError("voice.barge_in must be off|ptt_only|aec")


@dataclass(frozen=True)
class LlmConfig:
    provider: str = "fake"
    model: str = "fake"
    endpoint: str = ""
    keep_warm: bool = False

    def validate(self) -> None:
        if not self.provider:
            raise ConfigError("llm.provider must not be empty")


@dataclass(frozen=True)
class LoggingConfig:
    level: str = "INFO"

    def validate(self) -> None:
        if self.level.upper() not in {
            "DEBUG",
            "INFO",
            "WARNING",
            "ERROR",
            "CRITICAL",
        }:
            raise ConfigError("logging.level must be a standard log level")


@dataclass(frozen=True)
class DoctorConfig:
    min_available_ram_mb: int = 1024

    def validate(self) -> None:
        if self.min_available_ram_mb <= 0:
            raise ConfigError("doctor.min_available_ram_mb must be positive")


@dataclass(frozen=True)
class ModelResidencyConfig:
    """Configuration consumed by the future model-residency policy (A3)."""

    idle_unload_seconds: float = 600.0
    keep_warm: bool = False

    def validate(self) -> None:
        if self.idle_unload_seconds < 0:
            raise ConfigError("model_residency.idle_unload_seconds must be >= 0")


@dataclass(frozen=True)
class UiConfig:
    enabled: bool = False


@dataclass(frozen=True)
class AssistantConfig:
    policy: PolicyConfig = field(default_factory=PolicyConfig)
    network: NetworkConfig = field(default_factory=NetworkConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    voice: VoiceConfig = field(default_factory=VoiceConfig)
    llm: LlmConfig = field(default_factory=LlmConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    doctor: DoctorConfig = field(default_factory=DoctorConfig)
    model_residency: ModelResidencyConfig = field(
        default_factory=ModelResidencyConfig
    )
    ui: UiConfig = field(default_factory=UiConfig)

    def validate(self) -> None:
        for section in (
            self.policy,
            self.network,
            self.memory,
            self.voice,
            self.llm,
            self.logging,
            self.doctor,
            self.model_residency,
        ):
            section.validate()
