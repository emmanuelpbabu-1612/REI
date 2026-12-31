"""LLM provider protocol and fake provider (real adapters arrive in A3)."""

from .base import LLMChunk, LLMProvider, Message, ToolCallProposal, ToolSpecRef
from .fake import FakeLLM, FakeResponse, ScriptExhausted

__all__ = [
    "FakeLLM",
    "FakeResponse",
    "LLMChunk",
    "LLMProvider",
    "Message",
    "ScriptExhausted",
    "ToolCallProposal",
    "ToolSpecRef",
]
