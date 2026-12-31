"""REI Assistant A2 voice I/O package (offline-first, fake-testable adapters)."""

from .endpointing import Endpointer, EndpointerConfig, UtteranceEvent
from .speech_renderer import lint_spoken_text, render_for_speech
from .streaming_vad import StreamingVAD, StreamingVADConfig

__all__ = [
    "Endpointer",
    "EndpointerConfig",
    "StreamingVAD",
    "StreamingVADConfig",
    "UtteranceEvent",
    "lint_spoken_text",
    "render_for_speech",
]
