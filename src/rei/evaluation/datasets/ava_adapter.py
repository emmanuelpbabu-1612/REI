"""Dataset adapter for extracted AVA-Speech WAV audio and verified locks."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from rei.evaluation.datasets.ava_acquire import (
    DEFAULT_AUDIO_DIR,
    DEFAULT_AUDIO_LOCK_PATH,
    DEFAULT_DURATION_SECONDS,
    DEFAULT_SEEK_SECONDS,
    LockMismatchError,
    verify_locked_audio,
)
from rei.evaluation.datasets.ava_manifest import (
    DEFAULT_FILE_NAMES_TXT,
    DEFAULT_LABELS_CSV,
    DEFAULT_SUBSET_CONFIG_PATH,
    load_subset_config,
)
from rei.evaluation.datasets.ava_speech import (
    ava_video_to_eval_item,
    parse_ava_speech,
)
from rei.evaluation.datasets.base import EvalItem


class AVAAdapter:
    """Adapter yielding verified AVA-Speech ``EvalItem`` entries by split."""

    name = "ava_speech"

    def __init__(
        self,
        *,
        audio_dir: Path = DEFAULT_AUDIO_DIR,
        labels_csv: Path = DEFAULT_LABELS_CSV,
        file_names_txt: Path = DEFAULT_FILE_NAMES_TXT,
        subset_config_path: Path = DEFAULT_SUBSET_CONFIG_PATH,
        audio_lock_path: Path = DEFAULT_AUDIO_LOCK_PATH,
        verify: bool = True,
        offset_s: float = DEFAULT_SEEK_SECONDS,
        duration_s: float = DEFAULT_DURATION_SECONDS,
    ) -> None:
        self.audio_dir = Path(audio_dir)
        self.labels_csv = Path(labels_csv)
        self.file_names_txt = Path(file_names_txt)
        self.subset_config_path = Path(subset_config_path)
        self.audio_lock_path = Path(audio_lock_path)
        self.verify = verify
        self.offset_s = offset_s
        self.duration_s = duration_s

    def items(self, split: str | None = None) -> Iterable[EvalItem]:
        """Yield AVA-Speech evaluation items for the requested split.

        Raises ``LockMismatchError`` when ``verify=True`` and any extracted WAV
        fails format or SHA-256 lock verification.
        """
        cfg = load_subset_config(self.subset_config_path)
        if split == "development":
            entries = list(cfg.development)
        elif split == "held_out":
            entries = list(cfg.held_out)
        elif split is None or split == "all":
            entries = [*cfg.development, *cfg.held_out]
        else:
            raise ValueError(f"Unknown split {split!r}; expected development, held_out, or all.")

        missing = [e.video_id for e in entries if not (self.audio_dir / f"{e.video_id}.wav").exists()]
        if missing:
            raise FileNotFoundError(
                f"Extracted AVA-Speech audio missing in {self.audio_dir} for: {', '.join(missing)}. "
                "Run: uv run python scripts/ava_prepare.py extract --split all"
            )

        if self.verify:
            verify_results = verify_locked_audio(
                entries,
                audio_dir=self.audio_dir,
                audio_lock_path=self.audio_lock_path,
                expected_duration_s=self.duration_s,
            )
            failed = [r for r in verify_results if not r.passed]
            if failed:
                details = "; ".join(f"{r.video_id}: {', '.join(r.issues)}" for r in failed)
                raise LockMismatchError(
                    f"AVA-Speech audio lock verification failed: {details}. "
                    "Re-run: uv run python scripts/ava_prepare.py verify --split all"
                )

        parsed = parse_ava_speech(self.labels_csv, self.file_names_txt)
        for entry in entries:
            video = parsed.videos[entry.video_id]
            wav_path = self.audio_dir / f"{entry.video_id}.wav"
            item = ava_video_to_eval_item(
                video,
                audio_path=wav_path,
                split=entry.split,
                offset_s=self.offset_s,
                duration_s=self.duration_s,
            )
            meta = dict(item.metadata)
            meta["audio_verified"] = self.verify
            yield EvalItem(
                dataset=item.dataset,
                file_id=item.file_id,
                audio_path=item.audio_path,
                truth=item.truth,
                split=item.split,
                expected_duration_s=item.expected_duration_s,
                metadata=meta,
            )
