"""Run tracking: every metric goes to a local JSONL file, and to wandb when enabled.

The local file is always written, so a run is never lost to a missing wandb login or a
terminated pod that had not synced. wandb is opt-in; asking for it when it is not
installed is an error, never a silent fallback.

Every run is identified by a checked-in config file; ``docs/runs.md`` gets one line per
run pointing at the config and the wandb URL.
"""

from __future__ import annotations

import json
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any


class RunTracker:
    def __init__(
        self,
        run_id: str,
        config: Mapping[str, Any],
        *,
        root: Path = Path("runs"),
        use_wandb: bool = False,
        project: str = "toolwright",
        resume: bool = False,
    ) -> None:
        """Start a run, or with ``resume=True`` continue one with the identical config."""
        self.run_id = run_id
        self.directory = root / run_id
        config_file = self.directory / "config.json"
        rendered = json.dumps(dict(config), ensure_ascii=False, indent=2, sort_keys=True) + "\n"
        if resume:
            if not config_file.exists():
                raise FileNotFoundError(f"cannot resume: {config_file} does not exist")
            if config_file.read_text(encoding="utf-8") != rendered:
                raise ValueError(
                    f"cannot resume {run_id}: the config differs from the one it started with"
                )
        else:
            self.directory.mkdir(parents=True, exist_ok=False)
            config_file.write_text(rendered, encoding="utf-8")
        self._metrics = self.directory / "metrics.jsonl"
        self._wandb: Any = None
        self.url: str | None = None
        if use_wandb:
            try:
                import wandb
            except ImportError as exc:
                raise RuntimeError(
                    "use_wandb=True but wandb is not installed; install the [train] extra"
                ) from exc
            self._wandb = wandb.init(
                project=project,
                name=run_id,
                id=run_id,
                resume="allow" if resume else None,
                config=dict(config),
            )
            self.url = self._wandb.url

    def log(self, metrics: Mapping[str, float], *, step: int) -> None:
        row = {"step": step, "time": time.time(), **metrics}
        with self._metrics.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
        if self._wandb is not None:
            self._wandb.log(dict(metrics), step=step)

    def save_transcript(self, name: str, markdown: str) -> Path:
        """Keep a rendered episode next to the run (sampled every N steps for review)."""
        path = self.directory / "transcripts" / f"{name}.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(markdown, encoding="utf-8")
        return path

    def finish(self) -> None:
        if self._wandb is not None:
            self._wandb.finish()
