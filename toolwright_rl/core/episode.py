"""Typed message protocol and the per-episode audit record.

An :class:`EpisodeRecord` holds everything needed to reconstruct a reward verdict
later without re-running anything: what the model saw and said, what its answer
evaluated to, the gold query and its result, which verifier rules fired, and the
reward breakdown. Records contain gold data, so they are auditor- and trainer-facing
only; nothing in a record is ever rendered into an observation.

Records carry no timestamps or other run-dependent values: the same episode always
serialises to the same bytes.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

RECORD_SCHEMA_VERSION = 1

Role = Literal["system", "user", "assistant"]
TerminatedBy = Literal["final_answer", "turn_cap"]


@dataclass(frozen=True)
class Message:
    role: Role
    content: str

    def to_dict(self) -> dict[str, str]:
        return {"role": self.role, "content": self.content}


@dataclass(frozen=True)
class Observation:
    """What the policy sees after ``reset`` or ``step``."""

    messages: tuple[Message, ...]
    """The whole conversation so far, oldest first."""
    text: str
    """The newest environment message (also the last entry of ``messages``)."""
    turns_remaining: int

    def as_chat(self) -> list[dict[str, str]]:
        """The conversation in chat-completions format."""
        return [message.to_dict() for message in self.messages]


@dataclass(frozen=True)
class TurnRecord:
    index: int
    action: str
    """The model's raw reply."""
    tool_call: dict[str, Any] | None
    """The parsed call, or None when the reply did not parse."""
    status: str
    """``ok``, ``parse_error:<code>`` or ``tool_error:<code>``."""
    observation: str
    """Exactly what the model was shown in response."""
    reward_terms: dict[str, float]
    detail: dict[str, Any] = field(default_factory=dict)
    """Audit-only metadata (row counts, work done). Never shown to the model."""


@dataclass(frozen=True)
class EpisodeRecord:
    record_schema_version: int
    env_version: str
    verifier_version: str
    verifier_audit_status: str
    sqlite_version: str
    task_id: str
    schema_id: str
    schema_digest: str
    data_seed: int
    lang: str
    difficulty_tag: str
    split: str | None
    turn_cap: int
    reward_config: dict[str, float]
    system_prompt: str
    question_message: str
    turns: tuple[TurnRecord, ...]
    terminated_by: TerminatedBy | None
    """None while the episode is still running."""
    final_answer: str | None
    gold_sql: str
    gold_result: dict[str, Any]
    verdict: dict[str, Any] | None
    reward_terms: dict[str, float]
    """Per-term totals over the episode."""
    reward_total: float

    @property
    def done(self) -> bool:
        return self.terminated_by is not None

    @property
    def success(self) -> bool:
        """The outcome term alone. Shaping never counts as success."""
        return bool(self.verdict and self.verdict.get("correct"))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EpisodeRecord:
        """Rebuild a record from ``to_dict`` output (for example a line of a JSONL log)."""
        fields = dict(data)
        fields["turns"] = tuple(TurnRecord(**turn) for turn in data["turns"])
        return cls(**fields)


def append_record(path: Path, record: EpisodeRecord) -> None:
    """Append one record to a JSONL audit log."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(record.to_json())
        handle.write("\n")


def read_records(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]
