"""Reward terms. The outcome term is always on; every shaping term is behind a flag.

A shaping term that cannot be switched off cannot be ablated, so each one defaults to
0.0 (off) and is reported separately in every reward breakdown. Total reward is never
a success metric: success is the outcome term alone.

No degenerate-query penalties live here. Those are added only in response to hacking
that was actually observed in training, one at a time, each with a gallery entry.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

OUTCOME = "outcome"
VALID_SQL_BONUS = "valid_sql_bonus"
SCHEMA_INSPECTION_CREDIT = "schema_inspection_credit"
TURN_PENALTY = "turn_penalty"
TERMS: tuple[str, ...] = (OUTCOME, VALID_SQL_BONUS, SCHEMA_INSPECTION_CREDIT, TURN_PENALTY)


@dataclass(frozen=True)
class RewardConfig:
    valid_sql_bonus: float = 0.0
    """Added for each ``execute_sql`` call that runs without error."""
    schema_inspection_credit: float = 0.0
    """Added once, for a successful ``inspect_schema`` made before any ``execute_sql``."""
    turn_penalty: float = 0.0
    """Subtracted for every model turn, including malformed ones."""

    def __post_init__(self) -> None:
        for name, value in asdict(self).items():
            if value < 0:
                raise ValueError(f"{name} must be >= 0 (it is a magnitude), got {value}")

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


def empty_terms() -> dict[str, float]:
    return dict.fromkeys(TERMS, 0.0)
