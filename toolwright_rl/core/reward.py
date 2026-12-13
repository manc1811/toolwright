"""Reward terms. The outcome term is always on; every shaping term is behind a flag.

A shaping term that cannot be switched off cannot be ablated, so each one defaults to
0.0 (off) and is reported separately in every reward breakdown. Total reward is never
a success metric: success is the outcome term alone.

No degenerate-query penalties live here. Those are added only in response to hacking
that was actually observed, one at a time, each with a gallery entry.

Two fixes came from the adversarial tests (docs/reward_hacking_gallery.md):

* the valid-SQL bonus is paid once per episode, not per query (it could be farmed);
* the turn penalty is charged only on successful episodes (charged on failures, it made
  giving up immediately score higher than an honest attempt).

And one invariant is enforced: no failing episode may ever score as much as the
lowest-scoring successful one (``check_success_dominates``).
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
    """Added once per episode, for the first ``execute_sql`` call that runs without error."""
    schema_inspection_credit: float = 0.0
    """Added once, for a successful ``inspect_schema`` made before any ``execute_sql``."""
    turn_penalty: float = 0.0
    """On a successful episode only: subtracted once per turn used, malformed turns included."""

    def __post_init__(self) -> None:
        for name, value in asdict(self).items():
            if value < 0:
                raise ValueError(f"{name} must be >= 0 (it is a magnitude), got {value}")

    def check_success_dominates(self, turn_cap: int) -> None:
        """Raise unless every successful episode out-scores every failing one.

        The best a failing episode can score is both one-off shaping payments. The worst
        a successful one can score is the outcome minus the turn penalty for every turn.
        """
        best_failure = self.valid_sql_bonus + self.schema_inspection_credit
        worst_success = 1.0 - self.turn_penalty * turn_cap
        if best_failure >= worst_success:
            raise ValueError(
                f"reward config lets a failing episode score {best_failure:g}, as much as "
                f"a successful one can score ({worst_success:g} with turn_cap={turn_cap}); "
                "shaping must stay below the outcome"
            )

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


def empty_terms() -> dict[str, float]:
    return dict.fromkeys(TERMS, 0.0)
