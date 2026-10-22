"""ToolGym: a Gym-style multi-turn tool-use environment with verifiable rewards.

import toolgym

env = toolgym.make("sql")
obs = env.reset(env.tasks[0])
obs, reward, done, info = env.step(model_reply)
"""

from __future__ import annotations

from typing import Any

from toolgym._version import __version__
from toolgym.core.env import TaskError, ToolGymEnv, run_episode
from toolgym.core.episode import EpisodeRecord, Message, Observation, append_record
from toolgym.core.reward import RewardConfig
from toolgym.envs.sql.splits import Split, SplitIntegrityError, load_split
from toolgym.envs.sql.tasks import Task, load_tasks
from toolgym.render.markdown import render_episode

__all__ = [
    "EpisodeRecord",
    "Message",
    "Observation",
    "RewardConfig",
    "Split",
    "SplitIntegrityError",
    "Task",
    "TaskError",
    "ToolGymEnv",
    "__version__",
    "append_record",
    "load_split",
    "load_tasks",
    "make",
    "render_episode",
    "run_episode",
]


def make(env_id: str = "sql", **kwargs: Any) -> ToolGymEnv:
    """Create an environment. ``"sql"`` (text-to-SQL over SQLite) is the only domain."""
    if env_id != "sql":
        raise ValueError(f"unknown environment {env_id!r}; available: 'sql'")
    return ToolGymEnv(**kwargs)
