"""Toolwright: a Gym-style multi-turn tool-use environment with verifiable rewards.

import toolwright_rl

env = toolwright_rl.make("sql")
obs = env.reset(env.tasks[0])
obs, reward, done, info = env.step(model_reply)
"""

from __future__ import annotations

from typing import Any

from toolwright_rl._version import __version__
from toolwright_rl.core.env import TaskError, ToolwrightEnv, run_episode
from toolwright_rl.core.episode import EpisodeRecord, Message, Observation, append_record
from toolwright_rl.core.reward import RewardConfig
from toolwright_rl.envs.sql.splits import Split, SplitIntegrityError, load_split
from toolwright_rl.envs.sql.tasks import Task, load_tasks
from toolwright_rl.render.markdown import render_episode

__all__ = [
    "EpisodeRecord",
    "Message",
    "Observation",
    "RewardConfig",
    "Split",
    "SplitIntegrityError",
    "Task",
    "TaskError",
    "ToolwrightEnv",
    "__version__",
    "append_record",
    "load_split",
    "load_tasks",
    "make",
    "render_episode",
    "run_episode",
]


def make(env_id: str = "sql", **kwargs: Any) -> ToolwrightEnv:
    """Create an environment. ``"sql"`` (text-to-SQL over SQLite) is the only domain."""
    if env_id != "sql":
        raise ValueError(f"unknown environment {env_id!r}; available: 'sql'")
    return ToolwrightEnv(**kwargs)
