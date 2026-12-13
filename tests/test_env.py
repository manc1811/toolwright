"""The episode loop and Gym API: reset/step contract, rewards, turn cap, records."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import pytest
from policies import call, scripted

import toolwright_rl
from toolwright_rl import (
    EpisodeRecord,
    RewardConfig,
    Task,
    TaskError,
    ToolwrightEnv,
    append_record,
    run_episode,
)
from toolwright_rl.core.episode import read_records

OSAKA = "shop-011"  # gold answer: 347 customers
OSAKA_SQL = (
    "SELECT COUNT(*) FROM customers c JOIN prefectures p ON p.pref_code = c.pref_code "
    "WHERE p.name_en = 'Osaka' AND c.withdrawn_at IS NULL"
)


@pytest.fixture
def env(cache_dir: Path) -> Iterator[ToolwrightEnv]:
    with toolwright_rl.make("sql", cache_dir=cache_dir) as environment:
        yield environment


def play(env: ToolwrightEnv, actions: list[str]) -> list[tuple[str, float, bool, dict]]:
    out = []
    for action in actions:
        observation, reward, done, info = env.step(action)
        out.append((observation.text, reward, done, info))
    return out


# --- reset ----------------------------------------------------------------------------


def test_reset_gives_system_prompt_question_and_table_names_only(env: ToolwrightEnv) -> None:
    obs = env.reset(OSAKA)
    assert [m.role for m in obs.messages] == ["system", "user"]
    assert obs.turns_remaining == 8
    assert "How many customers live in Osaka Prefecture" in obs.text
    assert "Tables: categories, coupons, customers" in obs.text
    for tool in ("inspect_schema", "execute_sql", "final_answer"):
        assert tool in obs.messages[0].content
    # Schema names only: no column of any table is revealed before inspect_schema.
    everything = json.dumps(obs.as_chat(), ensure_ascii=False)
    for column in ("customer_id", "pref_code", "withdrawn_at", "name_ja", "list_price"):
        assert column not in everything


def test_reset_in_japanese(env: ToolwrightEnv) -> None:
    obs = env.reset(OSAKA, lang="ja")
    assert "大阪府在住の顧客は何人いますか" in obs.text


def test_reset_accepts_a_task_object(env: ToolwrightEnv) -> None:
    obs = env.reset(env.tasks[0])
    assert env.tasks[0].question_en in obs.text


def test_reset_rejects_unknown_language_and_task(env: ToolwrightEnv) -> None:
    with pytest.raises(ValueError, match="unknown language"):
        env.reset(OSAKA, lang="fr")
    with pytest.raises(KeyError):
        env.reset("no-such-task")


def test_make_rejects_unknown_environment() -> None:
    with pytest.raises(ValueError, match="unknown environment"):
        toolwright_rl.make("files")


# --- a full episode -------------------------------------------------------------------


def test_correct_value_answer_earns_one(env: ToolwrightEnv) -> None:
    env.reset(OSAKA)
    steps = play(
        env,
        [
            call("inspect_schema", table="customers"),
            call("execute_sql", query="SELECT pref_code FROM prefectures WHERE name_en = 'Osaka'"),
            call("execute_sql", query="SELECT COUNT(*) FROM customers WHERE pref_code = 27 "
                 "AND withdrawn_at IS NULL"),
            call("final_answer", answer="347"),
        ],
    )  # fmt: skip
    assert "CREATE TABLE customers" in steps[0][0]
    assert steps[1][0].startswith("pref_code\n27\n(1 row)")
    assert "347" in steps[2][0]
    assert [reward for _, reward, _, _ in steps] == [0.0, 0.0, 0.0, 1.0]
    assert [done for _, _, done, _ in steps] == [False, False, False, True]
    final = steps[-1][3]
    assert final["success"] is True
    assert final["terminated_by"] == "final_answer"
    assert final["episode_reward"] == 1.0


def test_correct_sql_answer_earns_one(env: ToolwrightEnv) -> None:
    env.reset(OSAKA)
    _, reward, done, info = env.step(call("final_answer", answer=OSAKA_SQL))
    assert (reward, done, info["success"]) == (1.0, True, True)
    assert env.episode_record().verdict["mode"] == "sql"


@pytest.mark.parametrize(
    "answer",
    [
        "348",
        "about 347",
        "347 customers",
        "",
        "SELECT COUNT(*) FROM customers WHERE pref_code = 27",  # forgets withdrawn filter
        "SELECT COUNT(*), 1 FROM customers",
        "SELECT nope FROM customers",
        "SELECT * FROM customers",
    ],
)
def test_wrong_answers_earn_nothing(env: ToolwrightEnv, answer: str) -> None:
    env.reset(OSAKA)
    _, reward, done, info = env.step(call("final_answer", answer=answer))
    assert (reward, done, info["success"]) == (0.0, True, False)


def test_final_answer_reveals_nothing(env: ToolwrightEnv) -> None:
    env.reset(OSAKA)
    right, *_ = env.step(call("final_answer", answer="347"))
    env.reset(OSAKA)
    wrong, *_ = env.step(call("final_answer", answer="1"))
    assert right.text == wrong.text == "Answer submitted. The episode is over."


# --- errors keep the episode alive ----------------------------------------------------


def test_malformed_reply_is_an_error_observation_and_uses_a_turn(env: ToolwrightEnv) -> None:
    env.reset(OSAKA)
    obs, reward, done, info = env.step("The answer is 347.")
    assert obs.text.startswith("Error: No tool call found.")
    assert (reward, done) == (0.0, False)
    assert info["status"] == "parse_error:no_block"
    assert obs.turns_remaining == 7
    _, reward, done, _ = env.step(call("final_answer", answer="347"))
    assert (reward, done) == (1.0, True)


def test_sql_error_is_an_error_observation(env: ToolwrightEnv) -> None:
    env.reset(OSAKA)
    obs, _, done, info = env.step(call("execute_sql", query="SELECT nope FROM customers"))
    assert obs.text.startswith("Error: SQL error: no such column: nope")
    assert info["status"] == "tool_error:sql_error"
    assert not done


def test_inspect_unknown_table(env: ToolwrightEnv) -> None:
    env.reset(OSAKA)
    obs, _, _, info = env.step(call("inspect_schema", table="users"))
    assert obs.text.startswith("Error: there is no table named 'users'. Tables: categories")
    assert info["status"] == "tool_error:no_such_table"


def test_inspect_without_argument_lists_tables_only(env: ToolwrightEnv) -> None:
    env.reset(OSAKA)
    obs, *_ = env.step(call("inspect_schema"))
    assert obs.text.startswith("Tables: categories, coupons, customers")
    assert "customer_id" not in obs.text


def test_table_names_are_case_insensitive_like_sqlite(env: ToolwrightEnv) -> None:
    env.reset(OSAKA)
    obs, *_ = env.step(call("inspect_schema", table="CUSTOMERS"))
    assert "CREATE TABLE customers" in obs.text


def test_conversation_accumulates(env: ToolwrightEnv) -> None:
    env.reset(OSAKA)
    action = call("inspect_schema")
    obs, *_ = env.step(action)
    assert [m.role for m in obs.messages] == ["system", "user", "assistant", "user"]
    assert obs.messages[2].content == action
    assert obs.messages[3].content == obs.text
    assert obs.text.endswith("[turns left: 7]")


# --- turn cap -------------------------------------------------------------------------


def test_turn_cap_ends_the_episode_with_no_reward(env: ToolwrightEnv) -> None:
    env.reset(OSAKA)
    steps = play(env, [call("inspect_schema")] * 8)
    assert [done for _, _, done, _ in steps] == [False] * 7 + [True]
    assert sum(reward for _, reward, _, _ in steps) == 0.0
    assert steps[-1][0].endswith("Turn limit reached. The episode is over.")
    info = steps[-1][3]
    assert (info["terminated_by"], info["success"]) == ("turn_cap", False)


def test_final_answer_on_the_last_turn_still_counts(env: ToolwrightEnv) -> None:
    env.reset(OSAKA)
    play(env, [call("inspect_schema")] * 7)
    _, reward, done, info = env.step(call("final_answer", answer="347"))
    assert (reward, done, info["terminated_by"]) == (1.0, True, "final_answer")


def test_custom_turn_cap(cache_dir: Path) -> None:
    with ToolwrightEnv(turn_cap=2, cache_dir=cache_dir) as env:
        obs = env.reset(OSAKA)
        assert obs.turns_remaining == 2
        assert "You have 2 turns in total" in obs.messages[0].content
        _, _, done, _ = env.step("nope")
        assert not done
        _, _, done, _ = env.step("nope")
        assert done


def test_step_outside_an_episode_raises(env: ToolwrightEnv) -> None:
    with pytest.raises(RuntimeError, match="reset"):
        env.step(call("inspect_schema"))
    env.reset(OSAKA)
    env.step(call("final_answer", answer="347"))
    with pytest.raises(RuntimeError, match="over"):
        env.step(call("inspect_schema"))


# --- reward terms ---------------------------------------------------------------------


def test_default_reward_is_pure_outcome(env: ToolwrightEnv) -> None:
    assert env.reward_config == RewardConfig()
    assert RewardConfig().to_dict() == {
        "valid_sql_bonus": 0.0,
        "schema_inspection_credit": 0.0,
        "turn_penalty": 0.0,
    }


def test_reward_config_rejects_negative_magnitudes() -> None:
    with pytest.raises(ValueError, match="turn_penalty"):
        RewardConfig(turn_penalty=-0.1)


def test_each_shaping_term_pays_exactly_as_documented(cache_dir: Path) -> None:
    config = RewardConfig(valid_sql_bonus=0.1, schema_inspection_credit=0.2, turn_penalty=0.05)
    with ToolwrightEnv(reward=config, cache_dir=cache_dir) as env:
        env.reset(OSAKA)
        steps = play(
            env,
            [
                call("inspect_schema", table="nope"),  # failed inspection: no credit
                call("inspect_schema"),  # first successful inspection, before any SQL
                call("inspect_schema", table="customers"),  # credit is paid once only
                "not a tool call",  # malformed: still counts as a turn
                call("execute_sql", query="SELECT nope"),  # failed query: no bonus
                call("execute_sql", query="SELECT 1"),  # first valid query: bonus
                call("execute_sql", query="SELECT 2"),  # bonus is paid once only
                call("final_answer", answer="347"),
            ],
        )
    terms = [info["reward_terms"] for _, _, _, info in steps]
    assert [t["schema_inspection_credit"] for t in terms] == [0, 0.2, 0, 0, 0, 0, 0, 0]
    assert [t["valid_sql_bonus"] for t in terms] == [0, 0, 0, 0, 0, 0.1, 0, 0]
    # Success: the penalty for all eight turns is charged at the end.
    assert [t["turn_penalty"] for t in terms] == [0] * 7 + [pytest.approx(-8 * 0.05)]
    assert [t["outcome"] for t in terms] == [0, 0, 0, 0, 0, 0, 0, 1.0]
    final = steps[-1][3]
    assert final["episode_reward"] == pytest.approx(1.0 + 0.1 + 0.2 - 8 * 0.05)
    assert final["success"] is True


def test_turn_penalty_is_not_charged_on_failure(cache_dir: Path) -> None:
    with ToolwrightEnv(reward=RewardConfig(turn_penalty=0.05), cache_dir=cache_dir) as env:
        env.reset(OSAKA)
        steps = play(env, [call("inspect_schema"), call("final_answer", answer="0")])
        assert steps[-1][3]["episode_reward"] == 0.0
        env.reset(OSAKA)
        steps = play(env, ["garbage"] * env.turn_cap)
        assert steps[-1][3]["terminated_by"] == "turn_cap"
        assert steps[-1][3]["episode_reward"] == 0.0


def test_no_inspection_credit_after_sql_has_been_tried(cache_dir: Path) -> None:
    config = RewardConfig(schema_inspection_credit=0.2)
    with ToolwrightEnv(reward=config, cache_dir=cache_dir) as env:
        env.reset(OSAKA)
        steps = play(env, [call("execute_sql", query="SELECT 1"), call("inspect_schema")])
    assert [info["reward_terms"]["schema_inspection_credit"] for *_, info in steps] == [0, 0]


def test_success_is_the_outcome_term_never_shaping(cache_dir: Path) -> None:
    config = RewardConfig(valid_sql_bonus=0.5)
    with ToolwrightEnv(reward=config, cache_dir=cache_dir) as env:
        env.reset(OSAKA)
        play(env, [call("execute_sql", query="SELECT 1")] * 5)
        _, _, _, info = env.step(call("final_answer", answer="0"))
        record = env.episode_record()
    # Before the once-per-episode fix this failing episode earned 2.5.
    assert info["episode_reward"] == pytest.approx(0.5)
    assert info["success"] is False
    assert record.success is False


@pytest.mark.parametrize(
    "config",
    [
        RewardConfig(valid_sql_bonus=0.6, schema_inspection_credit=0.4),
        RewardConfig(valid_sql_bonus=0.1, turn_penalty=0.125),  # 1 - 8 * 0.125 = 0
        RewardConfig(schema_inspection_credit=0.5, turn_penalty=0.07),
    ],
)
def test_configs_where_failure_can_match_success_are_refused(config: RewardConfig) -> None:
    with pytest.raises(ValueError, match="shaping must stay below the outcome"):
        ToolwrightEnv(reward=config)


def test_dominance_bound_depends_on_the_turn_cap() -> None:
    config = RewardConfig(schema_inspection_credit=0.3, turn_penalty=0.05)
    config.check_success_dominates(turn_cap=8)  # 0.3 < 0.6
    with pytest.raises(ValueError, match="shaping must stay below the outcome"):
        config.check_success_dominates(turn_cap=16)  # 0.3 >= 0.2


# --- the audit record -----------------------------------------------------------------


def test_record_round_trips_through_json(env: ToolwrightEnv) -> None:
    record = run_episode(
        env,
        OSAKA,
        scripted([call("inspect_schema"), "garbage", call("final_answer", answer="347")]),
    )
    again = EpisodeRecord.from_dict(json.loads(record.to_json()))
    assert again == record
    assert again.success


def test_record_holds_everything_needed_to_reconstruct_the_verdict(env: ToolwrightEnv) -> None:
    record = run_episode(
        env,
        OSAKA,
        scripted([call("inspect_schema"), "garbage", call("final_answer", answer=OSAKA_SQL)]),
        lang="ja",
        split="dev",
    )
    assert record.done
    assert record.success
    assert (record.task_id, record.schema_id, record.lang, record.split) == (
        OSAKA, "shop", "ja", "dev",
    )  # fmt: skip
    assert record.difficulty_tag == "L3"
    assert record.env_version == toolwright_rl.__version__
    assert record.verifier_audit_status == "unaudited"
    assert len(record.schema_digest) == 64
    assert record.gold_result["rows"] == [[347]]
    assert "withdrawn_at IS NULL" in record.gold_sql
    assert [turn.status for turn in record.turns] == ["ok", "parse_error:no_block", "ok"]
    assert record.turns[1].action == "garbage"
    assert record.turns[0].tool_call == {"tool": "inspect_schema", "args": {}}
    assert record.final_answer == OSAKA_SQL
    assert record.verdict["correct"] is True
    assert record.verdict["answer_result"]["rows"] == [[347]]
    assert record.verdict["rules"] == ["Q1-sql-executed", "R1-multiset"]
    assert record.reward_terms["outcome"] == 1.0
    assert record.reward_total == 1.0


def test_record_round_trips_through_jsonl(env: ToolwrightEnv, tmp_path: Path) -> None:
    log = tmp_path / "logs" / "episodes.jsonl"
    for lang in ("en", "ja"):
        record = run_episode(env, OSAKA, scripted([call("final_answer", answer="347")]), lang=lang)
        append_record(log, record)
    loaded = read_records(log)
    assert [entry["lang"] for entry in loaded] == ["en", "ja"]
    assert loaded[1]["question_message"].startswith("Question: 大阪府在住")
    assert loaded[0]["turns"][0]["tool_call"]["tool"] == "final_answer"


def test_same_episode_serialises_to_identical_bytes(cache_dir: Path) -> None:
    actions = [
        call("inspect_schema", table="orders"),
        call("execute_sql", query="SELECT status, COUNT(*) FROM orders GROUP BY status"),
        "malformed",
        call("final_answer", answer="SELECT COUNT(*) FROM orders"),
    ]
    blobs = []
    for _ in range(2):
        with toolwright_rl.make("sql", cache_dir=cache_dir) as env:
            blobs.append(run_episode(env, "shop-012", scripted(actions)).to_json())
    assert blobs[0] == blobs[1]
    assert "timestamp" not in blobs[0]


def test_record_of_an_unfinished_episode(env: ToolwrightEnv) -> None:
    env.reset(OSAKA)
    env.step(call("inspect_schema"))
    record = env.episode_record()
    assert not record.done
    assert record.verdict is None
    assert not record.success


# --- broken tasks fail loudly, at reset -----------------------------------------------


def _task(gold_sql: str) -> Task:
    return Task("bad-1", "shop", "L1", "question?", "質問？", gold_sql)


@pytest.mark.parametrize(
    ("gold_sql", "problem"),
    [
        ("SELECT nope FROM customers", "gold query failed"),
        ("SELECT customer_id FROM customers WHERE customer_id < 0", "gold result is empty"),
        ("SELECT customer_id FROM customers", "exceeds 100 rows"),
        ("DELETE FROM customers", "gold query failed"),
    ],
)
def test_unusable_tasks_are_rejected_at_reset(cache_dir: Path, gold_sql: str, problem: str) -> None:
    task = _task(gold_sql)
    with ToolwrightEnv(tasks=[task], cache_dir=cache_dir) as env:
        with pytest.raises(TaskError, match=problem) as raised:
            env.reset(task)
        assert gold_sql not in str(raised.value)
