"""Numbered chat runs: one owner per id, and finished runs do not stay in memory for ever."""

import asyncio

import pytest

from app.api import chat_runs


@pytest.fixture(autouse=True)
def _empty_registry():
    chat_runs._runs.clear()
    yield
    chat_runs._runs.clear()


def test_the_owner_gets_the_same_run_back():
    run = chat_runs.start_run("r1", "u", "o", "full")
    assert chat_runs.start_run("r1", "u", "o", "full") is run


@pytest.mark.parametrize("user,org,pipeline", [("other", "o", "full"), ("u", "other", "full"), ("u", "o", "naive")])
def test_a_run_id_in_use_is_not_taken_over(user, org, pipeline):
    run = chat_runs.start_run("r1", "u", "o", "full")
    with pytest.raises(chat_runs.RunIdInUse):
        chat_runs.start_run("r1", user, org, pipeline)
    assert chat_runs.get_run("r1") is run


def test_a_finished_run_is_dropped_after_the_retention_period(monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr(chat_runs.time, "monotonic", lambda: clock[0])
    done = chat_runs.start_run("done", "u", "o", "full")
    done.finish()
    chat_runs.start_run("running", "u", "o", "full")

    clock[0] += chat_runs.RETENTION_S - 1
    chat_runs.start_run("a", "u", "o", "full")
    assert chat_runs.get_run("done") is done

    clock[0] += 2
    chat_runs.start_run("b", "u", "o", "full")
    assert chat_runs.get_run("done") is None
    assert chat_runs.get_run("running") is not None


def test_a_follower_of_a_stopped_run_receives_the_stopped_event():
    """cancel_run used to mark the run done before the task had written the event."""

    async def scenario():
        run = chat_runs.start_run("stopped-event", "u", "o", "two-stage")

        async def work():
            try:
                await asyncio.sleep(30)
            except asyncio.CancelledError:
                await asyncio.sleep(0.01)  # a real pipeline takes a while to unwind
                run.append("stopped")
                raise
            finally:
                run.finish()

        async def read():
            return [event async for event in chat_runs.follow(run)]

        run.task = asyncio.create_task(work())
        reader = asyncio.create_task(read())
        await asyncio.sleep(0)
        assert chat_runs.cancel_run("stopped-event", "u", "o")
        return await asyncio.wait_for(reader, 2)

    try:
        assert asyncio.run(scenario()) == ["stopped"]
    finally:
        chat_runs.discard_run("stopped-event")


def test_a_run_stopped_before_its_task_starts_still_finishes():
    async def scenario():
        run = chat_runs.start_run("never-started", "u", "o", "two-stage")
        run.task = asyncio.create_task(asyncio.sleep(30))
        chat_runs.cancel_run("never-started", "u", "o")
        return await asyncio.wait_for(_drain(run), 2)

    async def _drain(run):
        return [event async for event in chat_runs.follow(run)]

    try:
        assert asyncio.run(scenario()) == []
    finally:
        chat_runs.discard_run("never-started")
