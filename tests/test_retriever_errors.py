"""The dense and lexical retrievers are shared by every request; one request's error must not leak to another."""

import asyncio

from app.retrieval.dense import DenseRetriever
from app.retrieval.lexical import LexicalRetriever


def test_a_concurrent_failure_does_not_fail_a_healthy_search():
    for retriever in (DenseRetriever.__new__(DenseRetriever), LexicalRetriever()):
        if isinstance(retriever, DenseRetriever):
            DenseRetriever.__init__(retriever)

        async def healthy():
            retriever.last_error = None  # as retrieve() does on entry
            await asyncio.sleep(0.02)  # awaiting its database read while the other request fails
            return retriever.last_error

        async def failing():
            retriever.last_error = None
            await asyncio.sleep(0.01)
            retriever.last_error = "Dense retrieval failed: RuntimeError"
            return retriever.last_error

        async def both():
            return await asyncio.gather(healthy(), failing())

        seen_by_healthy, seen_by_failing = asyncio.run(both())
        assert seen_by_healthy is None and seen_by_failing


def test_the_caller_reads_its_own_call_error_after_awaiting_it():
    retriever = LexicalRetriever()

    async def search():
        retriever.last_error = "Lexical retrieval failed: OSError"
        return []

    async def caller():
        await search()
        return retriever.last_error

    assert asyncio.run(caller()) == "Lexical retrieval failed: OSError"
