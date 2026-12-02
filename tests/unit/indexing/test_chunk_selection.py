# Copyright (C) 2026 Microsoft Corporation.
# Licensed under the MIT License

"""Chunk limits in create_base_text_units: first-N vs random-N, per document and total."""

import random
from types import SimpleNamespace

import pytest
from graphrag.callbacks.noop_workflow_callbacks import NoopWorkflowCallbacks
from graphrag.index.utils.hashing import gen_sha512_hash
from graphrag.index.workflows.create_base_text_units import (
    create_base_text_units,
    select_chunk_indices,
)


class _Docs:
    """Async-iterable stand-in for the documents table."""

    def __init__(self, docs):
        self._docs = docs

    async def length(self):
        return len(self._docs)

    def __aiter__(self):
        async def gen():  # noqa: RUF029 — an async generator is what the table contract yields
            for d in self._docs:
                yield d

        return gen()


class _Sink:
    def __init__(self):
        self.rows = []

    async def write(self, row):
        self.rows.append(dict(row))


class _WordChunker:
    """One chunk per word — chunk k of a document is its k-th word."""

    def chunk(self, text, transform=None):
        return [SimpleNamespace(text=w) for w in text.split()]


_TOK = SimpleNamespace(encode=lambda t: t.split())


def _docs(*sizes):
    return [
        {"id": f"d{i}", "text": " ".join(f"d{i}w{j}" for j in range(n))}
        for i, n in enumerate(sizes)
    ]


async def _run(docs, **kw):
    sink = _Sink()
    await create_base_text_units(
        _Docs(docs),
        sink,
        len(docs),
        NoopWorkflowCallbacks(),
        tokenizer=_TOK,
        chunker=_WordChunker(),
        **kw,
    )
    return sink.rows


def _texts(rows, doc=None):
    return [r["text"] for r in rows if doc is None or r["document_id"] == doc]


class TestSelectChunkIndices:
    def test_no_limits_keeps_all(self):
        assert select_chunk_indices(5, None, None, "first", None) == [0, 1, 2, 3, 4]

    def test_first_is_the_prefix(self):
        assert select_chunk_indices(5, 3, None, "first", None) == [0, 1, 2]

    def test_total_budget_caps_the_document(self):
        assert select_chunk_indices(5, 3, 2, "first", None) == [0, 1]
        assert select_chunk_indices(5, None, 0, "first", None) == []

    def test_random_is_seeded_sorted_and_within_range(self):
        a = select_chunk_indices(50, 8, None, "random", random.Random(7))
        b = select_chunk_indices(50, 8, None, "random", random.Random(7))
        c = select_chunk_indices(50, 8, None, "random", random.Random(8))
        assert (
            a == b
            and len(a) == 8
            and a == sorted(set(a))
            and all(0 <= i < 50 for i in a)
        )
        assert a != c
        assert a != list(range(8))

    def test_random_requires_rng(self):
        with pytest.raises(ValueError, match="random"):
            select_chunk_indices(5, 2, None, "random", None)


class TestCreateBaseTextUnitsLimits:
    async def test_no_limits_writes_every_chunk(self):
        rows = await _run(_docs(4, 3))
        assert len(rows) == 7
        assert _texts(rows, "d0") == ["d0w0", "d0w1", "d0w2", "d0w3"]

    async def test_first_n_per_document(self):
        rows = await _run(_docs(6, 6), max_chunks_per_document=2)
        assert _texts(rows, "d0") == ["d0w0", "d0w1"]
        assert _texts(rows, "d1") == ["d1w0", "d1w1"]

    async def test_random_n_per_document_is_a_subset_in_document_order(self):
        rows = await _run(
            _docs(40),
            max_chunks_per_document=5,
            chunk_selection="random",
            chunk_sample_seed=3,
        )
        kept = _texts(rows, "d0")
        assert len(kept) == 5
        idx = [int(t[len("d0w") :]) for t in kept]
        assert idx == sorted(idx)
        assert idx != [0, 1, 2, 3, 4]

    async def test_random_is_reproducible_per_seed(self):
        a = await _run(
            _docs(40, 40),
            max_chunks_per_document=5,
            chunk_selection="random",
            chunk_sample_seed=11,
        )
        b = await _run(
            _docs(40, 40),
            max_chunks_per_document=5,
            chunk_selection="random",
            chunk_sample_seed=11,
        )
        c = await _run(
            _docs(40, 40),
            max_chunks_per_document=5,
            chunk_selection="random",
            chunk_sample_seed=12,
        )
        assert _texts(a) == _texts(b)
        assert _texts(a) != _texts(c)

    async def test_total_cap_consumed_in_document_order(self):
        rows = await _run(
            _docs(10, 10, 10), max_chunks_per_document=4, max_total_chunks=10
        )
        assert [len(_texts(rows, d)) for d in ("d0", "d1", "d2")] == [4, 4, 2]

    async def test_total_cap_alone_can_stop_mid_document(self):
        rows = await _run(_docs(10, 10), max_total_chunks=7)
        assert [len(_texts(rows, d)) for d in ("d0", "d1")] == [7, 0]

    async def test_random_total_cap_draws_within_the_budget(self):
        rows = await _run(
            _docs(30, 30),
            max_total_chunks=8,
            chunk_selection="random",
            chunk_sample_seed=1,
        )
        assert len(rows) == 8
        assert all(
            r["document_id"] == "d0" for r in rows
        )  # budget spent in document order

    async def test_kept_chunks_keep_full_build_ids(self):
        full = await _run(_docs(20))
        part = await _run(
            _docs(20),
            max_chunks_per_document=6,
            chunk_selection="random",
            chunk_sample_seed=5,
        )
        full_ids = {r["text"]: r["id"] for r in full}
        for r in part:
            assert r["id"] == full_ids[r["text"]]
            assert r["id"] == gen_sha512_hash({"text": r["text"]}, ["text"])
