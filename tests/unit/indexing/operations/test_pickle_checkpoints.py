# Copyright (C) 2026 Microsoft Corporation.
# Licensed under the MIT License

"""Tests for Layer-3 pickle checkpoints (mid-stage disconnect recovery).

Covers the shared checkpoint utilities plus resume behavior in the two-phase
extract_graph operation and the description summarizer: a re-run over the same
corpus + config must serve completed items from checkpoints (zero model
calls), while any config change must invalidate them.
"""

from typing import ClassVar
from unittest.mock import Mock

import pandas as pd
from graphrag.callbacks.noop_workflow_callbacks import NoopWorkflowCallbacks
from graphrag.config.enums import AsyncType
from graphrag.index.operations.extract_graph.extract_graph import extract_graph
from graphrag.index.operations.extract_graph.strategies.two_phase import (
    config_fingerprint,
)
from graphrag.index.operations.summarize_descriptions.summarize_descriptions import (
    summarize_descriptions,
    summarize_descriptions_scoped,
)
from graphrag.index.utils.pickle_checkpoints import (
    checkpoint_dir,
    configure_checkpoints,
    load_checkpoint,
    safe_name,
    write_checkpoint,
)


class TestCheckpointUtils:
    """Behavior of the shared pickle-checkpoint helpers."""

    def test_roundtrip(self, monkeypatch, tmp_path):
        monkeypatch.setenv("GRAPHRAG_CHECKPOINT_DIR", str(tmp_path))
        path = checkpoint_dir("root", "key") / "item.pkl"
        write_checkpoint(path, {"a": 1})
        assert load_checkpoint(path) == {"a": 1}
        # no stray .tmp left behind
        assert list(path.parent.glob("*.tmp")) == []

    def test_missing_and_corrupt_files_load_as_none(self, monkeypatch, tmp_path):
        monkeypatch.setenv("GRAPHRAG_CHECKPOINT_DIR", str(tmp_path))
        path = checkpoint_dir("root", "key") / "item.pkl"
        assert load_checkpoint(path) is None
        path.write_bytes(b"not a pickle")
        assert load_checkpoint(path) is None

    def test_safe_name_distinguishes_sanitized_collisions(self):
        # Two ids that sanitize to the same readable prefix must not collide.
        assert safe_name("a/b") != safe_name("a|b")

    def test_env_var_overrides_temp_dir(self, monkeypatch, tmp_path):
        monkeypatch.setenv("GRAPHRAG_CHECKPOINT_DIR", str(tmp_path))
        assert checkpoint_dir("root", "key").parent.parent == tmp_path


ENTITY_RESPONSE = '("entity"<|>A<|>ORG<|>a)'
REL_RESPONSE = '("entity"<|>B<|>ORG<|>b)\n##\n("relationship"<|>A<|>B<|>linked<|>5)'
TEXT_UNITS = pd.DataFrame({"id": ["tu1", "tu2"], "text": ["alpha", "beta"]})


def _extraction_model():
    """Mock model answering phase-1 prompts with entities, phase-2 with rels."""
    model = Mock()
    calls = {"n": 0}

    async def completion_async(messages, **kwargs):  # noqa: RUF029 -- awaitable mock
        calls["n"] += 1
        text = messages[0]["content"]
        content = ENTITY_RESPONSE if text.startswith("P1") else REL_RESPONSE
        return Mock(content=content)

    model.completion_async = completion_async
    return model, calls


async def _run_two_phase(model, relationship_prompt="P2 {entity_list} {input_text}"):
    return await extract_graph(
        text_units=TEXT_UNITS,
        callbacks=NoopWorkflowCallbacks(),
        text_column="text",
        id_column="id",
        model=model,
        prompt="P1 {input_text}",
        entity_types=["org"],
        max_gleanings=0,
        num_threads=2,
        async_type=AsyncType.AsyncIO,
        two_phase=True,
        relationship_prompt=relationship_prompt,
        relationship_passes=1,
        phase1_entities_only=True,
    )


class TestExtractGraphResume:
    """Two-phase extraction resumes from per-chunk checkpoints."""

    async def test_second_run_makes_no_model_calls(self, monkeypatch, tmp_path):
        monkeypatch.setenv("GRAPHRAG_CHECKPOINT_DIR", str(tmp_path))

        model, calls = _extraction_model()
        entities, relationships = await _run_two_phase(model)
        assert calls["n"] == 4  # 2 chunks x (phase 1 + phase 2)
        assert set(entities["title"]) == {"A", "B"}
        assert len(relationships) == 1

        model2, calls2 = _extraction_model()
        entities2, relationships2 = await _run_two_phase(model2)
        assert calls2["n"] == 0  # everything restored from checkpoints
        assert set(entities2["title"]) == {"A", "B"}
        assert len(relationships2) == 1

    async def test_config_change_invalidates_checkpoints(self, monkeypatch, tmp_path):
        monkeypatch.setenv("GRAPHRAG_CHECKPOINT_DIR", str(tmp_path))

        model, calls = _extraction_model()
        await _run_two_phase(model)
        assert calls["n"] == 4

        # A different relationship prompt is a different config fingerprint:
        # nothing may be reused, not even phase 1.
        model2, calls2 = _extraction_model()
        await _run_two_phase(
            model2, relationship_prompt="P2b {entity_list} {input_text}"
        )
        assert calls2["n"] == 4


class TestSummarizeDescriptionsResume:
    """Description summarization resumes from per-item checkpoints."""

    @staticmethod
    def _model():
        model = Mock()
        calls = {"n": 0}

        async def completion_async(messages, **kwargs):  # noqa: RUF029 -- awaitable mock
            calls["n"] += 1
            return Mock(content="summary")

        model.completion_async = completion_async
        model.tokenizer = Mock()
        model.tokenizer.num_tokens = lambda s: len(s)
        return model, calls

    @staticmethod
    async def _run(model):
        entities = pd.DataFrame({"title": ["A"], "description": [["x", "y"]]})
        relationships = pd.DataFrame({
            "source": pd.Series(dtype=str),
            "target": pd.Series(dtype=str),
            "description": pd.Series(dtype=object),
        })
        return await summarize_descriptions(
            entities_df=entities,
            relationships_df=relationships,
            callbacks=NoopWorkflowCallbacks(),
            model=model,
            max_summary_length=100,
            max_input_tokens=1000,
            prompt="{entity_name} {description_list} {max_length}",
            num_threads=2,
        )

    async def test_second_run_makes_no_model_calls(self, monkeypatch, tmp_path):
        monkeypatch.setenv("GRAPHRAG_CHECKPOINT_DIR", str(tmp_path))

        model, calls = self._model()
        entity_descriptions, _ = await self._run(model)
        assert calls["n"] == 1
        assert entity_descriptions.iloc[0]["description"] == "summary"

        model2, calls2 = self._model()
        entity_descriptions2, _ = await self._run(model2)
        assert calls2["n"] == 0
        assert entity_descriptions2.iloc[0]["description"] == "summary"


class TestScopedSummarizeFailureIsRetried:
    """A failed scoped summary call must not be frozen as a checkpoint."""

    @staticmethod
    def _model(fail: bool):
        model = Mock()
        calls = {"n": 0}

        async def completion_async(messages, **kwargs):  # noqa: RUF029 -- awaitable mock
            calls["n"] += 1
            if fail:
                msg = "endpoint down"
                raise RuntimeError(msg)
            return Mock(content="summary")

        model.completion_async = completion_async
        model.tokenizer = Mock()
        model.tokenizer.num_tokens = lambda s: len(s)
        return model, calls

    @staticmethod
    async def _run(model):
        entities = pd.DataFrame({
            "title": ["A"],
            "description": [["x", "y"]],
            "text_unit_ids": [["t1", "t2"]],
        })
        relationships = pd.DataFrame({
            "source": ["A"],
            "target": ["B"],
            "description": [["p", "q"]],
            "text_unit_ids": [["t1", "t2"]],
            "weight": [2.0],
        })
        return await summarize_descriptions_scoped(
            entities_df=entities,
            relationships_df=relationships,
            callbacks=NoopWorkflowCallbacks(),
            model=model,
            max_summary_length=100,
            max_input_tokens=10_000,
            prompt="{entity_name} {fragment_list} {relationship_list} {max_length}",
            num_threads=2,
            text_unit_document_labels={"t1": "Doc A", "t2": "Doc B"},
        )

    async def test_fallback_is_not_checkpointed(self, monkeypatch, tmp_path):
        monkeypatch.setenv("GRAPHRAG_CHECKPOINT_DIR", str(tmp_path))

        # First run: every call fails, so each item gets the fragment fallback.
        broken, broken_calls = self._model(fail=True)
        entity_descriptions, relationship_descriptions, _ = await self._run(broken)
        assert broken_calls["n"] == 2
        assert entity_descriptions.iloc[0]["description"] == "[Doc A] x [Doc B] y"
        assert relationship_descriptions.iloc[0]["description"] == "[Doc A] p [Doc B] q"
        assert list(tmp_path.rglob("*.pkl")) == []

        # Resume with a working endpoint: both items are asked again.
        working, working_calls = self._model(fail=False)
        entity_descriptions, relationship_descriptions, _ = await self._run(working)
        assert working_calls["n"] == 2
        assert entity_descriptions.iloc[0]["description"] == "summary"
        assert relationship_descriptions.iloc[0]["description"] == "summary"

        # And a third run is served from the checkpoints the good run wrote.
        again, again_calls = self._model(fail=False)
        await self._run(again)
        assert again_calls["n"] == 0


class TestCheckpointConfig:
    """The checkpoints config section: enabled toggle, dir override."""

    def test_disabled_skips_write_and_load(self, monkeypatch, tmp_path):
        monkeypatch.setenv("GRAPHRAG_CHECKPOINT_DIR", str(tmp_path))
        try:
            configure_checkpoints(enabled=False)
            path = checkpoint_dir("graphrag_test", "k") / "item.pkl"
            write_checkpoint(path, {"a": 1})
            assert not path.exists()
            # even a file placed on disk is ignored while disabled
            configure_checkpoints(enabled=True)
            write_checkpoint(path, {"a": 1})
            configure_checkpoints(enabled=False)
            assert load_checkpoint(path) is None
        finally:
            configure_checkpoints(enabled=True)

    def test_config_dir_wins_over_env(self, monkeypatch, tmp_path):
        env_dir = tmp_path / "env"
        cfg_dir = tmp_path / "cfg"
        monkeypatch.setenv("GRAPHRAG_CHECKPOINT_DIR", str(env_dir))
        try:
            configure_checkpoints(enabled=True, base_dir=str(cfg_dir))
            d = checkpoint_dir("graphrag_test", "k")
            assert str(d).startswith(str(cfg_dir))
        finally:
            configure_checkpoints(enabled=True)


class TestConfigFingerprint:
    """Pin the checkpoint config fingerprint.

    The fingerprint keys every pickle checkpoint: if these assertions fail,
    a change to the fingerprint dict's keys or value spellings has orphaned
    all in-flight checkpoints. That can be a deliberate choice (a new knob
    that changes extraction output MUST be added), but never a refactoring
    accident — update the pinned values only when the change is intentional.
    """

    _KNOBS: ClassVar[dict] = {
        "entity_types": ["organization", "person"],
        "variant": "v4_clean_inferred",
        "entity_prompt": "ENTITY {input_text}",
        "relationship_prompt": "REL {input_text}",
        "max_gleanings": 1,
        "relationship_passes": 2,
        "inline_endpoint_classification": True,
        "phase1_entities_only": True,
        "pass_entity_list": True,
        "stateless_gleanings": False,
    }

    def test_pinned_with_filer_map(self):
        fp = config_fingerprint(
            **self._KNOBS, self_reference_map={"c1": "SKYWORKS SOLUTIONS"}
        )
        assert fp == "46a1ad4b"

    def test_pinned_without_filer_map(self):
        fp = config_fingerprint(**self._KNOBS, self_reference_map=None)
        assert fp == "78bcecd8"

    def test_any_knob_change_alters_fingerprint(self):
        base = config_fingerprint(**self._KNOBS)
        for key, changed in [
            ("variant", "v5"),
            ("relationship_passes", 3),
            ("inline_endpoint_classification", False),
            ("stateless_gleanings", True),
            ("entity_list_max", 600),
            ("entity_list_embedder", "BAAI/bge-m3"),
            ("merge_name_variants", True),
        ]:
            fp = config_fingerprint(**{**self._KNOBS, key: changed})
            assert fp != base, key
