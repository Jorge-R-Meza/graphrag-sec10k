# Copyright (C) 2026 Microsoft

"""Workflow-level smoke for scoped_facts through extract_graph.

The mock model emits the same graph for every chunk, and the fixture has
a single document, so identical fragments dedup to one and summarization
passes through — this exercises the scoped wiring (label map, prompt
selection, scoped wrapper, document_ids derivation) end to end without
claims. Claims behavior is covered by the unit suite.
"""

from graphrag.index.workflows.extract_graph import run_workflow

from tests.unit.config.utils import get_default_graphrag_config

from .test_extract_graph import (
    MOCK_LLM_ENTITY_RESPONSES,
    MOCK_LLM_SUMMARIZATION_RESPONSES,
)
from .util import (
    create_test_context,
)


async def test_extract_graph_scoped_facts():
    context = await create_test_context(
        storage=["text_units", "documents"],
    )

    config = get_default_graphrag_config()
    config.completion_models["default_completion_model"].type = "mock"
    config.completion_models[
        "default_completion_model"
    ].mock_responses = MOCK_LLM_ENTITY_RESPONSES

    summarize_llm_settings = config.get_completion_model_config(
        config.summarize_descriptions.completion_model_id
    ).model_dump()
    summarize_llm_settings["type"] = "mock"
    summarize_llm_settings["mock_responses"] = MOCK_LLM_SUMMARIZATION_RESPONSES
    config.summarize_descriptions.max_input_tokens = 1000
    config.summarize_descriptions.max_length = 100

    config.scoped_facts.enabled = True

    await run_workflow(config, context)

    nodes_actual = await context.output_table_provider.read_dataframe("entities")
    edges_actual = await context.output_table_provider.read_dataframe("relationships")

    # phase A provenance rides along when the flag is on
    assert "document_ids" in nodes_actual.columns
    assert "document_ids" in edges_actual.columns
    assert all(len(docs) == 1 for docs in nodes_actual["document_ids"])

    # identical mock fragments dedup to one -> verbatim passthrough
    assert nodes_actual["description"].to_numpy()[0] == "Company_A is a test company"

    # no conflicts in a single-document fixture -> no covariates written
    assert not await context.output_table_provider.has("covariates")
