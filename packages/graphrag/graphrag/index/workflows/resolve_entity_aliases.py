# Copyright (c) 2024 Microsoft Corporation.
# Licensed under the MIT License

"""Workflow that merges duplicate entities into a canonical node."""

import logging
from pathlib import Path

from graphrag.config.models.graph_rag_config import GraphRagConfig
from graphrag.data_model.data_reader import DataReader
from graphrag.index.operations.resolve_entity_aliases import (
    load_alias_mapping,
    resolve_entity_aliases,
)
from graphrag.index.typing.context import PipelineRunContext
from graphrag.index.typing.workflow import WorkflowFunctionOutput

logger = logging.getLogger(__name__)


async def run_workflow(
    config: GraphRagConfig,
    context: PipelineRunContext,
) -> WorkflowFunctionOutput:
    """Merge duplicate entities into canonical nodes using the configured alias mapping."""
    logger.info("Workflow started: resolve_entity_aliases")
    alias_config = config.resolve_entity_aliases
    if not alias_config.enabled:
        logger.info("resolve_entity_aliases is disabled; skipping")
        return WorkflowFunctionOutput(result=None)

    if not alias_config.mapping_file:
        logger.info(
            "resolve_entity_aliases is enabled but no mapping_file is set; skipping"
        )
        return WorkflowFunctionOutput(result=None)

    mapping_path = Path(alias_config.mapping_file)
    if not mapping_path.is_file():
        logger.warning(
            "resolve_entity_aliases mapping file not found at %s; skipping",
            mapping_path,
        )
        return WorkflowFunctionOutput(result=None)

    alias_to_canonical = load_alias_mapping(mapping_path)
    if not alias_to_canonical:
        logger.info("resolve_entity_aliases mapping file is empty; skipping")
        return WorkflowFunctionOutput(result=None)

    reader = DataReader(context.output_table_provider)
    entities = await reader.entities()
    relationships = await reader.relationships()

    before_entities = len(entities)
    before_relationships = len(relationships)

    merged_entities, merged_relationships = resolve_entity_aliases(
        entities, relationships, alias_to_canonical
    )

    logger.info(
        "resolve_entity_aliases: entities %d -> %d, relationships %d -> %d",
        before_entities,
        len(merged_entities),
        before_relationships,
        len(merged_relationships),
    )

    await context.output_table_provider.write_dataframe("entities", merged_entities)
    await context.output_table_provider.write_dataframe(
        "relationships", merged_relationships
    )

    logger.info("Workflow completed: resolve_entity_aliases")
    return WorkflowFunctionOutput(
        result={
            "entities": merged_entities,
            "relationships": merged_relationships,
        }
    )
