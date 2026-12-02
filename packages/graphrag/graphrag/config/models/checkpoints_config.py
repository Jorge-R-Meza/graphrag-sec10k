# Copyright (c) 2024 Microsoft Corporation.
# Licensed under the MIT License

"""Parameterization settings for the pickle-checkpoint recovery layer."""

from pydantic import BaseModel, Field

from graphrag.config.defaults import graphrag_config_defaults


class CheckpointsConfig(BaseModel):
    """Configuration section for per-item pickle checkpoints (crash recovery)."""

    enabled: bool = Field(
        description=(
            "Persist each completed extraction/summarization item as a pickle "
            "so a run interrupted mid-stage (endpoint disconnect, token "
            "expiry) resumes from the last completed item instead of "
            "re-sending the stage. Disabling removes the recovery layer; the "
            "JSON LLM response cache still applies."
        ),
        default=graphrag_config_defaults.checkpoints.enabled,
    )
    dir: str | None = Field(
        description=(
            "Base directory for checkpoint files. Wins over the "
            "GRAPHRAG_CHECKPOINT_DIR environment variable; the default None "
            "falls back to that variable and then to the system temp "
            "directory."
        ),
        default=graphrag_config_defaults.checkpoints.dir,
    )
