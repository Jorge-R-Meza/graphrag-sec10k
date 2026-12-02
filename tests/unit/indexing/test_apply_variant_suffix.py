# Copyright (c) 2024 Microsoft Corporation.
# Licensed under the MIT License

"""Tests for the index CLI variant-suffix helper."""

import pytest
from graphrag.cli.index import apply_variant_suffix
from graphrag.config.models.graph_rag_config import GraphRagConfig

from tests.unit.config.utils import (
    DEFAULT_COMPLETION_MODELS,
    DEFAULT_EMBEDDING_MODELS,
)


def _config() -> GraphRagConfig:
    return GraphRagConfig(
        completion_models=DEFAULT_COMPLETION_MODELS,  # type: ignore[arg-type]
        embedding_models=DEFAULT_EMBEDDING_MODELS,  # type: ignore[arg-type]
    )


def test_suffixes_output_storage_base_dir():
    config = _config()
    original_output = config.output_storage.base_dir
    apply_variant_suffix(config, "a")
    assert config.output_storage.base_dir == f"{original_output}_a"


def test_keeps_db_uri_inside_variant_output_dir_when_originally_nested():
    config = _config()
    original_output = config.output_storage.base_dir
    # By default the lancedb path is inside the output dir; the helper should
    # rewrite the db_uri so it stays inside the variant output dir.
    assert original_output is not None
    original_db_uri = config.vector_store.db_uri
    assert original_db_uri is not None
    assert original_db_uri.startswith(original_output)

    apply_variant_suffix(config, "b")
    db_uri = config.vector_store.db_uri
    assert db_uri is not None
    assert db_uri.startswith(f"{original_output}_b")
    assert db_uri.endswith("lancedb")


def test_suffixes_db_uri_leaf_when_outside_output_dir():
    config = _config()
    config.vector_store.db_uri = "/tmp/external-vectors"
    apply_variant_suffix(config, "a")
    assert config.vector_store.db_uri == "/tmp/external-vectors_a"


def test_suffixes_reporting_base_dir():
    config = _config()
    original_reporting = config.reporting.base_dir
    apply_variant_suffix(config, "exp1")
    assert config.reporting.base_dir == f"{original_reporting}_exp1"


def test_cache_path_is_not_modified():
    config = _config()
    cache_storage = config.cache.storage
    assert cache_storage is not None
    original_cache = cache_storage.base_dir
    apply_variant_suffix(config, "a")
    after_storage = config.cache.storage
    assert after_storage is not None
    assert after_storage.base_dir == original_cache


def test_input_path_is_not_modified():
    config = _config()
    original_input = config.input_storage.base_dir
    apply_variant_suffix(config, "a")
    assert config.input_storage.base_dir == original_input


def test_rejects_invalid_variant_names():
    config = _config()
    for bad in ("", "../escape", "with space", "-leading-hyphen"):
        with pytest.raises(ValueError, match="Invalid variant"):
            apply_variant_suffix(config, bad)


def test_accepts_alphanumeric_and_hyphen_and_underscore():
    config = _config()
    apply_variant_suffix(config, "v1_with-suffix")
    output_dir = config.output_storage.base_dir
    assert output_dir is not None
    assert output_dir.endswith("_v1_with-suffix")
