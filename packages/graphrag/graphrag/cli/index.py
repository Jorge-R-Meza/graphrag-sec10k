# Copyright (c) 2024 Microsoft Corporation.
# Licensed under the MIT License

"""CLI implementation of the index subcommand."""

import asyncio
import logging
import re
import sys
import warnings
from pathlib import Path

from graphrag_cache.cache_type import CacheType

import graphrag.api as api
from graphrag.callbacks.console_workflow_callbacks import ConsoleWorkflowCallbacks
from graphrag.config.enums import IndexingMethod
from graphrag.config.load_config import load_config
from graphrag.config.models.graph_rag_config import GraphRagConfig
from graphrag.index.validate_config import validate_config_names
from graphrag.utils.cli import redact

_VARIANT_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")

# Ignore warnings from numba
warnings.filterwarnings("ignore", message=".*NumbaDeprecationWarning.*")

logger = logging.getLogger(__name__)


def _register_signal_handlers():
    import signal

    def handle_signal(signum, _):
        # Handle the signal here
        logger.debug(f"Received signal {signum}, exiting...")  # noqa: G004
        for task in asyncio.all_tasks():
            task.cancel()
        logger.debug("All tasks cancelled. Exiting...")

    # Register signal handlers for SIGINT and SIGHUP
    signal.signal(signal.SIGINT, handle_signal)

    if sys.platform != "win32":
        signal.signal(signal.SIGHUP, handle_signal)


def index_cli(
    root_dir: Path,
    method: IndexingMethod,
    verbose: bool,
    cache: bool,
    dry_run: bool,
    skip_validation: bool,
    variant: str | None = None,
):
    """Run the pipeline with the given config."""
    config = load_config(root_dir=root_dir)
    if variant:
        apply_variant_suffix(config, variant)
        logger.info(
            "Indexing variant '%s': output=%s db_uri=%s reporting=%s",
            variant,
            config.output_storage.base_dir,
            config.vector_store.db_uri,
            config.reporting.base_dir,
        )
    _run_index(
        config=config,
        method=method,
        is_update_run=False,
        verbose=verbose,
        cache=cache,
        dry_run=dry_run,
        skip_validation=skip_validation,
    )


def apply_variant_suffix(config: GraphRagConfig, variant: str) -> None:
    """Suffix output, vector store, and reporting paths with ``_<variant>``.

    Mutates the config in place. The LLM cache and input paths are left alone
    so multiple variants share the cache and read from the same input docs.

    Raises ``ValueError`` if ``variant`` contains characters that would be
    unsafe as a path suffix.
    """
    if not _VARIANT_PATTERN.match(variant):
        msg = (
            f"Invalid variant '{variant}': must start with an alphanumeric "
            "character and contain only letters, digits, underscores, or "
            "hyphens."
        )
        raise ValueError(msg)

    suffix = f"_{variant}"
    old_output = config.output_storage.base_dir

    if old_output:
        config.output_storage.base_dir = f"{old_output}{suffix}"

    db_uri = config.vector_store.db_uri
    if db_uri and old_output and db_uri.startswith(old_output):
        # The new output base_dir is old_output + suffix (set above when
        # old_output was truthy). Reconstruct it from old_output directly so
        # type-checkers can see it's a concrete str, not Optional.
        config.vector_store.db_uri = f"{old_output}{suffix}{db_uri[len(old_output) :]}"
    elif db_uri:
        # db_uri lives outside the output dir; just append the suffix to the
        # leaf so two variants don't collide in the same lancedb folder.
        config.vector_store.db_uri = f"{db_uri}{suffix}"

    if config.reporting.base_dir and config.reporting.base_dir.strip():
        config.reporting.base_dir = f"{config.reporting.base_dir}{suffix}"


def update_cli(
    root_dir: Path,
    method: IndexingMethod,
    verbose: bool,
    cache: bool,
    skip_validation: bool,
):
    """Run the pipeline with the given config."""
    config = load_config(
        root_dir=root_dir,
    )

    _run_index(
        config=config,
        method=method,
        is_update_run=True,
        verbose=verbose,
        cache=cache,
        dry_run=False,
        skip_validation=skip_validation,
    )


def _run_index(
    config,
    method,
    is_update_run,
    verbose,
    cache,
    dry_run,
    skip_validation,
):
    # Configure the root logger with the specified log level
    from graphrag.logger.standard_logging import init_loggers

    # Initialize loggers and reporting config
    init_loggers(
        config=config,
        verbose=verbose,
    )

    if not cache:
        config.cache.type = CacheType.Noop

    if not skip_validation:
        validate_config_names(config)

    logger.info("Starting pipeline run. %s", dry_run)
    logger.info(
        "Using default configuration: %s",
        redact(config.model_dump()),
    )

    if dry_run:
        logger.info("Dry run complete, exiting...", True)
        sys.exit(0)

    _register_signal_handlers()

    outputs = asyncio.run(
        api.build_index(
            config=config,
            method=method,
            is_update_run=is_update_run,
            callbacks=[ConsoleWorkflowCallbacks(verbose=verbose)],
            verbose=verbose,
        )
    )
    encountered_errors = any(output.error is not None for output in outputs)

    sys.exit(1 if encountered_errors else 0)
