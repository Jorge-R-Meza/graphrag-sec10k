# Copyright (c) 2024 Microsoft Corporation.
# Licensed under the MIT License

import pytest


def pytest_addoption(parser):
    parser.addoption(
        "--run_slow", action="store_true", default=False, help="run slow tests"
    )


@pytest.fixture(autouse=True)
def _isolated_pickle_checkpoints(monkeypatch, tmp_path):
    """Point Layer-3 pickle checkpoints at a per-test directory.

    Without this, pipeline-running tests would persist checkpoints in the real
    system temp dir and silently resume from them on the next test run,
    skipping model calls the test asserts on.
    """
    monkeypatch.setenv("GRAPHRAG_CHECKPOINT_DIR", str(tmp_path / "ckpts"))
