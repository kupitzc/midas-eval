from __future__ import annotations

import logging

import pytest

import hibayes_midas  # noqa: F401  (registers components)


def pytest_addoption(parser):
    parser.addoption("--runslow", action="store_true", default=False, help="also run tests that fit models")


def pytest_collection_modifyitems(config, items):
    if config.getoption("--runslow"):
        return
    skip = pytest.mark.skip(reason="slow test: run with --runslow")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(autouse=True)
def isolated_logging(tmp_path_factory, monkeypatch):
    """Keep HiBayES session logs out of the user's log directory."""
    monkeypatch.setenv("HIBAYES_LOG_DIR", str(tmp_path_factory.mktemp("logs")))
    root = logging.getLogger()
    handlers, level = root.handlers[:], root.level
    yield
    from hibayes.utils.logger import close_session_log

    close_session_log()
    root.handlers[:] = handlers
    root.setLevel(level)
