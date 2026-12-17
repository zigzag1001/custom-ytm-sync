"""Shared pytest configuration for the ytm-sync test suite.

Owned by QA.  Keeps the integration helpers importable and exposes a couple of
small fixtures that are harmless for unit tests as well.  All integration
tests use ``tmp_path``/``--basetemp`` only; nothing is written to the repo root.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_INTEGRATION_DIR = Path(__file__).resolve().parent / "integration"
if str(_INTEGRATION_DIR) not in sys.path:
    sys.path.insert(0, str(_INTEGRATION_DIR))


@pytest.fixture
def repo_root() -> Path:
    return _REPO_ROOT


@pytest.fixture
def fake_clock():
    from fakes import FakeClock

    return FakeClock()
