import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from attrition.data import load_dataset  # noqa: E402
from attrition.train import train_bundle  # noqa: E402


@pytest.fixture(scope="session")
def frame():
    return load_dataset()


@pytest.fixture(scope="session")
def bundle(frame):
    """Small grids so the suite stays quick; the full search runs in scripts/train.py."""
    return train_bundle(frame, quick=True)


@pytest.fixture(scope="session")
def variant(bundle):
    return bundle["variants"]["without_sensitive"]
