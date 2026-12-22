import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import pytest

from tinygpt.training import set_seed


@pytest.fixture(autouse=True)
def _seed():
    set_seed(1234)
