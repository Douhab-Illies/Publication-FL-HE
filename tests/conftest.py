import pytest

from flhe.config import load_config
from flhe.data import DEFAULT_CSV, load


@pytest.fixture(scope="session")
def config():
    return load_config()


@pytest.fixture(scope="session")
def data(config):
    if not DEFAULT_CSV.exists():
        pytest.skip("dataset missing: run `flhe download`")
    return load(config.seed, config.test_size)
