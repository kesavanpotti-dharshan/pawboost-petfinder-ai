import pytest

from pawboost.synthetic import write_synthetic


@pytest.fixture(scope="session")
def fake_data(tmp_path_factory):
    return write_synthetic(tmp_path_factory.mktemp("data"))
