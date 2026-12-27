import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


@pytest.fixture
def market_data():
    from tailfactor.data import RAW, RAW_HASHES

    if not all((RAW / name).exists() for name in RAW_HASHES):
        pytest.skip("The licensed price data are not available")
