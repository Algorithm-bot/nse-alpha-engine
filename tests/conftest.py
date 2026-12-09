"""Pytest configuration and shared fixtures."""
import numpy as np
import pandas as pd
import pytest


@pytest.fixture(scope="session")
def rng_seed():
    """Fixed random seed for reproducibility."""
    return 42


@pytest.fixture(scope="session")
def synthetic_data(rng_seed):
    """Generate synthetic OHLCV data for testing."""
    from tests.synthetic import generate_synthetic_ohlcv
    return generate_synthetic_ohlcv(seed=rng_seed)