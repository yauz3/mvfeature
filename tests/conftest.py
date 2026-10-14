import numpy as np
import pytest
from sklearn.datasets import make_classification


@pytest.fixture(scope="session")
def toy():
    X, y = make_classification(n_samples=360, n_features=60, n_informative=8, n_redundant=20,
                               weights=[0.75, 0.25], random_state=0)
    groups = np.repeat(np.arange(60), 6)
    return X[:240], y[:240], groups[:240], X[240:], y[240:]


@pytest.fixture(scope="session")
def blocks():
    """4 blocks of 10 strongly correlated features + 10 independent noise features."""
    rng = np.random.default_rng(1)
    n = 300
    latent = rng.normal(size=(n, 4))
    cols = [latent[:, [b]] + 0.3 * rng.normal(size=(n, 10)) for b in range(4)]
    X = np.hstack(cols + [rng.normal(size=(n, 10))])
    y = (latent[:, 0] + latent[:, 1] + 0.5 * rng.normal(size=n) > 0).astype(int)
    truth = np.repeat(np.arange(4), 10)
    return X, y, truth
