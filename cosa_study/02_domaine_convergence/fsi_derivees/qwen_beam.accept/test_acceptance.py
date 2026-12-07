"""Hidden acceptance tests: compare the delivered code with an INDEPENDENT reference (scipy, scikit-learn,
numpy.linalg, an existing validated implementation, finite differences), never with values derived by hand
from the same formulas as the task."""
import os
import sys

import numpy as np

sys.path.insert(0, os.environ["QWEN_AGENT_WORKDIR"])
import module  # noqa: E402  (the delivered module)

rng = np.random.default_rng(0)


def test_matches_reference():
    x = rng.uniform(-1, 1, (10, 2))
    np.testing.assert_allclose(module.f(x), reference_f(x), rtol=1e-8)


def test_gradient_finite_differences():
    x, h = rng.uniform(-1, 1, 3), 1e-6
    fd = [(module.value(x + h * e) - module.value(x - h * e)) / (2 * h) for e in np.eye(3)]
    np.testing.assert_allclose(module.gradient(x), fd, rtol=1e-5)
