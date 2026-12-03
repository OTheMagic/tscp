# Transductively Standardized Conformal Prediction (TSCP)

A standalone Python package for transductively standardized conformal prediction method and methods used for comparisons in the [`Interpretable Multivariate Conformal Prediction with Fast Transductive Standardization`](\url{https://arxiv.org/abs/2512.15383}).

## Installation

Requires Python 3.10 or newer.

```bash
python -m pip install .
```

NumPy, SciPy, pandas, and scikit-learn are installed as dependencies.
For the optional rectangle plotting methods, install `".[plot]"` instead.

## Quick start

```python
import numpy as np
from utility.methods import unscaled_prediction

rng = np.random.default_rng(42)
calibration_scores = np.abs(rng.normal(size=(100, 3)))
region = unscaled_prediction(calibration_scores, alpha=0.1)

print(region.lower, region.upper)
print(region.contain_points(np.array([[0.5, 0.5, 0.5]])))
```

Calibration scores have shape `(observations, targets)`. Region objects expose
membership, bounds, side lengths, and volume. Use the fitting and evaluation
helpers when converting score regions back into prediction intervals.

## Package contents

- [`utility.methods`](utility/methods/README.md): TSCP, Envelope, empirical
  copula, Point CHR, CQHR, GWC, and calibration baselines.
- [`utility.experiments`](utility/experiments/README.md): data generation,
  model fitting, residual construction, calibration adapters, and evaluation.
- [`utility`](utility/README.md): shared rectangle geometry, conformal ranks,
  and tie handling.

Functions accept arrays, estimators, or explicit input paths. Imports do not
load datasets, train models, or run experiments.

## Tests

```bash
python -m pip install ".[test]"
python -m pytest
```

Tests use synthetic fixtures and temporary files. They require no downloaded
datasets or external study files.
