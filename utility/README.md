# Utility package

Reusable algorithms and computation helpers for multi-target conformal
prediction. Install from the repository root with `python -m pip install .`.

| Module | Purpose |
| --- | --- |
| [`methods`](methods/README.md) | Conformal calibration and prediction regions |
| [`experiments`](experiments/README.md) | Data generation, fitting, prediction, and evaluation |
| `rectangle.py` | Rectangular regions, membership, side lengths, and volume |
| `conformal_utils.py` | Exact finite-sample conformal ranks and quantiles |
| `signed_geometry.py` | Geometry for signed residual scores |
| `tie_breaking.py` | Reproducible randomized ordering at equal scores |

The package has no repository-layout assumptions. Inputs and random seeds
are supplied through function arguments; importing modules performs no data
loading or model fitting.
