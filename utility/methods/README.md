# Conformal prediction methods

Calibration algorithms accept scores with shape `(n, d)`, where `n` is the
number of calibration observations and `d` the number of targets. Model
fitting is separate. Public methods are exported from `utility.methods`.

| API | Purpose |
| --- | --- |
| `TSCPCalibration`, `tscp_prediction` | Cached transformations and regional refinement |
| `EnvelopeCalibration`, `envelope_prediction` | Signed-score envelope regions |
| `gwc_prediction` | Global worst-case calibration |
| `unscaled_prediction` | Calibration of row maxima |
| `EmpiricalCopula`, `empirical_copula_prediction` | Empirical marginal ranks and copula calibration |
| `data_spliting_CHR_prediction` | Split calibration for absolute-residual hyperrectangles |
| `cqhr_adjustments` | Quantile hyperrectangle adjustments |
| `bonferroni_prediction` | Coordinatewise calibration with a Bonferroni allocation |
| `naive_prediction` | Standardization estimated on the calibration sample |
| `data_splitting_oracle_prediction` | Calibration with supplied population mean and scale |
| `data_splitting_standardized_prediction` | Separate shape and calibration splits |

`utility.methods.shape_template` additionally provides a split shape-template
baseline. Its source includes the upstream attribution and license notice.

## Regions and domains

Most methods return a `Rectangle` or a subclass with `lower`, `upper`,
`upper_closed`, `empty`, `contains`, `contain_points`, `length_along_dimensions`, and
`volume`. CQHR returns a `CQHRResult` with per-test adjustments and membership
helpers. See individual docstrings for exact signatures.

Point CHR requires nonnegative absolute residuals. Signed-score methods accept
finite scores of either sign. Supply `lower=0` for an absolute-score domain,
`lower=-test_interval_widths/2` for an attainable signed-score domain, or
`lower=-np.inf` when no finite lower bound is available. Calibration scores
are not clipped to the test domain.

An upper bound below the lower bound, or equal to a lower bound at an open
upper face, gives an empty region. Empty regions reject all candidates and
have zero lengths and volume. A score-space volume is generally different
from the volume obtained after inverting scores to outcome intervals.

## TSCP

```python
import numpy as np
from utility.methods import TSCPCalibration

scores = np.random.default_rng(42).normal(size=(20, 2))
calibration = TSCPCalibration(scores, alpha=0.1)
fixed = calibration.predict()
adaptive = calibration.predict(lower=0, mode="adaptive")
benchmark = calibration.predict(full_cell=True)
```

The default `mode="fixed"` refines once on the fixed domain and reuses the
same final upper bounds for subsequent predictions. Its default domain lower
bound is negative infinity. Supplying a different lower bound in fixed mode
raises an error. Slab and exhaustive full-cell results are cached separately.

In adaptive mode, `lower` defines the test-specific domain. The coarse
quantile and upper bounds are recomputed before refinement, while the original
calibration transformation cache is reused. Each region records its `mode`,
`q_global`, and `global_upper` diagnostics.

TSCP uses reproducible small numerical perturbations for ties and closed final
bounds. It does not use the secondary keys described below. Infinite conformal
ranks yield the entire attainable domain.

## Ranks and ties

The conformal rank is `ceil((n + 1) * (1 - alpha))`; ranks above `n` yield an
infinite cutoff. Decimal probabilities are evaluated exactly with
`Fraction(str(alpha))`. Pass a `Fraction` directly when an exact rational
probability is intended. Empirical copula uses an empirical common-level search.

Methods other than TSCP resolve rank ties by lexicographically comparing
`(numeric value, independent uniform key)`. Numeric values always take
precedence; keys affect exact equality only. No numerical jitter is added to
these scores. Supplied keys must lie in `[0, 1)`, and coverage arguments require
independent uniform calibration and test keys.

| Method | Where secondary keys are used |
| --- | --- |
| Unscaled | Row maxima |
| Empirical copula | Marginal ranks and inverse boundaries |
| Point CHR | Shape-split quantiles and independent calibration excess maxima |
| CQHR | Rescaled row maxima |
| GWC / Envelope | Global and regional supremum scores |
| Bonferroni | Marginal quantiles |
| Standardized methods | Standardized row maxima |

A region fixes randomness for one test observation. Its membership methods
honor open upper faces; bare `point <= upper` comparisons discard randomized
boundary behavior. Reuse calibration keys across test observations and draw
independent test keys. Repeated convenience calls with the same integer seed
repeat their keys; use explicit keys or a shared generator when needed.

Raw coordinate ties in GWC and Envelope remain numerically equal. Distinct
numeric knots define geometric cells; secondary keys do not create extra cells.
