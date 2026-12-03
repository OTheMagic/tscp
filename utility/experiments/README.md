# Reusable computation helpers

This package separates data generation, fitting, residual construction,
calibration, and evaluation. Functions return arrays, fitted estimators, or
dictionaries. They accept caller-supplied data and explicit random seeds;
imports perform no computation or data access.

Public functions are exported from `utility.experiments`. Target arrays use
shape `(n, d)` for `n` observations and `d` targets. Fitting helpers also accept
one-dimensional targets.

| Module | Functions |
| --- | --- |
| `generation` | `make_multitarget_regression`, `make_multitarget_regression_dependent_noise`, `make_partial_heteroskedastic_regression`, `make_contaminated_regression`, `draw_matched_regression`, `draw_fitted_interval_stress_regression`, `draw_regression_splits` |
| `absolute` | `fit_point_model`, `predict_absolute_residuals`, `apply_absolute_method`, `evaluate_absolute_regions` |
| `quantile` | `fit_quantile_models`, `predict_quantile_intervals`, `quantile_scores`, `fit_residual_quantile_intervals`, `predict_residual_quantile_intervals`, `quantile_diagnostics`, `apply_quantile_method`, `evaluate_quantile_predictions` |
| `real` | `load_arff_dataset`, `prepare_real_data`, `split_real_data`, `make_real_estimator` |

`_evaluation.py` provides shared coverage and outcome-size summaries. Detailed
parameter contracts and returned fields are documented in each function.

## Absolute residuals

```python
import numpy as np
from utility.experiments import (
    draw_matched_regression, draw_regression_splits,
    fit_point_model, predict_absolute_residuals,
    apply_absolute_method, evaluate_absolute_regions,
)

data = draw_regression_splits(
    draw_matched_regression, coef=np.ones((2, 3)),
    n_train=100, n_cal=100, n_test=50,
    train_random_state=1, calibration_random_state=2, test_random_state=3,
)
model = fit_point_model(data["X_train"], data["y_train"])
_, cal_scores = predict_absolute_residuals(model, data["X_cal"], data["y_cal"])
predictions, test_scores = predict_absolute_residuals(
    model, data["X_test"], data["y_test"])
regions = apply_absolute_method(
    cal_scores, method="unscaled", alpha=0.1, n_test=len(test_scores))
metrics = evaluate_absolute_regions(regions, test_scores, point_predictions=predictions)
```

Supported absolute method names are `unscaled`, `ec`, `point_chr`, `gwc`
(`signed_gwc`), `envelope`, `tscp`, `bonferroni`, `naive`, `oracle`, and
`split_standardized`. Oracle parameters must be supplied independently.

## Quantile intervals

Fit lower and upper models with `fit_quantile_models`, predict with
`predict_quantile_intervals`, and construct signed scores with `quantile_scores`.
Scores are `max(lower - y, y - upper)` and can be negative inside an interval.
Pass calibration scores, calibration lengths, and actual test lengths to
`apply_quantile_method`, then use `evaluate_quantile_predictions` for coverage
and outcome lengths.

Quantile method names include the absolute methods above except `point_chr`,
plus `base`, `cqhr`, and the alias `tscp_signed`. Point CHR requires nonnegative
absolute residuals.

TSCP uses a fixed calibration domain by default and shares its final bounds
across test inputs. Select `tscp_mode="adaptive"` to recompute on each test
domain. Both modes use closed bounds and numerical tie perturbation; TSCP
rejects explicit secondary rank keys. `full_cell=True` selects exhaustive
verification instead of backward slab search.

## Data and metrics

`load_arff_dataset` reads only its explicit path or file object. The real-data
helpers provide cleaning and estimator defaults for stock, rf1/rf2, scm1d/scm20d,
student, energy, air, and crime. All data must be supplied by the caller.
Preprocessing is fitted on training rows only.

Evaluate inverted outcome regions rather than raw score-space volumes.
Empty predictions have zero lengths and volume. Log-volume summaries preserve
infinite values; when both positive and negative infinity occur, their mean
is undefined (`NaN`). See each evaluator's docstring for its returned fields.
