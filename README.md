# Magnification rank instability in histopathology

Score-level reference implementation for **Quantifying Patient-Pair Rank
Instability Under Simulated Magnification Dropout in Histopathology**.

The model and the patients stay fixed. Which positive-negative pairs change
order when the available magnifications change? The audit integrates over
all supported pattern assignments, including two within-condition redraw
controls.

## Run the synthetic example

Python 3.10+ and NumPy:

```sh
python -m pip install -r requirements.txt
python audit.py --budget 0.60
python -m unittest -v
```

The four synthetic patients have shared and differing AUCs of 0.625. Gains
and losses each account for 18.75% of comparisons. The overall reversal rate
is 37.5%, the mean redraw rate is 25%, and the mean squared shift is 0.125.
These are illustrative values, not cohort results.

## Inputs

Run `python audit.py input.npz --budget 0.60` for one fit and one test fold.
The NPZ must contain three numeric arrays:

- `y`: one binary label per patient, with both classes represented.
- `scores`: patients by patterns, positive minus negative logits. Use the
  same patient order, fields and fitted model across columns.
- `q`: probability of each column under the common simulated policy.
  At least two patterns need positive mass for the pair audit.

`independent_policy(k, dropout)` returns all nonempty subsets of zero-based
scale indices, ordered by size then lexicographically, and their probabilities.
An empty draw restores one uniformly sampled magnification. Setting dropout
to 1 implements the uniform single-magnification control. The full-input
reference is the last diagonal entry of `auc_by_pattern(y, scores)` in this order.

## Reading the output

- `auc`: worst fixed subset, shared, differing and mixed-policy AUC.
  Assignment weights are products of pattern probabilities, conditioned
  on equal or different patterns for the two conditional AUCs.
- `strict_improved` and `strict_worsened` use the same weighted denominator.
  Without ties, their sum is the reversal rate and their difference is
  cross minus same AUC. Conditional correction and flip rates instead divide
  by the initially incorrect and correct fractions, respectively.
- `shared_control_strict_reversed` and `cross_control_strict_reversed`
  use independent draws within each condition. Without ties, subtracting
  their mean from the total reversal rate gives `mean_squared_pair_shift`
  (Eq. 5). The AUC-based bound and fraction of that bound describe the
  redraw mean, not the total reversal rate.
- AUC gives ties half credit. `state_changed` includes transitions involving
  ties. If either condition has ties, binary-only ratios and bounds are
  omitted and the shift is unavailable. Undefined ratios are null.
- `--budget` adds the fraction actually reviewed and expected turnover between
  independent lists of size ceil(budget times patient count). Inclusion
  probabilities use exact Poisson-binomial recursion. Two-way ties split
  equally; higher-order ties are unsupported for partial lists.

All output rates are fractions. The script does not export patient rows.

## Multiple fits

`bootstrap_audit(folds, q)` takes disjoint test folds of
`(patient_ids, y, scores[fit, patient, pattern])`. It shares patient weights
across fits, uses within-fold comparisons only, and reports pointwise
percentile intervals conditional on fixed models. To obtain ratios from
pooled point estimates, call `summarize({k: v["estimate"] for k, v in
result["metrics"].items()})`; do not average per-fit ratios.

`compare_selection` selects named architectures on development data and
evaluates them on a separate test set. Align patients across candidates
within each partition. See `test_audit.py` for examples.

This repository contains the core evaluation procedures, not model training,
cohort scores, calibration, selection intervals or the full experimental
pipeline. It cannot reproduce cohort tables from the synthetic example.
See LICENSE for terms of use.
