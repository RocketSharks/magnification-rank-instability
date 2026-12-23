"""Score-level audit for patient ranking under missing magnifications."""

from __future__ import annotations

import argparse
import json
from itertools import combinations

import numpy as np


METRICS = ("same_auc", "cross_auc", "cross_minus_same_auc", "strict_improved",
           "strict_worsened", "tie_transitions", "state_changed", "mixed_minus_same_auc",
           "shared_control_strict_reversed", "shared_control_tie_transitions",
           "cross_control_strict_reversed", "cross_control_tie_transitions",
           "same_tie_mass", "cross_tie_mass", "mean_squared_pair_shift")
RULES = ("worst", "same", "mixed")


def independent_policy(n_scales, dropout):
    """All nonempty subsets in size-then-lexical order, with uniform singleton rescue."""
    if n_scales < 1 or not 0 <= dropout <= 1:
        raise ValueError("Invalid scale count or dropout probability")
    patterns = tuple(s for k in range(1, n_scales + 1) for s in combinations(range(n_scales), k))
    q = np.array([(1-dropout)**len(s) * dropout**(n_scales-len(s))
                  + (dropout**n_scales/n_scales if len(s) == 1 else 0.) for s in patterns])
    return patterns, q


def policy_weights(q, n_patterns):
    q = np.asarray(q, dtype=float)
    if (q.shape != (n_patterns,) or not np.isfinite(q).all() or (q < 0).any()
            or not np.isclose(q.sum(), 1., atol=1e-12, rtol=0)):
        raise ValueError("q must be a normalized vector aligned with score columns")
    joint = np.outer(q, q)
    same = np.diag(joint).copy()
    np.fill_diagonal(joint, 0.)
    return same, joint


def pair_concordance(y, scores):
    """Return [positive patient, negative patient, positive pattern, negative pattern]."""
    y, scores = np.asarray(y), np.asarray(scores, dtype=float)
    if (y.ndim != 1 or not np.array_equal(np.unique(y), [0, 1]) or scores.ndim != 2
            or scores.shape[0] != len(y) or not scores.shape[1] or not np.isfinite(scores).all()):
        raise ValueError("Expected finite patient-by-pattern scores and both binary labels")
    a, b = scores[y == 1, None, :, None], scores[None, y == 0, None, :]
    return (a > b) + .5 * (a == b)


def auc_by_pattern(y, scores):
    return pair_concordance(y, scores).mean(axis=(0, 1))


def auc_endpoints(matrix, q):
    matrix = np.asarray(matrix, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or not np.isfinite(matrix).all():
        raise ValueError("Expected a finite square pattern-pair AUC matrix")
    diag, off = policy_weights(q, len(matrix))
    fixed = matrix.diagonal()
    weighted_diag, weighted_off = diag @ fixed, (off * matrix).sum()
    omega = off.sum()
    return dict(worst=float(fixed.min()), same=float(weighted_diag / diag.sum()),
                cross=float(weighted_off / omega) if omega > 0 else None,
                mixed=float(weighted_diag + weighted_off))


def pair_audit_kernel(y, scores, q):
    """Per-pair expectations for independent assignments (Eqs. 4 and 5)."""
    h = pair_concordance(y, scores)
    same, cross = policy_weights(q, h.shape[-1])
    omega = cross.sum()
    if omega <= 0:
        raise ValueError("The paired audit requires at least two supported patterns")
    same, cross = same / same.sum(), cross / omega
    d = h.diagonal(axis1=-2, axis2=-1)
    a = np.stack([(d == level) @ same for level in (0., .5, 1.)])
    b = np.stack([np.einsum("ijst,st->ij", h == level, cross, optimize=True)
                  for level in (0., .5, 1.)])
    # Preserve exact zero/one probabilities for deterministic comparisons.
    a /= a.sum(axis=0)
    b /= b.sum(axis=0)
    auc_a, auc_b = a[2] + .5*a[1], b[2] + .5*b[1]
    delta = auc_b - auc_a
    up, down = a[0]*b[2], a[2]*b[0]
    ties = a[1]*(b[0]+b[2]) + (a[0]+a[2])*b[1]
    # Square the shift before averaging over patient pairs or fitted models.
    return np.stack((auc_a, auc_b, delta, up, down, ties, up+down+ties, omega*delta,
                     2*a[0]*a[2], 2*a[1]*(a[0]+a[2]),
                     2*b[0]*b[2], 2*b[1]*(b[0]+b[2]),
                     a[1], b[1], (auc_a-auc_b)**2), axis=-1)


def audit(y, scores, q):
    """One fit and fold. Rates are fractions, not percentages."""
    values = pair_audit_kernel(y, scores, q).mean(axis=(0, 1))
    return summarize(dict(zip(METRICS, values.tolist(), strict=True)))


def summarize(metrics):
    """Add ratios after pooling linear estimates with the study weights."""
    result = dict(metrics)
    a, b = result["same_auc"], result["cross_auc"]
    if result["same_tie_mass"] or result["cross_tie_mass"]:
        # The three-state transitions remain valid, the binary identities do not.
        result["mean_squared_pair_shift"] = None
        return result
    within = (result["shared_control_strict_reversed"] +
              result["cross_control_strict_reversed"]) / 2
    bound = a*(1-a) + b*(1-b)
    result.update(
        redraw_mean=within,
        redraw_mean_bound=bound,
        redraw_fraction_of_bound=within/bound if bound > 0 else None,
        conditional_correction=result["strict_improved"]/(1-a) if a < 1 else None,
        conditional_flip=result["strict_worsened"]/a if a > 0 else None,
    )
    return result


def _weighted_pairs(kernel, a, b):
    bundle = kernel.reshape(len(kernel), -1)
    result = np.empty((len(a), kernel.shape[-1]))
    for start in range(0, len(a), 512):
        rows = slice(start, start+512)
        wa, wb = a[rows], b[rows]
        numerator = np.einsum("bnm,bn->bm", (wa @ bundle).reshape(len(wa), wb.shape[1], -1), wb)
        with np.errstate(invalid="ignore", divide="ignore"):
            result[rows] = numerator / (wa.sum(axis=1)*wb.sum(axis=1))[:, None]
    return result


def bootstrap_audit(folds, q, *, draws=20_000, seed=20261205):
    """Folds are ordered (patient_ids, y, scores[fit, patient, pattern]) blocks.

    Test patient weights are shared across fits and metrics; only within-fold
    comparisons contribute. We average fits equally, dropping jointly invalid draws.
    """
    blocks, seen, n_fits = [], set(), 0
    for ids, y, fits in folds:
        ids, y, fits = tuple(ids), np.asarray(y), np.asarray(fits)
        if (y.ndim != 1 or len(ids) != len(y) or len(set(ids)) != len(ids) or seen.intersection(ids)
                or fits.ndim != 3 or not len(fits)):
            raise ValueError("Folds must contain distinct, aligned test patients and at least one fit")
        total = pair_audit_kernel(y, fits[0], q)
        for score in fits[1:]:
            total += pair_audit_kernel(y, score, q)
        seen.update(ids)
        blocks.append((y, total))
        n_fits += len(fits)
    if not n_fits or draws < 1:
        raise ValueError("At least one fit and one bootstrap draw are required")
    n = len(seen)
    rng = np.random.default_rng(seed)
    weights = np.vstack([np.ones(n, dtype=int), rng.multinomial(n, np.full(n, 1/n), size=draws)])
    estimates = np.zeros((len(weights), len(METRICS)))
    offset = 0
    for y, kernel in blocks:
        w = weights[:, offset:offset+len(y)]
        estimates += _weighted_pairs(kernel, w[:, y == 1], w[:, y == 0]) / n_fits
        offset += len(y)
    good = estimates[1:][np.isfinite(estimates[1:]).all(axis=1)]
    if not len(good):
        raise ValueError("No jointly valid patient bootstrap draws")
    lo, hi = np.quantile(good, [.025, .975], axis=0)
    rows = estimates[0].tolist(), lo.tolist(), hi.tolist()
    metrics = {m: dict(estimate=p, ci_low=a, ci_high=b)
               for m, p, a, b in zip(METRICS, *rows, strict=True)}
    if metrics["same_tie_mass"]["estimate"] or metrics["cross_tie_mass"]["estimate"]:
        metrics.pop("mean_squared_pair_shift")
    return {"n_valid": len(good), "n_requested": draws, "metrics": metrics}


def compare_selection(y_dev, dev, y_test, test, q, *, atol=1e-12):
    """One block of aligned named candidates. Test endpoints cannot choose winners."""
    if not dev or dev.keys() != test.keys() or not np.isfinite(atol) or atol < 0:
        raise ValueError("Expected the same nonempty candidate IDs in development and test")
    names = sorted(dev)
    development = {name: auc_endpoints(auc_by_pattern(y_dev, dev[name]), q) for name in names}
    winners = {}
    for rule in RULES:
        best = max(development[name][rule] for name in names)
        winners[rule] = next(name for name in names if development[name][rule] >= best-atol)
    endpoints = {name: auc_endpoints(auc_by_pattern(y_test, test[name]), q)
                 for name in sorted(set(winners.values()))}
    return {rule: dict(candidate=name, development_auc=development[name][rule],
                       test_auc=endpoints[name]) for rule, name in winners.items()}


def inclusion_probabilities(scores, q, k):
    """Integrate the top-k probability over all patients' independent pattern assignments."""
    scores, q = np.asarray(scores, dtype=float), np.asarray(q, dtype=float)
    if scores.ndim != 2 or not isinstance(k, (int, np.integer)):
        raise ValueError("Expected a patient-by-pattern matrix and an integer capacity")
    n, m = scores.shape
    if (not 0 < k <= n or q.shape != (m,) or not np.isfinite(scores).all()
            or np.any(q < 0) or not np.isclose(q.sum(), 1, rtol=0, atol=1e-12)):
        raise ValueError("Invalid scores, capacity or pattern distribution")
    if k == n:
        return np.ones(n)
    # At most one other case can tie a given score; half weight is then exact.
    supported = [np.unique(row[q > 0]) for row in scores]
    if np.unique(np.concatenate(supported), return_counts=True)[1].max() > 2:
        raise ValueError("Higher-order ties require joint random tie breaking")

    scores, q = scores[:, q > 0], q[q > 0]
    m = len(q)
    # Conditional on each possible focal score, count how many *other* patients
    # rank below it. Only counts below n-k (exclusion) need to be retained.
    t = scores.ravel()
    pmf = np.zeros((len(t), n-k))
    pmf[:, 0] = 1
    for i, row in enumerate(scores):
        order = np.argsort(row)
        sorted_row = row[order]
        cdf = np.r_[0., np.cumsum(q[order])]
        lower = (cdf[np.searchsorted(sorted_row, t, side="left")] +
                 cdf[np.searchsorted(sorted_row, t, side="right")]) * .5
        lower[i*m:(i+1)*m] = 0
        lower = np.clip(lower[:, None], 0, 1)
        shift = pmf[:, :-1]*lower
        pmf *= 1-lower
        pmf[:, 1:] += shift
    p = (1-pmf.sum(axis=1)).reshape(n, m) @ q
    np.testing.assert_allclose(p.sum(), k, atol=1e-9, rtol=0)
    return np.clip(p, 0, 1)


def list_turnover(scores, q, budget=.60):
    """Expected fraction replaced between two independent top-k lists."""
    if not 0 < budget <= 1:
        raise ValueError("Budget must be in (0, 1]")
    n = len(scores)
    k = int(np.ceil(n*budget))
    p = inclusion_probabilities(scores, q, k)
    return dict(capacity=k, reviewed=k/n, turnover=float(p @ (1-p))/k)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", help="NPZ with y, scores and q arrays; omit for a synthetic example")
    parser.add_argument("--budget", type=float, help="Also compute list turnover at this review fraction")
    args = parser.parse_args()
    if args.input:
        with np.load(args.input, allow_pickle=False) as data:
            y, scores, q = (data[k] for k in ("y", "scores", "q"))
    else:
        y = [1, 1, 0, 0]
        scores = [[.90, .75], [.60, .45], [.50, .80], [.70, .40]]
        q = [.5, .5]
    result = {"auc": auc_endpoints(auc_by_pattern(y, scores), q), "audit": audit(y, scores, q)}
    if args.budget is not None:
        result["review"] = list_turnover(scores, q, args.budget)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
