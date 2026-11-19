from __future__ import annotations

import pytest

import evals  # noqa: F401
from evals.metrics import ndcg_at_k, percentile, recall_at_k, reciprocal_rank


def test_metrics_basic() -> None:
    ranked = [5, 3, 9, 1]
    assert reciprocal_rank(ranked, {9}) == pytest.approx(1 / 3)
    assert reciprocal_rank(ranked, {42}) == 0.0
    assert recall_at_k(ranked, {3, 1}, k=2) == 0.5
    assert recall_at_k(ranked, {3, 1}, k=10) == 1.0
    assert ndcg_at_k([9], {9}) == 1.0
    assert 0 < ndcg_at_k([1, 9], {9}) < 1
    assert recall_at_k(list(range(10)), set(range(20)), k=10) == 1.0  # capped denominator


def test_percentile() -> None:
    vals = [float(x) for x in range(1, 101)]
    assert percentile(vals, 50) == 50
    assert percentile(vals, 95) == 95
    assert percentile([], 50) == 0.0
