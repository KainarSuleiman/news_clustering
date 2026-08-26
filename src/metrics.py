"""Метрики качества кластеризации по событиям.

pairwise precision/recall/F1 — по всем парам новостей: пара "положительная",
если обе новости принадлежат одному true event_id; проверяем, совпало ли
это с предсказанным.

B-cubed F1 — усредняет по каждой новости precision/recall относительно
"своего" предсказанного/истинного кластера; менее чувствительна к
дисбалансу размеров кластеров, чем чистый pairwise — общепринятая метрика
именно для event/entity clustering.
"""
from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass


@dataclass
class ClusteringMetrics:
    pairwise_precision: float
    pairwise_recall: float
    pairwise_f1: float
    bcubed_precision: float
    bcubed_recall: float
    bcubed_f1: float
    n_items: int
    n_true_clusters: int
    n_pred_clusters: int


def pairwise_prf(true_labels: list[str], pred_labels: list[str]) -> tuple[float, float, float]:
    n = len(true_labels)
    tp = fp = fn = 0
    for i in range(n):
        for j in range(i + 1, n):
            same_true = true_labels[i] == true_labels[j]
            same_pred = pred_labels[i] == pred_labels[j]
            if same_true and same_pred:
                tp += 1
            elif same_pred and not same_true:
                fp += 1
            elif same_true and not same_pred:
                fn += 1
    precision = tp / (tp + fp) if (tp + fp) else 1.0
    recall = tp / (tp + fn) if (tp + fn) else 1.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return precision, recall, f1


def bcubed_prf(true_labels: list[str], pred_labels: list[str]) -> tuple[float, float, float]:
    n = len(true_labels)
    true_groups: dict[str, set[int]] = {}
    pred_groups: dict[str, set[int]] = {}
    for i, (t, p) in enumerate(zip(true_labels, pred_labels)):
        true_groups.setdefault(t, set()).add(i)
        pred_groups.setdefault(p, set()).add(i)

    precisions = []
    recalls = []
    for i in range(n):
        t_group = true_groups[true_labels[i]]
        p_group = pred_groups[pred_labels[i]]
        overlap = len(t_group & p_group)
        precisions.append(overlap / len(p_group))
        recalls.append(overlap / len(t_group))

    precision = sum(precisions) / n
    recall = sum(recalls) / n
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return precision, recall, f1


def compute_metrics(true_labels: list[str], pred_labels: list[str]) -> ClusteringMetrics:
    assert len(true_labels) == len(pred_labels)
    pp, pr, pf1 = pairwise_prf(true_labels, pred_labels)
    bp, br, bf1 = bcubed_prf(true_labels, pred_labels)
    return ClusteringMetrics(
        pairwise_precision=pp,
        pairwise_recall=pr,
        pairwise_f1=pf1,
        bcubed_precision=bp,
        bcubed_recall=br,
        bcubed_f1=bf1,
        n_items=len(true_labels),
        n_true_clusters=len(Counter(true_labels)),
        n_pred_clusters=len(Counter(pred_labels)),
    )


class LatencyTracker:
    """Простой трекер latency на новость (мс), без внешних зависимостей."""

    def __init__(self) -> None:
        self._samples_ms: list[float] = []

    def measure(self):
        return _LatencyCtx(self)

    def record(self, ms: float) -> None:
        self._samples_ms.append(ms)

    @property
    def avg_ms(self) -> float:
        return sum(self._samples_ms) / len(self._samples_ms) if self._samples_ms else 0.0

    @property
    def p95_ms(self) -> float:
        if not self._samples_ms:
            return 0.0
        s = sorted(self._samples_ms)
        idx = int(0.95 * (len(s) - 1))
        return s[idx]


class _LatencyCtx:
    def __init__(self, tracker: LatencyTracker):
        self._tracker = tracker
        self._t0 = 0.0

    def __enter__(self):
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self._tracker.record((time.perf_counter() - self._t0) * 1000)
