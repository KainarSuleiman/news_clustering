"""Подбор порогов t_low/t_high для OnlineEventClusterer через grid search
на размеченной валидационной выборке, максимизируя B-cubed F1 (метрика,
которую просит задание использовать для выбора порога).

Использование:
    python threshold_search.py                      # реальная модель
    python threshold_search.py --encoder tfidf       # офлайн smoke-тест обвязки

Важно: подбор порога должен идти по ОТДЕЛЬНОЙ валидационной выборке, а
итоговое качество репортиться по ОТДЕЛЬНОЙ тестовой (иначе порог будет
переобучен под конкретные 9 новостей из sample_news.json). Скрипт поддерживает
как один файл (тогда учит и меряет на одном и том же — только для demo/CI),
так и раздельные --val-data/--test-data.
"""
from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import numpy as np

from evaluate import TfidfFallbackEncoder, load_dataset
from src.clustering import ClusteringThresholds, OnlineEventClusterer
from src.encoder import Encoder
from src.metrics import compute_metrics


def _encode(items: list[dict], encoder_kind: str):
    texts = [Encoder.build_text(it["title"], it["text"]) for it in items]
    if encoder_kind == "model":
        embeddings = Encoder().encode(texts)
    else:
        embeddings = TfidfFallbackEncoder(texts).encode(texts)
    return embeddings


def run_clusterer(
    items: list[dict], embeddings: np.ndarray, t_low: float, t_high: float
) -> tuple[list[str], list[str]]:
    thresholds = ClusteringThresholds(t_low=t_low, t_high=t_high)
    clusterer = OnlineEventClusterer(thresholds)
    pred_labels = []
    true_labels = []
    for item, emb in zip(items, embeddings):
        event_id, _, _, _, _ = clusterer.add(
            news_id=item["news_id"],
            embedding=emb,
            source=item["source"],
            headline=item["title"],
            raw_text=item["text"],
            published_at=item["published_at"],
        )
        pred_labels.append(event_id)
        true_labels.append(item["true_event_id"])
    return true_labels, pred_labels


def grid_search(
    items: list[dict],
    embeddings: np.ndarray,
    low_grid: list[float],
    high_grid: list[float],
) -> list[tuple[float, float, float]]:
    """Возвращает [(t_low, t_high, bcubed_f1), ...] отсортированный по убыванию F1."""
    results = []
    for t_low, t_high in itertools.product(low_grid, high_grid):
        if t_low >= t_high:
            continue
        true_labels, pred_labels = run_clusterer(items, embeddings, t_low, t_high)
        metrics = compute_metrics(true_labels, pred_labels)
        results.append((t_low, t_high, metrics.bcubed_f1))
    results.sort(key=lambda r: r[2], reverse=True)
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--encoder", choices=["model", "tfidf"], default="model")
    parser.add_argument("--val-data", default="data/sample_news.json")
    parser.add_argument("--test-data", default=None, help="если не задан — тест = val (только demo)")
    parser.add_argument("--low-grid", default="0.3,0.4,0.5,0.55,0.6,0.65,0.7")
    parser.add_argument("--high-grid", default="0.7,0.75,0.78,0.8,0.85,0.9,0.95")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    val_items = load_dataset(Path(args.val_data))
    val_emb = _encode(val_items, args.encoder)

    low_grid = [float(x) for x in args.low_grid.split(",")]
    high_grid = [float(x) for x in args.high_grid.split(",")]

    print(f"Валидация: {args.val_data} ({len(val_items)} новостей)")
    print(f"Сетка t_low: {low_grid}")
    print(f"Сетка t_high: {high_grid}\n")

    results = grid_search(val_items, val_emb, low_grid, high_grid)

    print(f"=== Топ-{args.top_k} комбинаций по B-cubed F1 (на валидации) ===")
    for t_low, t_high, f1 in results[: args.top_k]:
        print(f"t_low={t_low:.2f}  t_high={t_high:.2f}  B-cubed F1={f1:.4f}")

    if not results:
        print("Нет валидных комбинаций (t_low < t_high) — расширьте сетку.")
        return

    best_low, best_high, best_val_f1 = results[0]
    print(f"\nЛучшие пороги на валидации: t_low={best_low:.2f}, t_high={best_high:.2f} "
          f"(B-cubed F1={best_val_f1:.4f})")

    test_path = Path(args.test_data) if args.test_data else Path(args.val_data)
    test_items = load_dataset(test_path)
    test_emb = _encode(test_items, args.encoder) if args.test_data else val_emb
    true_labels, pred_labels = run_clusterer(test_items, test_emb, best_low, best_high)
    test_metrics = compute_metrics(true_labels, pred_labels)

    label = "тестовой" if args.test_data else "той же валидационной (⚠ переобучение возможно)"
    print(f"\nКачество на {label} выборке с подобранными порогами:")
    print(f"  Pairwise P/R/F1 : {test_metrics.pairwise_precision:.3f} / {test_metrics.pairwise_recall:.3f} / {test_metrics.pairwise_f1:.3f}")
    print(f"  B-cubed  P/R/F1 : {test_metrics.bcubed_precision:.3f} / {test_metrics.bcubed_recall:.3f} / {test_metrics.bcubed_f1:.3f}")

    if not args.test_data:
        print(
            "\n[!] test_data не задан — метрика посчитана на тех же данных, что и "
            "подбор порога. Для честной оценки нужен отдельный размеченный набор "
            "(например, разбить sample_news.json на val/test или собрать вторую "
            "выборку новостей за другой день)."
        )


if __name__ == "__main__":
    main()
