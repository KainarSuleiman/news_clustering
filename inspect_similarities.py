"""Диагностика: печатает полную матрицу попарных косинусных близостей между
новостями в валидационном наборе — нужно, чтобы понять, где реально проходит
граница similarity между "то же событие" и "разные события", прежде чем
трогать пороги или entity-фильтр вслепую.

Использование:
    python inspect_similarities.py
    python inspect_similarities.py --data data/sample_news.json
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from evaluate import load_dataset
from src.encoder import Encoder


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/sample_news.json")
    args = parser.parse_args()

    items = load_dataset(Path(args.data))
    texts = [Encoder.build_text(it["title"], it["text"]) for it in items]
    embeddings = Encoder().encode(texts)

    n = len(items)
    sim = embeddings @ embeddings.T

    labels = [f"{it['news_id']}({it['source'][:12]})" for it in items]
    col_w = max(len(l) for l in labels) + 1

    header = " " * col_w + "".join(f"{l:>{col_w}}" for l in labels)
    print(header)
    for i in range(n):
        row = f"{labels[i]:<{col_w}}" + "".join(f"{sim[i, j]:>{col_w}.3f}" for j in range(n))
        print(row)

    print("\n=== Пары одного истинного события с их similarity ===")
    for i in range(n):
        for j in range(i + 1, n):
            if items[i]["true_event_id"] == items[j]["true_event_id"]:
                print(
                    f"{items[i]['news_id']} ({items[i]['source']}) <-> "
                    f"{items[j]['news_id']} ({items[j]['source']}): "
                    f"sim={sim[i, j]:.3f}  true_event={items[i]['true_event_id']}"
                )

    print("\n=== Худшие (минимальные) similarity внутри одного события ===")
    same_event_pairs = [
        (sim[i, j], items[i]["news_id"], items[j]["news_id"], items[i]["true_event_id"])
        for i in range(n) for j in range(i + 1, n)
        if items[i]["true_event_id"] == items[j]["true_event_id"]
    ]
    same_event_pairs.sort()
    for s, ni, nj, ev in same_event_pairs[:5]:
        print(f"  {ni} <-> {nj} ({ev}): sim={s:.3f}")

    print("\n=== Максимальные similarity МЕЖДУ разными событиями (риск ложной склейки) ===")
    diff_event_pairs = [
        (sim[i, j], items[i]["news_id"], items[j]["news_id"],
         items[i]["true_event_id"], items[j]["true_event_id"])
        for i in range(n) for j in range(i + 1, n)
        if items[i]["true_event_id"] != items[j]["true_event_id"]
    ]
    diff_event_pairs.sort(reverse=True)
    for s, ni, nj, ei, ej in diff_event_pairs[:5]:
        print(f"  {ni}({ei}) <-> {nj}({ej}): sim={s:.3f}")


if __name__ == "__main__":
    main()
