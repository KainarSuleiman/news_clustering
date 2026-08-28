"""Прогон online-кластеризатора на размеченных данных (data/sample_news.json)
и вывод метрик + примеров корректных/ошибочных кластеров.

Использование:
    python evaluate.py                      # реальный encoder (нужен интернет для скачивания модели)
    python evaluate.py --encoder tfidf       # офлайн-заглушка (для воспроизводимости без сети/для CI)

Заглушка --encoder tfidf нужна ТОЛЬКО для сред без доступа к Hugging Face
Hub (как в этой песочнице) — она валидирует всю обвязку (сортировка по
времени, вызов OnlineEventClusterer, метрики, latency), но не отражает
реального качества эмбеддингов. Для реальной оценки решения используется
sentence-transformers, как описано в README.
"""
from __future__ import annotations

import argparse
import json
import re
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np

from src.clustering import ClusteringThresholds, OnlineEventClusterer
from src.encoder import Encoder
from src.metrics import LatencyTracker, compute_metrics, silhouette


class TfidfFallbackEncoder:
    """Простейший офлайн bag-of-words/TF-IDF энкодер без внешних зависимостей
    и без скачивания весов — только для smoke-теста обвязки пайплайна там,
    где нет доступа к Hugging Face Hub. НЕ заменяет реальный семантический
    энкодер по качеству."""

    def __init__(self, texts: list[str]):
        tokenized = [self._tokenize(t) for t in texts]
        vocab = sorted({tok for toks in tokenized for tok in toks})
        self.vocab = {tok: i for i, tok in enumerate(vocab)}
        df = Counter()
        for toks in tokenized:
            df.update(set(toks))
        n = len(texts)
        self.idf = np.array(
            [np.log((n + 1) / (df[tok] + 1)) + 1 for tok in vocab], dtype=np.float32
        )

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return re.findall(r"[а-яa-z0-9]+", text.lower())

    def encode(self, texts: list[str]) -> np.ndarray:
        mat = np.zeros((len(texts), len(self.vocab)), dtype=np.float32)
        for i, text in enumerate(texts):
            counts = Counter(self._tokenize(text))
            for tok, c in counts.items():
                if tok in self.vocab:
                    mat[i, self.vocab[tok]] = c * self.idf[self.vocab[tok]]
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return mat / norms

    @staticmethod
    def build_text(title: str, text: str, max_chars: int = 1000) -> str:
        return f"{title.strip()}. {(text or '').strip()[:max_chars]}".strip()


def load_dataset(path: Path) -> list[dict]:
    items = json.loads(path.read_text(encoding="utf-8"))
    for it in items:
        it["published_at"] = datetime.fromisoformat(it["published_at"])
    items.sort(key=lambda it: it["published_at"])  # хронологический порядок для online-режима
    return items


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--encoder", choices=["model", "tfidf"], default="model")
    parser.add_argument("--data", default="data/sample_news.json")
    parser.add_argument("--t-low", type=float, default=0.55)
    parser.add_argument("--t-high", type=float, default=0.78)
    args = parser.parse_args()

    items = load_dataset(Path(args.data))
    texts = [Encoder.build_text(it["title"], it["text"]) for it in items]

    if args.encoder == "model":
        encoder = Encoder()
        embeddings = encoder.encode(texts)
    else:
        print(
            "[!] Использую офлайн TF-IDF заглушку (--encoder tfidf) — "
            "только для проверки обвязки пайплайна без доступа к сети.\n"
            "    Для реальной оценки качества запустите без флага (нужна модель "
            "sentence-transformers).\n"
        )
        fallback = TfidfFallbackEncoder(texts)
        embeddings = fallback.encode(texts)

    thresholds = ClusteringThresholds(t_low=args.t_low, t_high=args.t_high)
    clusterer = OnlineEventClusterer(thresholds)
    latency = LatencyTracker()

    pred_labels = []
    true_labels = [it["true_event_id"] for it in items]

    for item, emb in zip(items, embeddings):
        with latency.measure():
            event_id, score, bucket, is_duplicate, duplicate_of = clusterer.add(
                news_id=item["news_id"],
                embedding=emb,
                source=item["source"],
                headline=item["title"],
                raw_text=item["text"],
                published_at=item["published_at"],
            )
        pred_labels.append(event_id)
        dup_tag = f"  [DUP of {duplicate_of}]" if is_duplicate else ""
        print(
            f"{item['news_id']:>4} [{item['source']:<20}] "
            f"true={item['true_event_id']:<20} pred={event_id:<14} "
            f"score={score:.3f} ({bucket}){dup_tag}  {item['title'][:60]}"
        )

    metrics = compute_metrics(true_labels, pred_labels)
    sil = silhouette(embeddings, pred_labels)
    print("\n=== Метрики ===")
    print(f"Pairwise  P/R/F1 : {metrics.pairwise_precision:.3f} / {metrics.pairwise_recall:.3f} / {metrics.pairwise_f1:.3f}")
    print(f"B-cubed   P/R/F1 : {metrics.bcubed_precision:.3f} / {metrics.bcubed_recall:.3f} / {metrics.bcubed_f1:.3f}")
    print(f"Silhouette score  : {'n/a (нужно 2..n-1 кластеров)' if sil is None else f'{sil:.3f}'}")
    print(f"Истинных кластеров: {metrics.n_true_clusters}, предсказанных: {metrics.n_pred_clusters}")
    print(f"Latency avg/p95 (мс/новость): {latency.avg_ms:.2f} / {latency.p95_ms:.2f}")

    # разбор ошибок: новости, чей предсказанный кластер не совпадает по составу с истинным
    print("\n=== Разбор кластеров ===")
    by_pred: dict[str, list[dict]] = {}
    for item, pred in zip(items, pred_labels):
        by_pred.setdefault(pred, []).append(item)
    for pred_id, group in by_pred.items():
        true_ids = {it["true_event_id"] for it in group}
        status = "OK " if len(true_ids) == 1 else "ERR"
        print(f"[{status}] cluster={pred_id} size={len(group)} true_events={true_ids}")
        for it in group:
            print(f"        - ({it['source']}) {it['title'][:70]}")

    # динамика события по времени/источникам — для кластеров из >1 источника
    print("\n=== Динамика событий (кто первым написал, как расходилось по СМИ) ===")
    for pred_id, group in by_pred.items():
        sources_first: dict[str, datetime] = {}
        for it in sorted(group, key=lambda x: x["published_at"]):
            sources_first.setdefault(it["source"], it["published_at"])
        if len(sources_first) < 2:
            continue
        print(f"\ncluster={pred_id} ({len(sources_first)} источников):")
        for src, ts in sorted(sources_first.items(), key=lambda kv: kv[1]):
            delta = ts - min(sources_first.values())
            print(f"  {ts.isoformat()}  +{delta}  {src}")


if __name__ == "__main__":
    main()
