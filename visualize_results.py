"""Описательные графики по результатам кластеризации:
  1) 2D-проекция эмбеддингов (PCA) — предсказанные vs истинные кластеры;
  2) тепловая карта попарных cosine similarity;
  3) silhouette-график (per-sample silhouette по кластерам).

Использование:
    python visualize_results.py                    # реальная модель
    python visualize_results.py --encoder tfidf     # офлайн-заглушка, для проверки обвязки

Графики сохраняются в results_outputs/.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from evaluate import TfidfFallbackEncoder, load_dataset
from src.clustering import ClusteringThresholds, OnlineEventClusterer
from src.encoder import Encoder
from src.metrics import compute_metrics, silhouette


def run(items, embeddings, thresholds):
    clusterer = OnlineEventClusterer(thresholds)
    pred_labels = []
    for item, emb in zip(items, embeddings):
        event_id, *_ = clusterer.add(
            news_id=item["news_id"], embedding=emb, source=item["source"],
            headline=item["title"], raw_text=item["text"], published_at=item["published_at"],
        )
        pred_labels.append(event_id)
    return pred_labels


def plot_embedding_projection(embeddings, true_labels, pred_labels, items, out_dir: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.decomposition import PCA

    n_components = min(2, embeddings.shape[0] - 1, embeddings.shape[1])
    coords = PCA(n_components=n_components).fit_transform(embeddings)
    if n_components == 1:
        coords = np.hstack([coords, np.zeros_like(coords)])

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

    for ax, labels, title in [
        (axes[0], true_labels, "Истинные события (true_event_id)"),
        (axes[1], pred_labels, "Предсказанные кластеры (event_id)"),
    ]:
        uniq = sorted(set(labels))
        cmap = plt.cm.tab10
        for i, lab in enumerate(uniq):
            idx = [j for j, l in enumerate(labels) if l == lab]
            ax.scatter(coords[idx, 0], coords[idx, 1], label=lab[:18], s=110,
                       color=cmap(i % 10), edgecolor="black", zorder=3)
        for j, it in enumerate(items):
            ax.annotate(it["news_id"], (coords[j, 0], coords[j, 1]),
                        textcoords="offset points", xytext=(6, 4), fontsize=8)
        ax.set_title(title)
        ax.legend(fontsize=7, loc="best")
        ax.grid(alpha=0.3)

    fig.suptitle("PCA-проекция эмбеддингов новостей (2D)")
    fig.tight_layout()
    fig.savefig(out_dir / "embedding_projection.png", dpi=140)
    plt.close(fig)


def plot_similarity_heatmap(embeddings, items, out_dir: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sim = embeddings @ embeddings.T
    labels = [f"{it['news_id']}\n{it['source'][:10]}" for it in items]

    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(sim, cmap="viridis", vmin=-1, vmax=1)
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=90, fontsize=7)
    ax.set_yticklabels(labels, fontsize=7)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{sim[i, j]:.2f}", ha="center", va="center",
                    color="white" if sim[i, j] < 0.6 else "black", fontsize=6)
    fig.colorbar(im, label="cosine similarity")
    ax.set_title("Матрица попарных cosine similarity")
    fig.tight_layout()
    fig.savefig(out_dir / "similarity_heatmap.png", dpi=140)
    plt.close(fig)


def plot_silhouette(embeddings, pred_labels, out_dir: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import silhouette_samples

    n_clusters = len(set(pred_labels))
    n = len(pred_labels)
    if n_clusters < 2 or n_clusters > n - 1:
        print("[!] Silhouette-график пропущен: нужно 2 <= число кластеров <= n-1 "
              f"(сейчас кластеров={n_clusters}, новостей={n}).")
        return

    sample_scores = silhouette_samples(embeddings, pred_labels, metric="cosine")
    order = sorted(range(n), key=lambda i: (pred_labels[i], -sample_scores[i]))

    fig, ax = plt.subplots(figsize=(7, 5))
    y = 0
    yticks, yticklabels = [], []
    cmap = plt.cm.tab10
    clusters_sorted = sorted(set(pred_labels))
    color_of = {c: cmap(i % 10) for i, c in enumerate(clusters_sorted)}
    for cluster in clusters_sorted:
        idx = [i for i in order if pred_labels[i] == cluster]
        for i in idx:
            ax.barh(y, sample_scores[i], color=color_of[cluster], edgecolor="black", height=0.8)
            y += 1
        yticks.append(y - len(idx) / 2)
        yticklabels.append(f"{cluster[:14]} (n={len(idx)})")
        y += 1  # зазор между кластерами

    avg = float(np.mean(sample_scores))
    ax.axvline(avg, color="red", linestyle="--", label=f"среднее = {avg:.3f}")
    ax.set_yticks(yticks)
    ax.set_yticklabels(yticklabels, fontsize=8)
    ax.set_xlabel("Silhouette score (per-sample)")
    ax.set_title("Silhouette по кластерам")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "silhouette.png", dpi=140)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--encoder", choices=["model", "tfidf"], default="model")
    parser.add_argument("--data", default="data/sample_news.json")
    parser.add_argument("--out-dir", default="results_outputs")
    args = parser.parse_args()

    items = load_dataset(Path(args.data))
    texts = [Encoder.build_text(it["title"], it["text"]) for it in items]

    if args.encoder == "model":
        embeddings = Encoder().encode(texts)
    else:
        print("[!] Использую офлайн TF-IDF заглушку — только для проверки обвязки построения графиков.")
        embeddings = TfidfFallbackEncoder(texts).encode(texts)

    thresholds = ClusteringThresholds()
    pred_labels = run(items, embeddings, thresholds)
    true_labels = [it["true_event_id"] for it in items]

    metrics = compute_metrics(true_labels, pred_labels)
    sil = silhouette(embeddings, pred_labels)

    print(f"Pairwise F1 = {metrics.pairwise_f1:.3f}   B-cubed F1 = {metrics.bcubed_f1:.3f}   "
          f"Silhouette = {sil if sil is None else f'{sil:.3f}'}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(exist_ok=True)
    plot_embedding_projection(embeddings, true_labels, pred_labels, items, out_dir)
    plot_similarity_heatmap(embeddings, items, out_dir)
    plot_silhouette(embeddings, pred_labels, out_dir)
    print(f"Графики сохранены в {out_dir}/")


if __name__ == "__main__":
    main()
