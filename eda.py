"""EDA (exploratory data analysis) по сырому датасету новостей.

Показывает:
  - сколько новостей на источник и на истинное событие;
  - распределение длины заголовков/текстов (в символах и словах);
  - временной разброс публикаций по событиям (кто когда писал);
  - базовые проверки на дубликаты/пропуски.

Использование:
    python eda.py                              # data/sample_news.json
    python eda.py --data path/to/other.json
    python eda.py --no-plots                   # только текстовый отчёт, без графиков (headless-среды)

Графики сохраняются в eda_outputs/ (создаётся рядом со скриптом).
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np


def load_raw(path: Path) -> list[dict]:
    items = json.loads(path.read_text(encoding="utf-8"))
    for it in items:
        it["published_at"] = datetime.fromisoformat(it["published_at"])
    return items


def text_report(items: list[dict]) -> None:
    n = len(items)
    sources = Counter(it["source"] for it in items)
    events = Counter(it.get("true_event_id", "—") for it in items)

    title_lens_chars = [len(it["title"]) for it in items]
    title_lens_words = [len(it["title"].split()) for it in items]
    text_lens_chars = [len(it.get("text", "")) for it in items]
    text_lens_words = [len(it.get("text", "").split()) for it in items]

    print("=" * 70)
    print(f"Всего новостей: {n}")
    print(f"Уникальных источников: {len(sources)}")
    print(f"Уникальных событий (true_event_id): {len(events)}")
    print()

    print("--- Распределение по источникам ---")
    for src, cnt in sources.most_common():
        print(f"  {src:<25} {cnt}")
    print()

    print("--- Распределение по событиям ---")
    for ev, cnt in events.most_common():
        srcs = sorted({it["source"] for it in items if it.get("true_event_id") == ev})
        print(f"  {ev:<22} {cnt} новостей, {len(srcs)} источников: {', '.join(srcs)}")
    print()

    print("--- Длина заголовков ---")
    print(f"  символы: min={min(title_lens_chars)} max={max(title_lens_chars)} "
          f"mean={np.mean(title_lens_chars):.1f} median={np.median(title_lens_chars):.1f}")
    print(f"  слова:   min={min(title_lens_words)} max={max(title_lens_words)} "
          f"mean={np.mean(title_lens_words):.1f} median={np.median(title_lens_words):.1f}")
    print()

    print("--- Длина текста тела новости ---")
    print(f"  символы: min={min(text_lens_chars)} max={max(text_lens_chars)} "
          f"mean={np.mean(text_lens_chars):.1f} median={np.median(text_lens_chars):.1f}")
    print(f"  слова:   min={min(text_lens_words)} max={max(text_lens_words)} "
          f"mean={np.mean(text_lens_words):.1f} median={np.median(text_lens_words):.1f}")
    print()

    print("--- Временной диапазон ---")
    ts = [it["published_at"] for it in items]
    print(f"  от {min(ts)} до {max(ts)}, разброс {max(ts) - min(ts)}")
    print()

    print("--- Проверка на пропуски/дубликаты ---")
    missing_text = sum(1 for it in items if not it.get("text", "").strip())
    dup_titles = n - len({it["title"] for it in items})
    dup_ids = n - len({it["news_id"] for it in items})
    print(f"  новостей без текста (только заголовок): {missing_text}")
    print(f"  дублирующихся заголовков: {dup_titles}")
    print(f"  дублирующихся news_id: {dup_ids}")
    print("=" * 70)


def make_plots(items: list[dict], out_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates

    out_dir.mkdir(exist_ok=True)

    # 1) распределение новостей по источникам
    sources = Counter(it["source"] for it in items)
    fig, ax = plt.subplots(figsize=(8, 4))
    names, counts = zip(*sources.most_common())
    ax.barh(names, counts, color="#4C72B0")
    ax.set_xlabel("Число новостей")
    ax.set_title("Распределение новостей по источникам")
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(out_dir / "sources_distribution.png", dpi=140)
    plt.close(fig)

    # 2) временная шкала публикаций, цвет = истинное событие
    events = sorted({it.get("true_event_id", "—") for it in items})
    color_map = {ev: plt.cm.tab10(i) for i, ev in enumerate(events)}
    fig, ax = plt.subplots(figsize=(9, 4))
    for ev in events:
        sub = [it for it in items if it.get("true_event_id") == ev]
        xs = [it["published_at"] for it in sub]
        ys = [it["source"] for it in sub]
        ax.scatter(xs, ys, label=ev, color=color_map[ev], s=80, edgecolor="black", zorder=3)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))
    fig.autofmt_xdate()
    ax.set_title("Публикации во времени по источникам (цвет = истинное событие)")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8, borderaxespad=0)
    ax.grid(axis="x", linestyle=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(out_dir / "publication_timeline.png", dpi=140)
    plt.close(fig)

    # 3) распределение длины текста (слов)
    text_lens_words = [len(it.get("text", "").split()) for it in items]
    title_lens_words = [len(it["title"].split()) for it in items]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(title_lens_words, bins=range(0, max(title_lens_words) + 2), alpha=0.7, label="заголовок")
    ax.hist(text_lens_words, bins=range(0, max(text_lens_words) + 2), alpha=0.7, label="текст")
    ax.set_xlabel("Длина в словах")
    ax.set_ylabel("Число новостей")
    ax.set_title("Распределение длины заголовков и текстов")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "text_length_hist.png", dpi=140)
    plt.close(fig)

    print(f"Графики сохранены в {out_dir}/: sources_distribution.png, "
          f"publication_timeline.png, text_length_hist.png")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/sample_news.json")
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--out-dir", default="eda_outputs")
    args = parser.parse_args()

    items = load_raw(Path(args.data))
    text_report(items)

    if not args.no_plots:
        make_plots(items, Path(args.out_dir))


if __name__ == "__main__":
    main()
