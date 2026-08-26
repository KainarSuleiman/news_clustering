"""Проверка запущенного сервиса (uvicorn src.service:app) по HTTP:
1) обычный батч из sample_news.json,
2) обнаружение дубля (одна из новостей продублирована с новым news_id),
3) эндпоинт таймлайна для многоисточникового кластера.

Запуск (в отдельном терминале должен уже работать `uvicorn src.service:app`):
    pip install requests
    python test_api_manually.py
"""
import json
from pathlib import Path

import requests

BASE_URL = "http://localhost:8000"


def main() -> None:
    items = json.loads(Path("data/sample_news.json").read_text(encoding="utf-8"))

    # добавляем явный дубль одной из новостей (n2) с новым news_id/источником
    duplicate = dict(items[1])  # n2 — про Рино
    duplicate["news_id"] = "n2_dup"
    duplicate["source"] = "SomeAggregator"
    items_with_dup = items + [duplicate]

    payload = {
        "items": [
            {
                "news_id": it["news_id"],
                "title": it["title"],
                "text": it["text"],
                "source": it["source"],
                "published_at": it["published_at"],
            }
            for it in items_with_dup
        ]
    }

    print("=== POST /cluster/batch ===")
    resp = requests.post(f"{BASE_URL}/cluster/batch", json=payload)
    resp.raise_for_status()
    data = resp.json()
    print(f"latency_ms_per_item_avg = {data['latency_ms_per_item_avg']:.3f}")
    for r in data["results"]:
        dup_tag = f"  <-- DUPLICATE of {r['duplicate_of']}" if r["is_duplicate"] else ""
        print(f"  {r['news_id']:>8} event={r['event_id']:<14} score={r['score']:.3f} ({r['score_bucket']}){dup_tag}")

    dup_result = next(r for r in data["results"] if r["news_id"] == "n2_dup")
    assert dup_result["is_duplicate"], "Ожидался is_duplicate=True для n2_dup"
    print(f"\n[OK] n2_dup корректно помечен как дубль новости {dup_result['duplicate_of']}")

    print("\n=== GET /clusters ===")
    resp = requests.get(f"{BASE_URL}/clusters")
    resp.raise_for_status()
    clusters = resp.json()
    for c in clusters:
        print(f"  {c['event_id']:<14} size={c['size']}  sources={c['sources']}")

    # берём самый крупный кластер (должен быть Hawk Fire, 6+ источников) и смотрим таймлайн
    biggest = max(clusters, key=lambda c: c["size"])
    print(f"\n=== GET /clusters/{biggest['event_id']}/timeline ===")
    resp = requests.get(f"{BASE_URL}/clusters/{biggest['event_id']}/timeline")
    resp.raise_for_status()
    timeline = resp.json()
    for entry in timeline["entries"]:
        print(f"  {entry['published_at']}  [{entry['source']}]  {entry['headline'][:60]}")
    print("\nsources_first_seen:")
    for src, ts in timeline["sources_first_seen"].items():
        print(f"  {src}: {ts}")


if __name__ == "__main__":
    main()
