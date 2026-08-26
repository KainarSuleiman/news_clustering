"""Smoke-тест обвязки FastAPI-сервиса (роутинг, сортировка по времени,
сериализация) с подменой энкодера на офлайн-заглушку — не требует сети/
скачивания модели. Проверка качества самой модели не входит в этот тест
(см. evaluate.py, который использует реальный sentence-transformers).
"""
import json
from pathlib import Path

from fastapi.testclient import TestClient

import src.encoder as encoder_module
import src.service as service_module
from evaluate import TfidfFallbackEncoder


def _load_items():
    path = Path(__file__).parent.parent / "data" / "sample_news.json"
    return json.loads(path.read_text(encoding="utf-8"))


def test_cluster_batch_endpoint_smoke():
    items = _load_items()
    texts = [f"{it['title']}. {it['text']}" for it in items]
    fake_encoder = TfidfFallbackEncoder(texts)

    encoder_module.get_default_encoder = lambda: fake_encoder
    service_module.get_default_encoder = lambda: fake_encoder
    service_module._clusterer = service_module.OnlineEventClusterer(
        service_module.ClusteringThresholds()
    )

    client = TestClient(service_module.app)
    payload = {
        "items": [
            {
                "news_id": it["news_id"],
                "title": it["title"],
                "text": it["text"],
                "source": it["source"],
                "published_at": it["published_at"],
            }
            for it in items
        ]
    }

    resp = client.post("/cluster/batch", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert len(data["results"]) == len(items)
    assert data["latency_ms_per_item_avg"] >= 0
    assert "is_duplicate" in data["results"][0]

    resp2 = client.get("/clusters")
    assert resp2.status_code == 200
    clusters = resp2.json()
    assert len(clusters) > 0

    # проверяем эндпоинт таймлайна на первом попавшемся кластере
    first_event_id = clusters[0]["event_id"]
    resp_tl = client.get(f"/clusters/{first_event_id}/timeline")
    assert resp_tl.status_code == 200
    timeline = resp_tl.json()
    assert timeline["event_id"] == first_event_id
    assert len(timeline["entries"]) >= 1

    resp3 = client.get("/health")
    assert resp3.status_code == 200
    assert resp3.json() == {"status": "ok"}


if __name__ == "__main__":
    test_cluster_batch_endpoint_smoke()
    print("OK   test_cluster_batch_endpoint_smoke")
