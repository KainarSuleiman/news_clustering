"""FastAPI-сервис инференса: принимает пакет новостей, возвращает
event_id/score/representative_headline для каждой.

Запуск:
    uvicorn src.service:app --host 0.0.0.0 --port 8000

Состояние кластеров хранится в памяти процесса (один OnlineEventClusterer
на процесс) — соответствует online-семантике задания: сервис можно кормить
новостями пачками в хронологическом порядке, кластеры "живут" между
вызовами. Для прод-масштабирования состояние стоит вынести во внешнее
хранилище (redis/faiss index + БД метаданных кластеров) — см. README.
"""
from __future__ import annotations

import time

from fastapi import FastAPI

from .clustering import ClusteringThresholds, OnlineEventClusterer
from .encoder import get_default_encoder
from .schemas import (
    ClusterBatchResponse,
    ClusterResult,
    ClusterState,
    EventTimeline,
    NewsBatch,
    TimelineEntry,
)

app = FastAPI(title="News Event Clustering", version="0.1.0")

# Один инстанс на процесс — реализует online-накопление состояния между вызовами.
_clusterer = OnlineEventClusterer(ClusteringThresholds())


@app.post("/cluster/batch", response_model=ClusterBatchResponse)
def cluster_batch(batch: NewsBatch) -> ClusterBatchResponse:
    encoder = get_default_encoder()

    # Обрабатываем строго в хронологическом порядке — важно для online-семантики
    # (time_window, "что было раньше — то и определяет кластер").
    items = sorted(batch.items, key=lambda it: it.published_at)

    texts = [encoder.build_text(it.title, it.text) for it in items]
    t0 = time.perf_counter()
    embeddings = encoder.encode(texts)
    encode_ms = (time.perf_counter() - t0) * 1000

    results: list[ClusterResult] = []
    t1 = time.perf_counter()
    for item, emb in zip(items, embeddings):
        event_id, score, bucket, is_duplicate, duplicate_of = _clusterer.add(
            news_id=item.news_id,
            embedding=emb,
            source=item.source,
            headline=item.title,
            raw_text=item.text,
            published_at=item.published_at,
        )
        results.append(
            ClusterResult(
                news_id=item.news_id,
                event_id=event_id,
                score=score,
                score_bucket=bucket,
                representative_headline=_clusterer.representative_headline(event_id),
                is_duplicate=is_duplicate,
                duplicate_of=duplicate_of,
            )
        )
    cluster_ms = (time.perf_counter() - t1) * 1000

    total_ms = encode_ms + cluster_ms
    avg_ms = total_ms / len(items) if items else 0.0

    return ClusterBatchResponse(results=results, latency_ms_per_item_avg=avg_ms)


@app.get("/clusters", response_model=list[ClusterState])
def list_clusters() -> list[ClusterState]:
    """Отладочный эндпоинт: текущее состояние всех активных кластеров."""
    return [
        ClusterState(
            event_id=c.event_id,
            size=c.size,
            representative_headline=c.representative_headline,
            first_seen=c.first_seen,
            last_seen=c.last_seen,
            sources=sorted(c.sources),
            news_ids=c.news_ids,
        )
        for c in _clusterer.get_state()
    ]


@app.get("/clusters/{event_id}/timeline", response_model=EventTimeline)
def cluster_timeline(event_id: str) -> EventTimeline:
    """Динамика события: хронология публикаций и момент, когда каждый
    источник впервые написал об этом (доп. требование задания)."""
    entries = _clusterer.get_timeline(event_id)
    sources_tl = _clusterer.get_sources_timeline(event_id)
    return EventTimeline(
        event_id=event_id,
        entries=[TimelineEntry(**e) for e in entries],
        sources_first_seen={src: times[0] for src, times in sources_tl.items()},
    )


@app.post("/reset")
def reset() -> dict:
    """Сбросить состояние (для тестов/повторных прогонов на новых данных)."""
    global _clusterer
    _clusterer = OnlineEventClusterer(ClusteringThresholds())
    return {"status": "ok"}


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}
