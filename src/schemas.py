"""Pydantic-модели для входа/выхода сервиса кластеризации новостей."""
from __future__ import annotations

from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, Field


class NewsItem(BaseModel):
    """Одна новость на входе."""

    news_id: str
    title: str
    text: str = ""
    source: str
    published_at: datetime


class NewsBatch(BaseModel):
    """Пакет новостей для обработки за один вызов."""

    items: list[NewsItem]


ScoreBucket = Literal["low", "medium", "high"]


class ClusterResult(BaseModel):
    """Результат кластеризации одной новости."""

    news_id: str
    event_id: str
    score: float = Field(ge=0.0, le=1.0)
    score_bucket: ScoreBucket
    representative_headline: str
    is_duplicate: bool = False
    duplicate_of: Optional[str] = None


class ClusterBatchResponse(BaseModel):
    results: list[ClusterResult]
    latency_ms_per_item_avg: float


class ClusterState(BaseModel):
    """Публичное представление состояния одного активного кластера (для отладки/мониторинга)."""

    event_id: str
    size: int
    representative_headline: str
    first_seen: datetime
    last_seen: datetime
    sources: list[str]
    news_ids: list[str]


class TimelineEntry(BaseModel):
    """Одна публикация в хронологии события — для динамики по времени/источникам."""

    news_id: str
    source: str
    headline: str
    published_at: datetime


class EventTimeline(BaseModel):
    event_id: str
    entries: list[TimelineEntry]
    sources_first_seen: dict[str, datetime]  # когда каждый источник впервые написал

