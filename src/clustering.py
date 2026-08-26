"""Online (потоковая) кластеризация новостей по событиям.

Алгоритм — incremental nearest-centroid clustering ("leader-follower"),
дополненный:
  - временным окном активности кластера (не сравниваем с кластерами,
    которые давно "затихли" — экономит время и снижает ложные склейки
    несвязанных по времени похожих тем);
  - лёгкой проверкой пересечения сущностей в "серой зоне" score, чтобы
    не склеивать разные события на одну тему (см. src/entities.py).

Требует только эмбеддинг новости на входе (add()), поэтому не зависит от
конкретного энкодера — encoder.py и clustering.py можно тестировать
независимо.
"""
from __future__ import annotations

import itertools
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta

import numpy as np

from .entities import entity_overlap_ratio, extract_entities


@dataclass
class _Cluster:
    event_id: str
    centroid: np.ndarray  # текущий (нормализованный) центроид
    size: int = 0
    news_ids: list[str] = field(default_factory=list)
    sources: set[str] = field(default_factory=set)
    entities: set[str] = field(default_factory=set)
    first_seen: datetime | None = None
    last_seen: datetime | None = None
    # заголовок ближе всего к центроиду на данный момент — репрезентативный
    representative_headline: str = ""
    _rep_sim: float = -1.0
    # для динамики события: хронология (published_at, source, news_id, headline)
    history: list[tuple[datetime, str, str, str]] = field(default_factory=list)
    # эмбеддинги отдельных новостей (не только центроид) — нужны для честной
    # проверки на дубли: похожесть на центроид ≠ похожесть на конкретную
    # уже виденную новость (особенно после многих апдейтов центроид "размывается")
    _member_embeddings: list[np.ndarray] = field(default_factory=list)

    def update(
        self,
        embedding: np.ndarray,
        news_id: str,
        source: str,
        headline: str,
        entities: set[str],
        published_at: datetime,
        sim_to_old_centroid: float,
    ) -> None:
        # инкрементальное среднее эмбеддингов + ре-нормализация (косинус)
        self.centroid = (self.centroid * self.size + embedding) / (self.size + 1)
        norm = np.linalg.norm(self.centroid)
        if norm > 0:
            self.centroid = self.centroid / norm

        self.size += 1
        self.news_ids.append(news_id)
        self.sources.add(source)
        self.entities |= entities
        self.history.append((published_at, source, news_id, headline))
        self._member_embeddings.append(embedding)

        if self.first_seen is None or published_at < self.first_seen:
            self.first_seen = published_at
        if self.last_seen is None or published_at > self.last_seen:
            self.last_seen = published_at

        # первая новость в кластере — всегда репрезентативна по умолчанию
        if sim_to_old_centroid > self._rep_sim or self.size == 1:
            self._rep_sim = sim_to_old_centroid
            self.representative_headline = headline

    def max_member_similarity(self, embedding: np.ndarray) -> tuple[float, str | None]:
        """Максимальная косинусная близость к КОНКРЕТНОЙ уже виденной новости
        в этом кластере (а не к усреднённому центроиду) — используется для
        обнаружения дублей/републикаций одного и того же материала."""
        if not self._member_embeddings:
            return -1.0, None
        sims = [float(np.dot(embedding, e)) for e in self._member_embeddings]
        idx = int(np.argmax(sims))
        return sims[idx], self.news_ids[idx]

    def timeline(self) -> list[dict]:
        """Хронология публикаций в кластере, отсортированная по времени —
        основа для "динамики события" (доп. требование задания)."""
        ordered = sorted(self.history, key=lambda h: h[0])
        return [
            {"published_at": ts, "source": src, "news_id": nid, "headline": hl}
            for ts, src, nid, hl in ordered
        ]

    def sources_timeline(self) -> dict[str, list[datetime]]:
        """Для каждого источника — моменты, когда он писал об этом событии.
        Позволяет увидеть, кто первым написал и как расходилась новость по СМИ."""
        result: dict[str, list[datetime]] = {}
        for ts, src, _nid, _hl in sorted(self.history, key=lambda h: h[0]):
            result.setdefault(src, []).append(ts)
        return result


@dataclass
class ClusteringThresholds:
    """Пороги подбираются на валидации (см. evaluate.py/threshold_search.py)
    максимизацией B-cubed F1."""

    t_low: float = 0.55   # ниже — гарантированно новый кластер
    t_high: float = 0.78  # выше — склеиваем без доп. проверок
    time_window: timedelta = timedelta(days=5)
    min_entity_overlap: float = 0.15  # порог для "серой зоны" (t_low..t_high)
    dup_threshold: float = 0.97  # порог похожести на КОНКРЕТНУЮ новость -> дубль/републикация


class OnlineEventClusterer:
    """Хранит активные кластеры и присваивает новостям event_id по мере
    поступления. Предполагается вызов add() в хронологическом порядке
    (публикации отсортированы по published_at) — это важно для корректной
    работы time_window и для честной online-семантики."""

    def __init__(self, thresholds: ClusteringThresholds | None = None):
        self.thresholds = thresholds or ClusteringThresholds()
        self._clusters: dict[str, _Cluster] = {}

    # -- публичный API ----------------------------------------------------

    def add(
        self,
        news_id: str,
        embedding: np.ndarray,
        source: str,
        headline: str,
        raw_text: str,
        published_at: datetime,
    ) -> tuple[str, float, str, bool, str | None]:
        """Возвращает (event_id, score, score_bucket, is_duplicate, duplicate_of).

        is_duplicate=True означает, что новость почти наверняка — републикация/
        дубль конкретной уже виденной новости (а не просто "то же событие",
        как при обычной склейке по центроиду) — duplicate_of содержит её news_id.
        """
        embedding = embedding / max(np.linalg.norm(embedding), 1e-9)
        # точка между заголовком и текстом — иначе конец заголовка и начало
        # текста могут случайно слиться в одну "многословную" сущность
        # (regex не видит границы предложения без терминальной пунктуации)
        news_entities = extract_entities(f"{headline}. {raw_text}")

        candidates = self._active_clusters(published_at)
        best_cluster, best_sim = self._best_match(embedding, candidates)

        is_duplicate = False
        duplicate_of: str | None = None

        if best_cluster is not None and self._should_merge(
            best_sim, best_cluster, news_entities
        ):
            dup_sim, dup_news_id = best_cluster.max_member_similarity(embedding)
            if dup_sim >= self.thresholds.dup_threshold:
                is_duplicate = True
                duplicate_of = dup_news_id

            best_cluster.update(
                embedding, news_id, source, headline, news_entities,
                published_at, best_sim,
            )
            event_id = best_cluster.event_id
            score = best_sim
        else:
            event_id, score = self._create_cluster(
                embedding, news_id, source, headline, news_entities, published_at
            )

        return event_id, float(score), self._bucket(score), is_duplicate, duplicate_of

    def representative_headline(self, event_id: str) -> str:
        return self._clusters[event_id].representative_headline

    def get_timeline(self, event_id: str) -> list[dict]:
        """Хронология публикаций внутри события — основа "динамики события"
        (доп. требование задания: "строить динамику события по времени и
        источникам")."""
        return self._clusters[event_id].timeline()

    def get_sources_timeline(self, event_id: str) -> dict[str, list[datetime]]:
        return self._clusters[event_id].sources_timeline()

    def get_state(self) -> list[_Cluster]:
        return list(self._clusters.values())

    # -- внутреннее --------------------------------------------------------

    def _active_clusters(self, now: datetime) -> list[_Cluster]:
        window = self.thresholds.time_window
        return [
            c for c in self._clusters.values()
            if c.last_seen is None or now - c.last_seen <= window
        ]

    @staticmethod
    def _best_match(
        embedding: np.ndarray, candidates: list[_Cluster]
    ) -> tuple[_Cluster | None, float]:
        if not candidates:
            return None, -1.0
        sims = np.array([float(np.dot(embedding, c.centroid)) for c in candidates])
        idx = int(np.argmax(sims))
        return candidates[idx], float(sims[idx])

    def _should_merge(
        self, sim: float, cluster: _Cluster, news_entities: set[str]
    ) -> bool:
        t = self.thresholds
        if sim >= t.t_high:
            return True
        if sim < t.t_low:
            return False
        # серая зона: доп. проверка по сущностям, чтобы не склеить разные
        # события на одну тему при случайно высокой текстовой близости
        overlap = entity_overlap_ratio(cluster.entities, news_entities)
        return overlap >= t.min_entity_overlap

    def _create_cluster(
        self,
        embedding: np.ndarray,
        news_id: str,
        source: str,
        headline: str,
        entities: set[str],
        published_at: datetime,
    ) -> tuple[str, float]:
        event_id = f"evt_{uuid.uuid4().hex[:10]}"
        cluster = _Cluster(
            event_id=event_id,
            centroid=embedding.copy(),
            size=0,
        )
        cluster.update(embedding, news_id, source, headline, entities, published_at, 1.0)
        self._clusters[event_id] = cluster
        # score для новой новости = уверенность, что это НОВОЕ событие;
        # для единообразия возвращаем 1.0 (сама с собой), а в API это будет
        # первая новость кластера, что и так видно по representative_headline
        return event_id, 1.0

    def _bucket(self, score: float) -> str:
        t = self.thresholds
        if score >= t.t_high:
            return "high"
        if score >= t.t_low:
            return "medium"
        return "low"
