"""Online (потоковая) кластеризация новостей по событиям.

Алгоритм — incremental nearest-centroid clustering ("leader-follower"),
дополненный:
  - временным окном активности кластера (не сравниваем с кластерами,
    которые давно "затихли" — экономит время и снижает ложные склейки
    несвязанных по времени похожих тем);
  - лёгкой проверкой пересечения сущностей в "серой зоне" score, чтобы
    не склеивать разные события на одну тему (см. src/entities.py);
  - пост-обработкой после каждой новости: проверкой объединения с другим
    активным кластером и "выселением" участника, переставшего быть похожим
    на актуальный центроид (см. ПРАВКА #3 ниже) — чистый greedy leader-
    follower такого не делает и один раз принятое решение уже не пересматривает.

Требует только эмбеддинг новости на входе (add()), поэтому не зависит от
конкретного энкодера — encoder.py и clustering.py можно тестировать
независимо.
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta

import numpy as np

from .entities import entity_overlap_ratio, extract_entities


@dataclass
class _Cluster:
    event_id: str
    centroid: np.ndarray  # текущий (нормализованный) центроид — ПРОИЗВОДНАЯ от _sum, см. update()
    size: int = 0
    news_ids: list[str] = field(default_factory=list)
    sources: set[str] = field(default_factory=set)
    entities: set[str] = field(default_factory=set)
    first_seen: datetime | None = None
    last_seen: datetime | None = None
    # заголовок, ближе всего к АКТУАЛЬНОМУ центроиду — пересчитывается
    # целиком при каждом update()/remove_member(), см. ПРАВКА #2
    representative_headline: str = ""
    _rep_sim: float = -1.0
    # для динамики события: хронология (published_at, source, news_id, headline)
    history: list[tuple[datetime, str, str, str]] = field(default_factory=list)
    # эмбеддинги отдельных новостей (не только центроид) — нужны для честной
    # проверки на дубли и для пересчёта representative_headline/центроида
    # при "выселении" участника (remove_member)
    _member_embeddings: list[np.ndarray] = field(default_factory=list)
    # сущности каждой отдельной новости — нужны, чтобы корректно пересчитать
    # self.entities при remove_member (self.entities — это union, из одного
    # только union нельзя "вычесть" вклад конкретного элемента)
    _member_entities: list[set[str]] = field(default_factory=list)
    # ПРАВКА #1: сырая (ненормализованная) сумма эмбеддингов участников.
    # Это и есть источник истины для центроида. centroid = normalize(_sum)
    # вычисляется заново при каждом изменении состава, а не накапливается
    # через повторную нормализацию самого centroid (в этом была ошибка).
    _sum: np.ndarray | None = None

    # -- обновление состава ------------------------------------------------

    def update(
        self,
        embedding: np.ndarray,
        news_id: str,
        source: str,
        headline: str,
        entities: set[str],
        published_at: datetime,
    ) -> None:
        """Добавляет новость в кластер. embedding уже L2-нормализован
        (это гарантирует вызывающий код в OnlineEventClusterer.add())."""
        self._member_embeddings.append(embedding)
        self._member_entities.append(entities)

        # ПРАВКА #1: копим СЫРУЮ сумму, а не перенормированное на каждом шаге
        # среднее. centroid = normalize(_sum) — тогда после N обновлений
        # _sum действительно равен сумме N эмбеддингов, как и должно быть,
        # без накопления ошибки от повторных нормализаций.
        self._sum = embedding.copy() if self._sum is None else self._sum + embedding
        norm = np.linalg.norm(self._sum)
        self.centroid = self._sum / norm if norm > 0 else self._sum.copy()

        self.size += 1
        self.news_ids.append(news_id)
        self.sources.add(source)
        self.entities |= entities
        self.history.append((published_at, source, news_id, headline))

        if self.first_seen is None or published_at < self.first_seen:
            self.first_seen = published_at
        if self.last_seen is None or published_at > self.last_seen:
            self.last_seen = published_at

        self._refresh_representative()

    def remove_member(self, idx: int) -> tuple[str, np.ndarray, set[str], tuple]:
        """"Выселяет" участника с индексом idx (используется механизмом
        разделения ошибочно склеенного кластера, см. ПРАВКА #3 в
        OnlineEventClusterer._try_split_cluster). Пересчитывает всё
        агрегированное состояние (centroid, entities, sources, first/last_seen,
        representative_headline) с нуля по оставшимся участникам — то есть
        честно, а не "вычитанием", которое для множеств/минимумов/максимумов
        некорректно в общем случае.

        Возвращает (news_id, embedding, entities, history_row) удалённого
        участника — чтобы вызывающий код мог попробовать пристроить его
        в другой кластер или завести для него новый.
        """
        news_id = self.news_ids.pop(idx)
        embedding = self._member_embeddings.pop(idx)
        entities = self._member_entities.pop(idx)
        history_row = self.history.pop(idx)

        self.size -= 1

        if self._member_embeddings:
            self._sum = np.sum(self._member_embeddings, axis=0)
            norm = np.linalg.norm(self._sum)
            self.centroid = self._sum / norm if norm > 0 else self._sum.copy()
        else:
            self._sum = None
            self.centroid = np.zeros_like(embedding)

        self.sources = {h[1] for h in self.history}
        self.entities = set().union(*self._member_entities) if self._member_entities else set()
        self.first_seen = min((h[0] for h in self.history), default=None)
        self.last_seen = max((h[0] for h in self.history), default=None)

        self._refresh_representative()
        return news_id, embedding, entities, history_row

    def merge_from(self, other: "_Cluster") -> None:
        """Вливает другой кластер в этот (используется при объединении двух
        ранее созданных активных кластеров, см. ПРАВКА #3 в
        OnlineEventClusterer._try_merge_cluster). `other` после вызова не
        модифицируется — его состояние просто копируется сюда."""
        if other._sum is not None:
            self._sum = other._sum.copy() if self._sum is None else self._sum + other._sum
            norm = np.linalg.norm(self._sum)
            self.centroid = self._sum / norm if norm > 0 else self._sum.copy()

        self.size += other.size
        self.news_ids.extend(other.news_ids)
        self.sources |= other.sources
        self.entities |= other.entities
        self.history.extend(other.history)
        self._member_embeddings.extend(other._member_embeddings)
        self._member_entities.extend(other._member_entities)

        if other.first_seen is not None and (self.first_seen is None or other.first_seen < self.first_seen):
            self.first_seen = other.first_seen
        if other.last_seen is not None and (self.last_seen is None or other.last_seen > self.last_seen):
            self.last_seen = other.last_seen

        self._refresh_representative()

    # -- внутреннее ---------------------------------------------------------

    def _refresh_representative(self) -> None:
        """ПРАВКА #2: заново находит участника, максимально похожего на
        ТЕКУЩИЙ (актуальный) центроид, среди ВСЕХ участников кластера —
        а не полагается на сходство, посчитанное когда-то в момент вставки
        относительно уже устаревшего центроида."""
        if not self._member_embeddings:
            self.representative_headline = ""
            self._rep_sim = -1.0
            return
        sims = [float(np.dot(self.centroid, e)) for e in self._member_embeddings]
        best_idx = int(np.argmax(sims))
        self.representative_headline = self.history[best_idx][3]
        self._rep_sim = sims[best_idx]

    def member_similarities(self) -> np.ndarray:
        """Похожесть каждого участника на текущий центроид — используется
        для поиска "выселяемого" участника в _try_split_cluster."""
        if not self._member_embeddings:
            return np.array([])
        return np.array([float(np.dot(self.centroid, e)) for e in self._member_embeddings])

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

    t_low: float = 0.55   # ниже — гарантированно новый кластер / признак того,
                           # что участник кластеру больше не подходит (сплит)
    t_high: float = 0.78  # выше — склеиваем без доп. проверок
    time_window: timedelta = timedelta(days=5)
    min_entity_overlap: float = 0.15  # порог для "серой зоны" (t_low..t_high)
    dup_threshold: float = 0.97  # порог похожести на КОНКРЕТНУЮ новость -> дубль/републикация
    # ПРАВКА #3: порог для слияния ДВУХ УЖЕ СУЩЕСТВУЮЩИХ активных кластеров.
    # Выше t_high намеренно: объединение двух целых кластеров — более
    # тяжёлое по последствиям и труднее обратимое действие, чем решение по
    # одной новости, поэтому требуем больше уверенности.
    merge_threshold: float = 0.83


class OnlineEventClusterer:
    """Хранит активные кластеры и присваивает новостям event_id по мере
    поступления. Предполагается вызов add() в хронологическом порядке
    (публикации отсортированы по published_at) — это важно для корректной
    работы time_window и для честной online-семантики.

    ПРАВКА #3 (в дополнение к leader-follower): после каждой новости
    выполняются две проверки-коррекции, отсутствовавшие в чисто greedy
    версии:
      - _try_merge_cluster — не сблизился ли центроид кластера с другим
        активным кластером настолько, что их пора объединить;
      - _try_split_cluster — не перестал ли какой-то участник кластера
        (обычно попавший туда через "серую зону" entity-overlap) быть
        похож на актуальный центроид; если да — он "выселяется" и получает
        шанс пристроиться в более подходящий кластер или образовать новый.

    Поскольку слияние может "переименовать" event_id (один из двух id
    поглощается), а разделение может "переселить" уже виденную новость в
    другой кластер, добавлены:
      - resolve_event_id() — разрешает id, поглощённый слиянием, в актуальный;
      - pop_reassignments() — отдаёт и очищает список news_id, чьё событие
        изменилось задним числом (нужно потребителю API/оценки, чтобы
        обновить свои записи).
    """

    def __init__(self, thresholds: ClusteringThresholds | None = None):
        self.thresholds = thresholds or ClusteringThresholds()
        self._clusters: dict[str, _Cluster] = {}
        self._event_id_redirects: dict[str, str] = {}
        self._reassignments: dict[str, str] = {}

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

        event_id — актуальный на момент возврата идентификатор события
        (уже разрешённый через resolve_event_id, если он оказался вовлечён
        в слияние в рамках этого же вызова).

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
                embedding, news_id, source, headline, news_entities, published_at,
            )
            touched_event_id = best_cluster.event_id
            score = best_sim
        else:
            touched_event_id = self._create_cluster(
                embedding, news_id, source, headline, news_entities, published_at
            )
            # ПРАВКА #4: раньше здесь возвращался жёстко зашитый score=1.0
            # для ЛЮБОГО нового кластера — это стирало реальный сигнал
            # "насколько это было близко к слиянию" и вводило в заблуждение
            # (в evaluate.py одиночное событие показывало score=1.000 (high),
            # как будто это уверенно подтверждённое совпадение, хотя на
            # самом деле оно ни с чем не совпало). Теперь честно возвращаем
            # реальную похожесть на ближайший активный кластер на момент
            # решения — тогда score_bucket корректно покажет "low"/"medium"
            # вместо искусственного "high". Если конкурентов не было вовсе
            # (best_cluster is None — это самая первая новость в принципе
            # или все кластеры "затихли" вне time_window) — score=0.0:
            # сравнивать было не с чем, и это честнее, чем изображать
            # уверенность в несуществовавшем совпадении.
            score = max(0.0, best_sim) if best_cluster is not None else 0.0

        # ПРАВКА #3: пост-обработка — даём себе шанс исправить структуру
        # кластеров, а не только принимать текущее решение необратимо.
        touched_event_id = self._try_merge_cluster(
            self._clusters[touched_event_id], published_at
        )
        self._try_split_cluster(self._clusters[touched_event_id], published_at)

        return (
            self.resolve_event_id(touched_event_id),
            float(score),
            self._bucket(score),
            is_duplicate,
            duplicate_of,
        )

    def resolve_event_id(self, event_id: str) -> str:
        """Разрешает id, который мог быть поглощён слиянием, в актуальный
        (следует цепочке редиректов, если слияний было несколько подряд)."""
        seen: set[str] = set()
        while event_id in self._event_id_redirects and event_id not in seen:
            seen.add(event_id)
            event_id = self._event_id_redirects[event_id]
        return event_id

    def pop_reassignments(self) -> dict[str, str]:
        """Отдаёт и очищает список news_id, чьё событие изменилось задним
        числом (после merge/split) с момента последнего вызова. Сервис/
        evaluate.py должны периодически забирать это, чтобы держать свои
        внешние записи (news_id -> event_id) в актуальном состоянии."""
        out = dict(self._reassignments)
        self._reassignments.clear()
        return out

    def representative_headline(self, event_id: str) -> str:
        return self._clusters[self.resolve_event_id(event_id)].representative_headline

    def get_timeline(self, event_id: str) -> list[dict]:
        """Хронология публикаций внутри события — основа "динамики события"
        (доп. требование задания: "строить динамику события по времени и
        источникам")."""
        return self._clusters[self.resolve_event_id(event_id)].timeline()

    def get_sources_timeline(self, event_id: str) -> dict[str, list[datetime]]:
        return self._clusters[self.resolve_event_id(event_id)].sources_timeline()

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
    ) -> str:
        event_id = f"evt_{uuid.uuid4().hex[:10]}"
        cluster = _Cluster(event_id=event_id, centroid=embedding.copy(), size=0)
        cluster.update(embedding, news_id, source, headline, entities, published_at)
        self._clusters[event_id] = cluster
        # ПРАВКА #4: score для новой новости больше не выдумывается здесь —
        # он решается в месте вызова (add()/_try_split_cluster), где известна
        # реальная похожесть на ближайший активный кластер (или её отсутствие).
        return event_id

    def _bucket(self, score: float) -> str:
        t = self.thresholds
        if score >= t.t_high:
            return "high"
        if score >= t.t_low:
            return "medium"
        return "low"

    # -- ПРАВКА #3: объединение и разделение --------------------------------

    def _try_merge_cluster(self, cluster: _Cluster, now: datetime) -> str:
        """После апдейта проверяет, не сблизился ли центроид кластера с
        каким-то ДРУГИМ активным кластером настолько, что их пора объединить.
        Это то самое "объединение ранее созданных кластеров", которого не
        хватало в чисто greedy-версии: там кластеры, once created, никогда
        больше не пересматривались.

        ВАЖНО: одной похожести центроидов НЕДОСТАТОЧНО для решения о слиянии
        ЦЕЛЫХ кластеров, даже если сходство очень высокое. Центроид — это
        усреднённое направление, и два кластера могут иметь близкие центроиды
        просто потому, что это один и тот же ЖАНР новости (например, "пожар
        → эвакуация → десятки тысяч жителей"), а не потому, что это одно и
        то же РЕАЛЬНОЕ событие — см. в тестовых данных spokane_fires и
        hawk_fire_reno: два разных пожара в разных городах, но с почти
        идентичной структурой заголовка. Поэтому здесь применяется та же
        логика, что и в _should_merge для отдельной новости: центроидное
        сходство — необходимое, но не достаточное условие; дополнительно
        требуется пересечение по конкретным именованным сущностям
        (топоним/название/организация), подтверждающее, что это один и тот
        же реальный референт, а не просто похожий шаблон истории. Проверка
        пропускается, только если ни у одного из кластеров вообще не нашлось
        извлекаемых сущностей (тогда сравнивать нечем, и полагаемся на то,
        что merge_threshold и так строже t_high).

        Делает не более одного слияния за вызов (с наиболее похожим другим
        кластером) — без транзитивного замыкания по цепочке; при устойчивом
        дрейфе центроидов последующие вызовы add() доведут слияние само.

        Возвращает event_id кластера-результата (после возможного слияния —
        это может быть event_id другого кластера, если он стал "выжившим")."""
        others = [c for c in self._active_clusters(now) if c.event_id != cluster.event_id]
        if not others:
            return cluster.event_id

        sims = np.array([float(np.dot(cluster.centroid, o.centroid)) for o in others])
        idx = int(np.argmax(sims))
        if sims[idx] < self.thresholds.merge_threshold:
            return cluster.event_id

        other = others[idx]

        # Похожесть центроидов пройдена — но это только необходимое условие.
        # Требуем ещё пересечения по сущностям, если оно вообще измеримо.
        if cluster.entities and other.entities:
            overlap = entity_overlap_ratio(cluster.entities, other.entities)
            if overlap < self.thresholds.min_entity_overlap:
                return cluster.event_id

        # каноническим оставляем event_id более раннего события — стабильнее
        # для внешних потребителей, которые могли его уже где-то запомнить
        if (
            other.first_seen is not None
            and cluster.first_seen is not None
            and other.first_seen < cluster.first_seen
        ):
            survivor, absorbed = other, cluster
        else:
            survivor, absorbed = cluster, other

        absorbed_news_ids = list(absorbed.news_ids)  # снимок до слияния
        survivor.merge_from(absorbed)
        del self._clusters[absorbed.event_id]
        self._event_id_redirects[absorbed.event_id] = survivor.event_id
        for nid in absorbed_news_ids:
            self._reassignments[nid] = survivor.event_id

        return survivor.event_id

    def _try_split_cluster(self, cluster: _Cluster, now: datetime) -> None:
        """Проверяет, не "утянула" ли за собой последняя склейка (особенно
        через "серую зону" entity-overlap) участника, который на самом деле
        уже не похож на итоговый (сместившийся) центроид кластера — и если
        да, "выселяет" его и пытается пристроить в более подходящий кластер
        или заводит для него новый. Это механизм разделения ошибочно
        склеенного кластера, отсутствовавший в чисто greedy-версии.

        Выселяет не более одного (самого несхожего) участника за вызов —
        чтобы не превратить один пограничный случай в каскад пересборок.
        Не трогает кластеры размером ≤ 2 (эвикшен в них вырождается в
        "переименование", а не в содержательное разделение)."""
        if cluster.size <= 2:
            return

        sims = cluster.member_similarities()
        if sims.size == 0:
            return
        worst_idx = int(np.argmin(sims))
        if sims[worst_idx] >= self.thresholds.t_low:
            return  # все участники всё ещё приемлемо похожи на центроид

        published_at, source, news_id, headline = cluster.history[worst_idx]
        embedding = cluster._member_embeddings[worst_idx]

        _, embedding, entities, _ = cluster.remove_member(worst_idx)

        other_active = [c for c in self._active_clusters(now) if c.event_id != cluster.event_id]
        best_other, best_sim = self._best_match(embedding, other_active)
        if best_other is not None and self._should_merge(best_sim, best_other, entities):
            best_other.update(embedding, news_id, source, headline, entities, published_at)
            new_home = best_other.event_id
        else:
            new_home = self._create_cluster(
                embedding, news_id, source, headline, entities, published_at
            )

        self._reassignments[news_id] = self.resolve_event_id(new_home)
