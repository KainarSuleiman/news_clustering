"""Тесты ядра online-кластеризации на синтетических эмбеддингах — не требуют
загрузки реальной модели, проверяют именно логику алгоритма (пороги,
временное окно, entity-фильтр в серой зоне)."""
from datetime import datetime, timedelta

import numpy as np

from src.clustering import ClusteringThresholds, OnlineEventClusterer
from src.entities import extract_entities


def unit(v):
    v = np.array(v, dtype=np.float32)
    return v / np.linalg.norm(v)


def test_paraphrases_merge_into_same_cluster():
    clusterer = OnlineEventClusterer()
    t0 = datetime(2026, 1, 1, 10, 0)

    e1, s1, b1, _, _ = clusterer.add(
        "n1", unit([1.0, 0.0, 0.0]), "SourceA",
        "Землетрясение в Турции унесло жизни 50 человек",
        "магнитудой 6.5", t0,
    )
    # почти идентичный эмбеддинг (перефразировка другим СМИ)
    e2, s2, b2, _, _ = clusterer.add(
        "n2", unit([0.99, 0.02, 0.0]), "SourceB",
        "В Турции произошло землетрясение, погибли 50 человек",
        "магнитуда 6.5 по шкале Рихтера", t0 + timedelta(hours=1),
    )

    assert e1 == e2
    assert b2 == "high"
    assert clusterer.get_state()[0].size == 2


def test_different_events_same_topic_stay_separate():
    """Ключевой критерий задания: похожие по теме, но разные события НЕ
    должны склеиваться."""
    clusterer = OnlineEventClusterer(
        ClusteringThresholds(t_low=0.55, t_high=0.9, min_entity_overlap=0.2)
    )
    t0 = datetime(2026, 1, 1, 10, 0)

    e1, _, _, _, _ = clusterer.add(
        "n1", unit([1.0, 0.0, 0.0]), "SourceA",
        "Землетрясение в Турции: 50 погибших",
        "город Анкара, магнитуда 6.5", t0,
    )
    # похоже по теме ("землетрясение") -> в "серой зоне" (0.8), но другая
    # страна/цифры/дата сильно позже -> entity-фильтр должен помешать склейке
    e2, _, b2, _, _ = clusterer.add(
        "n2", unit([0.8, 0.6, 0.0]), "SourceC",
        "Землетрясение в Японии: 12 погибших",
        "город Осака, магнитуда 5.8", t0 + timedelta(days=30),
    )

    # Новость должна образовать НОВЫЙ кластер, а не влиться в "Турцию":
    # entity-фильтр в серой зоне (0.55 <= sim < 0.9) не даёт склеить события
    # с разными странами/цифрами, несмотря на схожесть темы.
    assert e1 != e2
    assert clusterer.get_state()[1].size == 1


def test_time_window_prevents_stale_merge():
    clusterer = OnlineEventClusterer(
        ClusteringThresholds(t_low=0.5, t_high=0.7, time_window=timedelta(days=2))
    )
    t0 = datetime(2026, 1, 1, 10, 0)
    e1, _, _, _, _ = clusterer.add(
        "n1", unit([1.0, 0.0, 0.0]), "SourceA", "Событие A", "детали", t0,
    )
    # эмбеддинг идентичный, но кластер давно "затих" -> должен создаться новый
    e2, _, _, _, _ = clusterer.add(
        "n2", unit([1.0, 0.0, 0.0]), "SourceB", "Похожее на A", "детали",
        t0 + timedelta(days=10),
    )
    assert e1 != e2


def test_new_unknown_event_creates_new_cluster():
    clusterer = OnlineEventClusterer()
    t0 = datetime(2026, 1, 1, 10, 0)
    e1, s1, b1, _, _ = clusterer.add(
        "n1", unit([1.0, 0.0, 0.0]), "SourceA", "Уникальная новость", "", t0,
    )
    e2, s2, b2, _, _ = clusterer.add(
        "n2", unit([0.0, 1.0, 0.0]), "SourceB", "Совсем другая новость", "",
        t0 + timedelta(minutes=5),
    )
    assert e1 != e2
    assert clusterer.get_state()[0].size == 1
    assert clusterer.get_state()[1].size == 1


def test_entity_extraction_ignores_sentence_initial_noise():
    """Регрессия на реальный баг: обычные слова, capitalized только из-за
    начала предложения ("Десятки", "Около", "Губернатор"), не должны
    считаться сущностями и топить реальное совпадение (например, общий
    топоним) в entity_overlap_ratio."""
    text_a = (
        "Десятки тысяч эвакуированы из-за пожара в штате Невада. "
        "Пожар, известный как Hawk Fire, распространился с предгорий "
        "Сьерра-Невады в сторону Рино, охватив более 4450 гектаров. "
        "Пострадали не менее шести человек, объявлен режим ЧС."
    )
    text_b = (
        "Тысячи жителей Рино эвакуированы из-за нового пожара. "
        "Около 90 000 человек получили приказ эвакуироваться. "
        "Губернатор Невады ввёл режим ЧС в округе Уошо и активировал "
        "Национальную гвардию для борьбы с огнём."
    )
    entities_a = extract_entities(text_a)
    entities_b = extract_entities(text_b)

    # шумовые "сущности" (просто первые слова предложений) не должны попасть в множество
    for noise in ("ENT:десятки", "ENT:пострадали", "ENT:тысячи", "ENT:около", "ENT:губернатор"):
        assert noise not in entities_a | entities_b, f"{noise} не должно быть сущностью"

    # при этом общий топоним "Рино" должен быть найден в обоих текстах
    assert "ENT:рино" in entities_a
    assert "ENT:рино" in entities_b


def test_representative_headline_is_closest_to_centroid():
    clusterer = OnlineEventClusterer()
    t0 = datetime(2026, 1, 1, 10, 0)
    clusterer.add(
        "n1", unit([1.0, 0.0, 0.0]), "SourceA",
        "коротко: землетрясение", "", t0,
    )
    clusterer.add(
        "n2", unit([0.995, 0.05, 0.0]), "SourceB",
        "Подробный разбор: мощное землетрясение в регионе, есть жертвы",
        "", t0 + timedelta(minutes=10),
    )
    state = clusterer.get_state()[0]
    assert state.size == 2
    assert state.representative_headline in {
        "коротко: землетрясение",
        "Подробный разбор: мощное землетрясение в регионе, есть жертвы",
    }


def test_near_duplicate_is_flagged():
    """Републикация того же материала (почти идентичный текст/эмбеддинг)
    должна не только попасть в тот же кластер, но и получить is_duplicate=True
    с указанием, дублем какой именно новости она является."""
    clusterer = OnlineEventClusterer()
    t0 = datetime(2026, 1, 1, 10, 0)

    e1, _, _, dup1, of1 = clusterer.add(
        "n1", unit([1.0, 0.0, 0.0]), "SourceA",
        "Землетрясение в Турции", "детали", t0,
    )
    assert dup1 is False

    # почти идентичный эмбеддинг -> републикация/зеркало того же материала
    e2, _, _, dup2, of2 = clusterer.add(
        "n2", unit([0.999, 0.001, 0.0]), "SourceA_mirror",
        "Землетрясение в Турции", "детали", t0 + timedelta(minutes=1),
    )
    assert e1 == e2
    assert dup2 is True
    assert of2 == "n1"

    # обычная перефразировка другим СМИ (похоже, но не идентично) -> НЕ дубль
    e3, _, _, dup3, of3 = clusterer.add(
        "n3", unit([0.9, 0.3, 0.0]), "SourceB",
        "В Турции произошло землетрясение", "иначе сформулировано",
        t0 + timedelta(hours=1),
    )
    assert dup3 is False


def test_timeline_tracks_chronology_and_sources():
    clusterer = OnlineEventClusterer()
    t0 = datetime(2026, 1, 1, 10, 0)

    e1, *_ = clusterer.add(
        "n1", unit([1.0, 0.0, 0.0]), "SourceA", "Заголовок 1", "", t0,
    )
    clusterer.add(
        "n2", unit([0.99, 0.05, 0.0]), "SourceB", "Заголовок 2", "",
        t0 + timedelta(hours=2),
    )

    timeline = clusterer.get_timeline(e1)
    assert [item["news_id"] for item in timeline] == ["n1", "n2"]
    assert timeline[0]["published_at"] == t0

    sources_tl = clusterer.get_sources_timeline(e1)
    assert set(sources_tl.keys()) == {"SourceA", "SourceB"}
    assert sources_tl["SourceB"][0] == t0 + timedelta(hours=2)


if __name__ == "__main__":
    import sys
    import traceback

    tests = [v for k, v in list(globals().items()) if k.startswith("test_")]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"OK   {t.__name__}")
        except AssertionError:
            failed += 1
            print(f"FAIL {t.__name__}")
            traceback.print_exc()
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
