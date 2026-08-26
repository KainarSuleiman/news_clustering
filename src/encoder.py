"""Обёртка над лёгким мультиязычным bi-encoder'ом.

Модель по умолчанию — paraphrase-multilingual-MiniLM-L12-v2:
- ~118M параметров, ~470 МБ на диске, свободно работает на CPU;
- explicitly обучена на задаче paraphrase identification, что напрямую
  соответствует нашей подзадаче "это переформулировка того же события?";
- покрывает ~50 языков (в т.ч. RU/EN), под требование "разные СМИ" на
  разных языках.

Дообучение не требуется (см. условие задания) — используется как есть.
"""
from __future__ import annotations

import os
from functools import lru_cache

import numpy as np

DEFAULT_MODEL_NAME = os.environ.get(
    "NEWS_CLUSTERING_MODEL", "paraphrase-multilingual-MiniLM-L12-v2"
)


class Encoder:
    def __init__(self, model_name: str = DEFAULT_MODEL_NAME, device: str = "cpu"):
        # Импорт внутри __init__, чтобы модуль можно было импортировать
        # (и тестировать логику кластеризации) без установленного
        # sentence-transformers / скачанной модели.
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self._model = SentenceTransformer(model_name, device=device)

    def encode(self, texts: list[str]) -> np.ndarray:
        """Возвращает L2-нормализованные эмбеддинги (N, dim), float32."""
        embeddings = self._model.encode(
            texts,
            batch_size=32,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return embeddings.astype(np.float32)

    @staticmethod
    def build_text(title: str, text: str, max_chars: int = 1000) -> str:
        """Формирует единый текст для энкодинга: заголовок важнее тела,
        поэтому дублируем его перед телом, тело обрезаем (латентность/шум)."""
        body = (text or "").strip()[:max_chars]
        return f"{title.strip()}. {body}".strip()


@lru_cache(maxsize=1)
def get_default_encoder() -> Encoder:
    """Синглтон энкодера для сервиса (модель грузится один раз в процессе)."""
    return Encoder()
