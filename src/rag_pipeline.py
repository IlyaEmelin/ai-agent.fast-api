import asyncio
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
from qdrant_client import AsyncQdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from sentence_transformers import SentenceTransformer

from src.llm_client import LLMClient
from src.settings import Settings, get_settings


logger = logging.getLogger(__name__)

DEFAULT_CORPUS_PATH = Path("rag-data/corpus.json")
DEFAULT_VECTORS_PATH = Path("rag-data/vecs.npy")


async def initialize_rag_collection(
    qdrant_client: AsyncQdrantClient,
    collection_name: str | Settings = "course_rag",
    corpus_path: str | Path = DEFAULT_CORPUS_PATH,
    vectors_path: str | Path = DEFAULT_VECTORS_PATH,
) -> None:
    """Проверяет наличие коллекции в Qdrant и при необходимости создаёт её."""
    if isinstance(collection_name, Settings):
        collection_name = collection_name.rag_collection_name

    if await qdrant_client.collection_exists(collection_name=collection_name):
        logger.info("Коллекция %s уже существует", collection_name)
        return

    with Path(corpus_path).open(encoding="utf-8") as f:
        corpus: list[dict[str, Any]] = json.load(f)

    vectors = np.load(Path(vectors_path))
    vector_size = int(vectors.shape[1])

    await qdrant_client.create_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(
            size=vector_size,
            distance=Distance.COSINE,
        ),
    )

    points = [
        PointStruct(
            id=idx,
            vector=vector.tolist(),
            payload={"text": item["text"]},
        )
        for idx, (item, vector) in enumerate(zip(corpus, vectors, strict=True))
    ]

    await qdrant_client.upsert(
        collection_name=collection_name,
        points=points,
    )
    logger.info(
        "Коллекция %s создана, загружено %d чанков",
        collection_name,
        len(points),
    )


class RAGPipeline:
    """Пайплайн для поиска релевантных чанков в Qdrant и генерации ответа через LLM."""

    def __init__(
        self,
        qdrant_client: AsyncQdrantClient,
        llm_client: LLMClient,
        embedding_model: SentenceTransformer,
        settings: Settings | str | None = None,
        *,
        collection_name: str | None = None,
        top_k: int | None = None,
        model: str | None = None,
        max_tokens: int | None = None,
    ) -> None:
        resolved_settings: Settings | None = None
        if isinstance(settings, Settings):
            resolved_settings = settings
        elif isinstance(settings, str) and collection_name is None:
            collection_name = settings
        else:
            try:
                resolved_settings = get_settings()
            except Exception:
                resolved_settings = None

        self._qdrant_client = qdrant_client
        self._llm_client = llm_client
        self._embedding_model = embedding_model
        self._collection_name = collection_name or (
            resolved_settings.rag_collection_name
            if resolved_settings is not None
            else "course_rag"
        )
        self._top_k = (
            top_k
            if top_k is not None
            else (
                resolved_settings.rag_top_k
                if resolved_settings is not None
                else 3
            )
        )
        self._model = model or (
            resolved_settings.default_model
            if resolved_settings is not None
            else "openrouter/free"
        )
        self._max_tokens = (
            max_tokens
            if max_tokens is not None
            else (
                resolved_settings.max_tokens
                if resolved_settings is not None
                else 1000
            )
        )

    async def answer(self, question: str) -> dict[str, Any]:
        """Строит эмбеддинг вопроса, ищет чанки в Qdrant и генерирует ответ через LLM."""
        raw_vector = await asyncio.to_thread(
            self._embedding_model.encode,
            f"query: {question}",
            normalize_embeddings=True,
        )
        query_vector = (
            raw_vector.tolist()
            if hasattr(raw_vector, "tolist")
            else list(raw_vector)
        )

        search_result = await self._qdrant_client.query_points(
            collection_name=self._collection_name,
            query=query_vector,
            limit=self._top_k,
            with_payload=True,
        )

        sources = [
            {
                "text": point.payload["text"],
                "score": float(point.score),
            }
            for point in search_result.points
            if point.payload and "text" in point.payload
        ]

        context = "\n\n".join(source["text"] for source in sources)

        messages = [
            {
                "role": "system",
                "content": (
                    "Ты помощник, который отвечает на вопросы пользователя "
                    "на основе предоставленного контекста. "
                    "Используй только факты из контекста."
                ),
            },
            {
                "role": "user",
                "content": f"Контекст:\n{context}\n\nВопрос: {question}",
            },
        ]

        response = await self._llm_client.create_chat_completion(
            model=self._model,
            messages=messages,
            max_tokens=self._max_tokens,
        )

        message = response.choices[0].message
        answer_text = message.content or ""

        return {
            "answer": answer_text,
            "sources": sources,
        }

