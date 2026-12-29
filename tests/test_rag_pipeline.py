import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import numpy as np
from fastapi.testclient import TestClient

from src.app import app, get_rag_pipeline
from src.rag_pipeline import RAGPipeline, initialize_rag_collection
from src.settings import Settings


def _make_settings() -> Settings:
    return Settings(
        openai_api_key="sk-test-key",
        base_url="http://localhost:11434/v1",
        rag_collection_name="course_rag",
        embedding_model_name="intfloat/multilingual-e5-base",
        rag_top_k=3,
    )


def test_initialize_rag_collection_skips_when_exists() -> None:
    qdrant_client = AsyncMock()
    qdrant_client.collection_exists.return_value = True

    asyncio.run(
        initialize_rag_collection(
            qdrant_client=qdrant_client,
            collection_name="course_rag",
        )
    )

    qdrant_client.collection_exists.assert_awaited_once_with(
        collection_name="course_rag",
    )
    qdrant_client.create_collection.assert_not_awaited()
    qdrant_client.upsert.assert_not_awaited()


def test_initialize_rag_collection_creates_and_upserts() -> None:
    qdrant_client = AsyncMock()
    qdrant_client.collection_exists.return_value = False

    asyncio.run(
        initialize_rag_collection(
            qdrant_client=qdrant_client,
            collection_name="course_rag",
        )
    )

    qdrant_client.collection_exists.assert_awaited_once_with(
        collection_name="course_rag",
    )
    qdrant_client.create_collection.assert_awaited_once()
    qdrant_client.upsert.assert_awaited_once()
    upsert_kwargs = qdrant_client.upsert.await_args.kwargs
    assert upsert_kwargs["collection_name"] == "course_rag"
    assert len(upsert_kwargs["points"]) == 100
    assert "text" in upsert_kwargs["points"][0].payload


def test_rag_pipeline_answer() -> None:
    settings = _make_settings()

    embedding_model = MagicMock()
    embedding_model.encode.return_value = np.array([0.1, 0.2, 0.3], dtype="float32")

    qdrant_client = AsyncMock()
    qdrant_client.query_points.return_value = SimpleNamespace(
        points=[
            SimpleNamespace(
                payload={"text": "Первый релевантный чанк"},
                score=0.91,
            ),
            SimpleNamespace(
                payload={"text": "Второй релевантный чанк"},
                score=0.85,
            ),
        ]
    )

    llm_client = AsyncMock()
    llm_client.create_chat_completion.return_value = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content="Ответ, сформированный моделью"),
            )
        ]
    )

    pipeline = RAGPipeline(
        qdrant_client=qdrant_client,
        llm_client=llm_client,
        embedding_model=embedding_model,
        settings=settings,
    )

    result = asyncio.run(pipeline.answer("Как оформить возврат?"))

    embedding_model.encode.assert_called_once_with(
        "query: Как оформить возврат?",
        normalize_embeddings=True,
    )
    qdrant_client.query_points.assert_awaited_once_with(
        collection_name="course_rag",
        query=[0.10000000149011612, 0.20000000298023224, 0.30000001192092896],
        limit=3,
        with_payload=True,
    )
    llm_client.create_chat_completion.assert_awaited_once()

    assert result == {
        "answer": "Ответ, сформированный моделью",
        "sources": [
            {
                "text": "Первый релевантный чанк",
                "score": 0.91,
            },
            {
                "text": "Второй релевантный чанк",
                "score": 0.85,
            },
        ],
    }


def test_rag_query_endpoint() -> None:
    pipeline_stub = AsyncMock()
    pipeline_stub.answer.return_value = {
        "answer": "Ответ, сформированный моделью",
        "sources": [
            {
                "text": "Текст найденного чанка",
                "score": 0.91,
            }
        ],
    }
    app.dependency_overrides[get_rag_pipeline] = lambda: pipeline_stub

    try:
        client = TestClient(app)
        response = client.post(
            "/rag/query",
            json={"question": "Как оформить возврат?"},
        )
        assert response.status_code == 200
        assert response.json() == {
            "answer": "Ответ, сформированный моделью",
            "sources": [
                {
                    "text": "Текст найденного чанка",
                    "score": 0.91,
                }
            ],
        }
        pipeline_stub.answer.assert_awaited_once_with("Как оформить возврат?")
    finally:
        app.dependency_overrides.pop(get_rag_pipeline, None)
