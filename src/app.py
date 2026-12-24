import logging
import time
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.sse import EventSourceResponse, format_sse_event
from openai import OpenAIError
from pydantic import BaseModel, Field
from qdrant_client import QdrantClient
from slowapi.errors import RateLimitExceeded
from slowapi import _rate_limit_exceeded_handler

from src.batch_processor import BatchProcessor
from src.llm_client import LLMClient
from src.settings import Settings, get_settings
from src.rate_limit import get_limiter, get_chat_rate_limit


logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()

    logging.basicConfig(level=settings.log_level)
    logger.setLevel(settings.log_level)

    app.state.qdrant_client = QdrantClient(
        host=settings.qdrant_host,
        port=settings.qdrant_port,
    )
    app.state.llm_client = LLMClient(settings)
    app.state.batch_processor = BatchProcessor(
        client=app.state.llm_client,
        settings=settings,
    )
    await app.state.batch_processor.start()

    logger.info("сервис запущен")
    logger.info("base_url: %s", settings.base_url)
    logger.info("default_model: %s", settings.default_model)
    logger.info("max_tokens: %d", settings.max_tokens)
    logger.info("log_level: %s", settings.log_level)
    logger.info("debug: %s", settings.debug)
    logger.info("qdrant_host: %s", settings.qdrant_host)
    logger.info("qdrant_port: %d", settings.qdrant_port)
    logger.info("batch_size: %d", settings.batch_size)
    logger.info("batch_window_ms: %d", settings.batch_window_ms)
    logger.info("max_concurrent_requests: %d", settings.max_concurrent_requests)

    yield

    await app.state.batch_processor.stop()
    await app.state.llm_client.close()
    app.state.qdrant_client.close()


app = FastAPI(lifespan=lifespan)
limiter = get_limiter()
app.state.limiter = limiter
app.add_exception_handler(
    RateLimitExceeded,
    # Формирует JSON-ответ 429 с описанием превышенного лимита
    _rate_limit_exceeded_handler,
)


def get_qdrant_client(request: Request) -> QdrantClient:
    return request.app.state.qdrant_client


def get_llm_client(request: Request) -> LLMClient:
    return request.app.state.llm_client


def get_batch_processor(request: Request) -> BatchProcessor:
    return request.app.state.batch_processor


class ChatMessage(BaseModel):
    role: Literal["user", "system", "assistant"] = "user"
    content: str = Field(
        ...,
        min_length=1,
        max_length=4000,
        description="Содержимое сообщения.",
        examples=["Привет! Расскажи кратко, зачем нужен батчинг?"],
    )


class ChatRequest(BaseModel):
    messages: list[ChatMessage] = Field(
        ...,
        min_length=1,
        max_length=100,
        description="История сообщений диалога.",
    )
    model: str | None = Field(
        default=None,
        examples=[None],
    )
    max_tokens: int | None = Field(
        default=None,
        examples=[None],
    )
    temperature: float = Field(
        default=0.7,
        ge=0.0,
        le=2.0,
        description="Параметр случайности генерации.",
    )


class ChatResponse(BaseModel):
    response: str
    tokens_used: int
    latency_ms: float
    time_to_first_token: float


def _calc_elapsed_ms(started_at: float) -> float:
    return round((time.perf_counter() - started_at) * 1000, 2)


def _get_or_calc_time_to_first_token(
    started_at: float,
    time_to_first_token: float | None,
) -> float:
    if time_to_first_token is None:
        return _calc_elapsed_ms(started_at)
    return time_to_first_token


@app.get("/health")
async def health(
    settings: Annotated[Settings, Depends(get_settings)],
) -> dict[str, str]:
    return {
        "status": "ok",
        "model": settings.default_model,
    }


@app.get("/rag/query")
def rag_query(
    qdrant_client: Annotated[QdrantClient, Depends(get_qdrant_client)],
) -> dict[str, list[str]]:
    collections = qdrant_client.get_collections()
    return {
        "collections": [collection.name for collection in collections.collections],
    }


@app.post("/chat", response_model=ChatResponse)
@limiter.limit(get_chat_rate_limit)
async def chat(
    request: Request,
    payload: ChatRequest,
    llm_client: Annotated[LLMClient, Depends(get_llm_client)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> ChatResponse:
    """
    Отправляет историю сообщений в языковую модель
    и возвращает сгенерированный ответ.

    Args:
        payload: Параметры запроса и история диалога.
        llm_client: Асинхронный клиент LLM API с семафором.

    Returns:
        ChatResponse: Ответ модели, количество использованных
        токенов и время выполнения запроса.

    Raises:
        HTTPException:
            - 502 при ошибке взаимодействия с OpenAI API.
            - 500 при внутренних ошибках сервера.
    """
    try:
        started_at = time.perf_counter()
        response = await llm_client.create_chat_completion(
            model=payload.model or settings.default_model,
            messages=[message.model_dump() for message in payload.messages],
            temperature=payload.temperature,
            max_tokens=payload.max_tokens or settings.max_tokens,
        )

        latency_ms = _calc_elapsed_ms(started_at)

        message = response.choices[0].message
        content = message.content or ""

        tokens_used = 0
        if response.usage is not None:
            tokens_used = response.usage.total_tokens or 0

        return ChatResponse(
            response=content,
            tokens_used=tokens_used,
            latency_ms=latency_ms,
            time_to_first_token=latency_ms,
        )

    except OpenAIError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"OpenAI API error: {exc}",
        )

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Internal server error",
        )


@app.post("/chat/stream")
@limiter.limit(get_chat_rate_limit)
async def chat_stream(
    request: Request,
    payload: ChatRequest,
    llm_client: Annotated[LLMClient, Depends(get_llm_client)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> EventSourceResponse:
    async def token_generator() -> AsyncIterator[str | bytes]:
        try:
            started_at = time.perf_counter()
            time_to_first_token: float | None = None

            stream = await llm_client.create_chat_completion(
                model=payload.model or settings.default_model,
                messages=[message.model_dump() for message in payload.messages],
                temperature=payload.temperature,
                max_tokens=payload.max_tokens or settings.max_tokens,
                stream=True,
            )

            async for chunk in stream:
                if not chunk.choices:
                    continue

                content = chunk.choices[0].delta.content
                if content is None or not content:
                    continue

                time_to_first_token = _get_or_calc_time_to_first_token(
                    started_at,
                    time_to_first_token,
                )

                yield format_sse_event(data_str=content)

            time_to_first_token = _get_or_calc_time_to_first_token(
                started_at,
                time_to_first_token,
            )

            yield format_sse_event(
                event="done",
                data_str=json.dumps(
                    {"time_to_first_token": time_to_first_token},
                    ensure_ascii=False,
                ),
            )

        except OpenAIError as exc:
            yield format_sse_event(
                event="error",
                data_str=json.dumps(
                    {"detail": f"OpenAI API error: {exc}"},
                    ensure_ascii=False,
                ),
            )

        except Exception:
            yield format_sse_event(
                event="error",
                data_str=json.dumps(
                    {"detail": "Internal server error"},
                    ensure_ascii=False,
                ),
            )

    return EventSourceResponse(token_generator())


@app.post("/chat/batch", response_model=ChatResponse)
@limiter.limit(get_chat_rate_limit)
async def chat_batch(
    request: Request,
    payload: ChatRequest,
    batch_processor: Annotated[BatchProcessor, Depends(get_batch_processor)],
) -> ChatResponse:
    try:
        started_at = time.perf_counter()
        result = await batch_processor.submit(
            messages=[message.model_dump() for message in payload.messages],
            model=payload.model,
            temperature=payload.temperature,
            max_tokens=payload.max_tokens,
        )
        latency_ms = _calc_elapsed_ms(started_at)

        return ChatResponse(
            response=result.content,
            tokens_used=result.tokens_used,
            latency_ms=latency_ms,
            time_to_first_token=latency_ms,
        )

    except OpenAIError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"OpenAI API error: {exc}",
        )

    except Exception:
        logger.exception("Внутренняя ошибка в /chat/batch")
        raise HTTPException(
            status_code=500,
            detail="Internal server error",
        )
