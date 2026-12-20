import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated, Literal
import logging

from fastapi import Depends, FastAPI, HTTPException
from openai import AsyncOpenAI, OpenAIError
from pydantic import BaseModel, Field
from src.settings import Settings, get_settings


logger = logging.getLogger(__name__)

@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()

    logging.basicConfig(level=settings.log_level)
    logger.setLevel(settings.log_level)

    logger.info("Сервис запущен")
    logger.info("base_url: %s", settings.base_url)
    logger.info("default_model: %s", settings.default_model)
    logger.info("max_tokens: %d", settings.max_tokens)
    logger.info("log_level: %s", settings.log_level)
    logger.info("debug: %s", settings.debug)
    yield


app = FastAPI(lifespan=lifespan)


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str = Field(
        ...,
        min_length=1,
        max_length=4000,
        description="Содержимое сообщения.",
    )


class ChatRequest(BaseModel):
    messages: list[ChatMessage] = Field(
        ...,
        min_length=1,
        max_length=100,
        description="История сообщений диалога.",
    )
    model: str | None = None
    max_tokens: int | None = None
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


def get_openai_client(
    settings: Annotated[Settings, Depends(get_settings)],
) -> AsyncOpenAI:
    """
    Создаёт и возвращает асинхронный клиент OpenAI API.

    Используется как dependency в FastAPI для внедрения клиента
    в обработчики запросов.
    """
    return AsyncOpenAI(
        base_url=settings.base_url,
        api_key=settings.openai_api_key,
    )


@app.get("/health")
async def health(
    settings: Annotated[Settings, Depends(get_settings)],
) -> dict[str, str]:
    return {
        "status": "ok",
        "model": settings.default_model,
    }


@app.post("/chat", response_model=ChatResponse)
async def chat(
    request: ChatRequest,
    client: Annotated[AsyncOpenAI, Depends(get_openai_client)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> ChatResponse:
    """
    Отправляет историю сообщений в языковую модель
    и возвращает сгенерированный ответ.

    Args:
        request: Параметры запроса и история диалога.
        client: Асинхронный клиент OpenAI API.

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
        response = await client.chat.completions.create(
            model=request.model or settings.default_model,
            messages=[message.model_dump() for message in request.messages],
            temperature=request.temperature,
            max_tokens=request.max_tokens or settings.max_tokens,
        )

        latency_ms = (time.perf_counter() - started_at) * 1000

        message = response.choices[0].message
        content = message.content or ""

        tokens_used = 0
        if response.usage is not None:
            tokens_used = response.usage.total_tokens or 0

        return ChatResponse(
            response=content,
            tokens_used=tokens_used,
            latency_ms=round(latency_ms, 2),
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

