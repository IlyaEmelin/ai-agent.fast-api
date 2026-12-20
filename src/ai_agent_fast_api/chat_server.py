import os
import time
from typing import Annotated, Literal

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException
from openai import AsyncOpenAI, OpenAIError
from pydantic import BaseModel, Field
from pyexpat.errors import messages
from pygments.lexer import default
from watchfiles import awatch

app = FastAPI()

# Загружаем переменные окружения из `.env` файла
# для настройки переменных доступа к LLM-провайдеру
load_dotenv()

TOKEN = os.environ["TOKEN"]
BASE_URL = os.environ["BASE_URL"]


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str = Field(
        ...,
        min_length=1,
        max_length=4000,
        description="Содержимое сообщения.",
    )


class ChatRequest(BaseModel):
    # Ваш код здесь:
    # Создайте Pydantic модель для запроса
    messages: Annotated[list[ChatMessage], Field(
        min_length=1,
        max_length=100,
        description="История сообщений диалога.",
    )]
    model: str = "openrouter/free"
    temperature: Annotated[
        float,
        Field(
            default=0.7,
            ge=0.0,
            le=2.0,
            description="Параметр случайности генерации.",
        )
    ]


class ChatResponse(BaseModel):
    # Ваш код здесь:
    # Создайте Pydantic модель для ответа сервера
    response: str
    tokens_used: int
    latency_ms: float

def get_openai_client() -> AsyncOpenAI:
    """
    Создает и возвращает асинхронный клиент OpenAI API.

    Используется как dependency в FastAPI для внедрения клиента
    в обработчики запросов.
    """
    return AsyncOpenAI(
        base_url=BASE_URL,
        api_key=TOKEN,
    )


@app.post("/chat", response_model=ChatResponse)
async def chat(
    request: ChatRequest,
    client: Annotated[AsyncOpenAI, Depends(get_openai_client)],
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
    # Ваш код здесь:
    # - Сделайте корректный вызов LLM
    # - Посчитайте latency
    # - Посчитайте кол-во токенов
    # - Не забывайте про обработку ошибок
    # - В конце верните объект типа ChatResponse
    started_at = time.perf_counter()
    try:
        response = await client.responses.create(
            model=request.model,
            messages=[
                message.model_dump()
                for message in request.messages
            ],
            temperature=request.temperature,
        )
    except OpenAIError as exc:
        raise HTTPException(
            status_code=502,
            default=f"Ошибка при обращении к LLM: {exc}"
        )
    latency_ms = int((time.perf_counter() - started_at) * 1000)

    if not response.output_text:
        raise HTTPException(status_code=502, detail="LLM вернула пустой ответ")

    tokens_used = response.usage.total_tokens if response.usage else 0
    message = response.choices[0].message
    content = message.content or ""
    return ChatResponse(
        response=content,
        tokens_used=tokens_used,
        latency_ms=round(latency_ms, 2),
    )