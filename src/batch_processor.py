import asyncio
from collections import defaultdict
from dataclasses import dataclass
import json
import logging
from uuid import uuid4

from src.llm_client import LLMClient
from src.settings import Settings


logger = logging.getLogger(__name__)


@dataclass
class BatchResult:
    """
    Объект, возвращаемый процессором в качестве результата на один запрос
    """
    content: str
    tokens_used: int


@dataclass
class BatchItem:
    """
    Объект, описывающий один запрос в процессор.
    """
    id: str  # уникальный идентификатор запроса
    messages: list[dict[str, str]]
    model: str | None
    temperature: float
    max_tokens: int | None
    future: asyncio.Future[BatchResult]


class BatchProcessor:
    """
    Класс, который хранит очередь, запускает worker и принимает запросы через `submit()`
    """
    def __init__(self, client: LLMClient, settings: Settings) -> None:
        self.client = client
        self.settings = settings
        self.queue: asyncio.Queue[BatchItem] = asyncio.Queue()
        self._task: asyncio.Task[None] | None = None

    async def start(self) -> None:
        # Метод, запускающий обработчик запросов
        # Запускаем в event loop задачу `self._worker`
        # и присваиваем в `self._task`.
        # Присваивание `self._task` необходимо, чтобы мы
        # могли корректно остановить обработку при завершении программы
        # Логика обработки запросов должна быть реализована в `self._worker`
        self._task = asyncio.create_task(self._worker())

    async def stop(self) -> None:
        # Метод, останавливающий выполнение корутины
        # В которой исполняется цикл обработчика
        if self._task is None:
            return

        # Отменяем задачу и дожидаемся завершения
        self._task.cancel()
        try:
            await self._task
        except asyncio.CancelledError:
            pass

    async def submit(
        self,
        messages: list[dict[str, str]],
        model: str | None,
        temperature: float,
        max_tokens: int | None,
    ) -> BatchResult:
        # В этом методе необходимо реализовать логику producer
        # На основе входных данных создаётся объект BatchItem
        # Затем он кладётся в очередь и мы дожидаемся завершения его обработки.
        loop = asyncio.get_running_loop()
        future: asyncio.Future[BatchResult] = loop.create_future()

        item = BatchItem(
            id=uuid4().hex,
            messages=messages,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            future=future,
        )

        await self.queue.put(item)
        return await future

    async def _worker(self) -> None:
        # В этом методе необходимо реализовать бесконечный цикл
        # обработки входящих в очередь запросов
        # Логика аналогична примеру consumer, представленному выше
        # Предполагается, что в этом методе будет реализована только
        # логика ожидания и сборки батча в бесконечном цикле
        # Вся логика по обработке батча будет реализована в `self._process_batch`
        while True:
            await asyncio.sleep(self.settings.batch_window_ms / 1000)

            batch: list[BatchItem] = []
            while not self.queue.empty() and len(batch) < self.settings.batch_size:
                batch.append(await self.queue.get())

            if not batch:
                continue

            await self._process_batch(batch)

    async def _process_batch(self, batch: list[BatchItem]) -> None:
        # Этот метод должен разбивать входящий батч на минибатчи по ключу
        # Ключом является кортеж (model, temperature, max_tokens)
        # Каждый минибатч обрабатывается методом `self._process_prompt_batch`
        # Подсказка: полезно использовать `asyncio.gather`
        grouped: dict[tuple[str, float, int], list[BatchItem]] = defaultdict(list)

        for item in batch:
            key = (
                item.model or self.settings.default_model,
                item.temperature,
                item.max_tokens or self.settings.max_tokens,
            )
            grouped[key].append(item)

        await asyncio.gather(
            *[
                self._process_prompt_batch(
                    model=model,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    batch=items,
                )
                for (model, temperature, max_tokens), items in grouped.items()
            ]
        )

    async def _process_prompt_batch(
        self,
        model: str,
        temperature: float,
        max_tokens: int,
        batch: list[BatchItem],
    ) -> None:
        # 1. Подготовьте сообщение (`self._build_batch_messages`)
        # 2. Сделайте вызов модели
        # Советуем передавать параметр `max_tokens=(max_tokens + 64) * len(batch)`
        # Подумайте, почему `max_tokens * len(batch)` может быть недостаточно?
        # 3. Проведите парсинг результатов (`self._parse_batch_response`)
        # 4. Положите в каждый future его результат, либо вызовите ошибку
        try:
            messages = self._build_batch_messages(batch)
            response = await self.client.create_chat_completion(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=(max_tokens + 256) * len(batch),
            )

            message = response.choices[0].message
            content = message.content or "{}"
            parsed = self._parse_batch_response(content)

            for item in batch:
                item_content = parsed.get(item.id)
                if item_content is None:
                    if not item.future.done():
                        item.future.set_exception(
                            ValueError(f"Нет ответа для {item.id}")
                        )
                    continue

                if not item.future.done():
                    item.future.set_result(
                        BatchResult(
                            content=item_content,
                            tokens_used=0,
                        )
                    )
        except Exception as exc:
            logger.exception("Ошибка при обработке батча (%d элементов)", len(batch))
            for item in batch:
                if not item.future.done():
                    item.future.set_exception(exc)

    def _build_batch_messages(self, batch: list[BatchItem]) -> list[dict[str, str]]:
        # Сбор набора запросов в один
        # Внимательно ознакомьтесь с реализацией
        tasks = [
            {
                "id": item.id,
                "messages": item.messages,
            }
            for item in batch
        ]

        system_prompt = (
            "Ты обрабатываешь несколько независимых пользовательских запросов. "
            "Для каждого запроса верни отдельный ответ. "
            "Не смешивай данные между запросами. "
            "Верни только валидный JSON без Markdown. "
            "Формат ответа: "
            '{"results": [{"id": "<id>", "content": "<answer>"}]}.'
        )

        user_prompt = (
            "Обработай следующие запросы:\n"
            f"{json.dumps(tasks, ensure_ascii=False)}"
        )

        return [
            {
                "role": "system",
                "content": system_prompt,
            },
            {
                "role": "user",
                "content": user_prompt,
            },
        ]

    def _parse_batch_response(self, content: str) -> dict[str, str]:
        # Парсинг ответа LLM в словарь вида {id: response}
        # Внимательно ознакомьтесь с реализацией
        cleaned = content.strip()
        if cleaned.startswith("```"):
            lines = cleaned.splitlines()
            if lines and lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            cleaned = "\n".join(lines).strip()

        start_idx = cleaned.find("{")
        end_idx = cleaned.rfind("}")
        if start_idx != -1 and end_idx != -1 and end_idx >= start_idx:
            cleaned = cleaned[start_idx : end_idx + 1]

        payload = json.loads(cleaned)
        results = payload.get("results", [])

        if not isinstance(results, list):
            raise ValueError("поле results должно быть списком")

        parsed: dict[str, str] = {}
        for result in results:
            item_id = result.get("id")
            item_content = result.get("content")
            if isinstance(item_id, str) and isinstance(item_content, str):
                parsed[item_id] = item_content

        return parsed