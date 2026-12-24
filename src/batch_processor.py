import asyncio
from dataclasses import dataclass

from openai import AsyncOpenAI

from src.settings import Settings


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
    def __init__(self, client: AsyncOpenAI, settings: Settings) -> None:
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
        ...

    async def _worker(self) -> None:
        # В этом методе необходимо реализовать бесконечный цикл
        # обработки входящих в очередь запросов
        # Логика аналогична примеру consumer, представленному выше
        # Предполагается, что в этом методе будет реализована только
        # логика ожидания и сборки батча в бесконечном цикле
        # Вся логика по обработке батча будет реализована в `self._process_batch`
        ...

    async def _process_batch(self, batch: list[BatchItem]) -> None:
        # Этот метод должен разбивать входящий батч на минибатчи по ключу
        # Ключом является кортеж (model, temperature, max_tokens)
        # Каждый минибатч обрабатывается методом `self._process_prompt_batch`
        # Подсказка: полезно использовать `asyncio.gather`
        ...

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
        ...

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
        payload = json.loads(content)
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