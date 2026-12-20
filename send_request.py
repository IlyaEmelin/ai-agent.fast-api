import asyncio

from httpx import AsyncClient


async def main():
    # Создаём клиента с помощью контекстного менеджера
    # для корректного освобождения ресурсов
    async with AsyncClient(
        base_url="http://127.0.0.1:8000",
        timeout=60.0,
        trust_env=False,
    ) as client:
        response = await client.post(
            "/chat",
            json={
                "model": "nvidia/nemotron-3-super-120b-a12b",
                "temperature": 0.7,
                "messages": [
                    {"role": "system", "content": "Ты полезный ассистент."},
                    {"role": "user", "content": "Привет! Объясни FastAPI простыми словами."},
                ],
            },
        )
        print("Status:", response.status_code)
        print(response.text)


if __name__ == "__main__":
    # Запуск асинхронной функции в event loop
    asyncio.run(main())