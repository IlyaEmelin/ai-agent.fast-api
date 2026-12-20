import asyncio

from httpx import AsyncClient


async def main():
    # Создаём клиента с помощью контекстного менеджера
    # для корректного освобождения ресурсов
    async with AsyncClient(base_url="http://localhost:8000") as client:
        response = await client.get("/")
        print(response.json())

        response = await client.get("/users/42")
        print(response.json())


if __name__ == "__main__":
    # Запуск асинхронной функции в event loop
    asyncio.run(main())