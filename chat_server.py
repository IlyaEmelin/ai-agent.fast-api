import asyncio
import json

import httpx

BASE_URL = "http://localhost:8000/chat"


async def run_test(
    client: httpx.AsyncClient,
    payload: dict,
) -> None:
    try:
        response = await client.post(
            BASE_URL,
            json=payload,
            timeout=30,
        )

        print("Status:", response.status_code)

        try:
            print(
                json.dumps(
                    response.json(),
                    indent=2,
                    ensure_ascii=False,
                )
            )
        except Exception:
            print(response.text)

    except Exception as exc:
        print("Request failed:", exc)


async def main():
    async with httpx.AsyncClient() as client:
        await run_test(
            client,
            {
                "model": "openrouter/free",
                "temperature": 0.7,
                "messages": [{"role": "user", "content": "Привет!"}],
            },
        )

        await run_test(
            client,
            {
                "temperature": 0.7,
                "messages": [{"role": "user", "content": ""}],
            },
        )

        await run_test(
            client,
            {
                "temperature": 3.0,
                "messages": [{"role": "user", "content": "Hello"}],
            },
        )

        await run_test(
            client,
            {
                "temperature": 0.7,
                "messages": [{"role": "user", "content": "x" * 4001}],
            },
        )

        await run_test(
            client,
            {
                "model": "definitely-not-existing-model",
                "temperature": 0.7,
                "messages": [{"role": "user", "content": "Hello"}],
            },
        )


if __name__ == "__main__":
    asyncio.run(main())