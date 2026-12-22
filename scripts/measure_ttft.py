import json
from statistics import mean

import httpx
from httpx_sse import connect_sse


BASE_URL = "http://localhost:8000"
REQUESTS_COUNT = 5


def build_payload() -> dict:
    return {
        "messages": [
            {
                "role": "user",
                "content": "Ответь одним коротким абзацем: зачем нужен streaming?",
            }
        ],
        "temperature": 0.1,
    }


def measure_chat(client: httpx.Client) -> float:
    response = client.post(
        f"{BASE_URL}/chat",
        json=build_payload(),
    )
    response.raise_for_status()
    data = response.json()
    return float(data["time_to_first_token"])


def measure_stream(client: httpx.Client) -> float:
    with connect_sse(
        client,
        "POST",
        f"{BASE_URL}/chat/stream",
        json=build_payload(),
    ) as event_source:
        event_source.response.raise_for_status()

        for sse in event_source.iter_sse():
            if sse.event == "error":
                payload = json.loads(sse.data)
                detail = payload.get("detail", "Unknown streaming error")
                raise RuntimeError(f"Stream error: {detail}")

            if sse.event == "done":
                payload = json.loads(sse.data)
                return float(payload["time_to_first_token"])

    raise RuntimeError("SSE stream finished without 'done' event")


def main() -> None:
    timeout = httpx.Timeout(60.0, read=None)

    with httpx.Client(timeout=timeout) as client:
        chat_ttft: list[float] = []
        stream_ttft: list[float] = []

        print("=== Замеры /chat ===")
        for i in range(1, REQUESTS_COUNT + 1):
            ttft = measure_chat(client)
            chat_ttft.append(ttft)
            print(f"/chat #{i}: {ttft:.2f} ms")

        print("\n=== Замеры /chat/stream ===")
        for i in range(1, REQUESTS_COUNT + 1):
            ttft = measure_stream(client)
            stream_ttft.append(ttft)
            print(f"/chat/stream #{i}: {ttft:.2f} ms")

        chat_avg = mean(chat_ttft)
        stream_avg = mean(stream_ttft)

        print("\n=== Итоги ===")
        print(f"Среднее TTFT /chat: {chat_avg:.2f} ms")
        print(f"Среднее TTFT /chat/stream: {stream_avg:.2f} ms")


if __name__ == "__main__":
    main()
