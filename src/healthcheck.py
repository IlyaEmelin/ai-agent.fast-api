import httpx


response = httpx.get("http://localhost:8000/health", timeout=5.0)
response.raise_for_status()
