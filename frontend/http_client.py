from __future__ import annotations

import os

import requests

BACKEND_BASE_URL = os.environ.get("BACKEND_BASE_URL", "http://127.0.0.1:8000")


def format_request_error(exc: requests.RequestException) -> str:
    response = getattr(exc, "response", None)
    if response is not None:
        try:
            payload = response.json()
        except ValueError:
            payload = None
        if isinstance(payload, dict) and payload.get("detail"):
            return f"Backend request failed: {payload['detail']}"
    return f"Backend request failed: {exc}"


def backend_get(path: str) -> dict | list | None:
    response = requests.get(f"{BACKEND_BASE_URL}{path}", timeout=10)
    response.raise_for_status()
    return response.json()


def backend_post(path: str, payload: dict | None = None) -> dict | list | None:
    response = requests.post(f"{BACKEND_BASE_URL}{path}", json=payload or {}, timeout=30)
    response.raise_for_status()
    return response.json()
