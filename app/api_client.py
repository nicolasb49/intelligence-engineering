"""Sends the requests of both Streamlit pages to the backend.

Set ADAS_API_URL if the backend does not run on http://127.0.0.1:8000.
"""
import os

import requests

API_URL = os.environ.get("ADAS_API_URL", "http://127.0.0.1:8000").rstrip("/")


class BackendError(Exception):
    """The backend gave no usable answer. The message is shown on the page."""


def call_backend(method, path, timeout=5, **options):
    """Send a request to the backend and return its JSON answer."""
    try:
        response = requests.request(method, f"{API_URL}{path}", timeout=timeout, **options)
    except requests.RequestException as error:
        raise BackendError(f"Das Backend unter {API_URL} ist nicht erreichbar. Läuft es?") from error
    if response.status_code in (400, 413):
        raise BackendError(f"Das Bild konnte nicht verarbeitet werden: {response.json()['detail']}")
    if not response.ok:
        raise BackendError(f"Das Backend meldet einen Fehler (Status {response.status_code}).")
    return response.json()
