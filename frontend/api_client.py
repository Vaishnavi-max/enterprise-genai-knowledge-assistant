
import os

import requests


API_BASE_URL = os.getenv(
    "API_BASE_URL",
    "http://127.0.0.1:8000",
).rstrip("/")

API_ACCESS_TOKEN = os.getenv("API_ACCESS_TOKEN", "").strip()


def get_auth_headers():
    """Return authentication headers for protected API endpoints."""

    if not API_ACCESS_TOKEN:
        raise RuntimeError(
            "API_ACCESS_TOKEN is not configured. "
            "Please configure it in your environment."
        )

    return {
        "X-API-Key": API_ACCESS_TOKEN,
    }


def check_health():
    """Check backend availability. Health remains publicly accessible."""

    response = requests.get(
        f"{API_BASE_URL}/health",
        timeout=10,
    )
    response.raise_for_status()
    return response.json()


def upload_document(uploaded_file):
    response = requests.post(
        f"{API_BASE_URL}/documents/upload",
        headers=get_auth_headers(),
        files={
            "file": (
                uploaded_file.name,
                uploaded_file.getvalue(),
                uploaded_file.type or "application/octet-stream",
            )
        },
        timeout=120,
    )
    response.raise_for_status()
    return response.json()


def list_documents():
    response = requests.get(
        f"{API_BASE_URL}/documents",
        headers=get_auth_headers(),
        timeout=30,
    )
    response.raise_for_status()
    return response.json()


def delete_document(document_id):
    response = requests.delete(
        f"{API_BASE_URL}/documents/{document_id}",
        headers=get_auth_headers(),
        timeout=30,
    )
    response.raise_for_status()
    return response.json()


def ask_question(question):
    response = requests.post(
        f"{API_BASE_URL}/ask",
        headers=get_auth_headers(),
        json={"question": question},
        timeout=120,
    )
    response.raise_for_status()
    return response.json()
