import os

import requests
import streamlit as st


def _get_setting(name, default=""):
    """Read configuration from environment variables or Streamlit secrets."""

    value = os.getenv(name)

    if value and value.strip():
        return value.strip()

    try:
        value = st.secrets.get(name, default)
    except Exception:
        value = default

    return str(value).strip()


API_BASE_URL = _get_setting(
    "API_BASE_URL",
    "http://127.0.0.1:8000",
).rstrip("/")

API_ACCESS_TOKEN = _get_setting("API_ACCESS_TOKEN")


def get_auth_headers():
    """Return authentication headers for protected API endpoints."""

    token = _get_setting("API_ACCESS_TOKEN")

    if not token:
        raise RuntimeError(
            "API_ACCESS_TOKEN is not configured. "
            "Please configure it in your environment or Streamlit secrets."
        )

    return {
        "X-API-Key": token,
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