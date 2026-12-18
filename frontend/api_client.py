
import os

import requests


API_BASE_URL = os.getenv(
    "API_BASE_URL",
    "http://127.0.0.1:8000",
).rstrip("/")


def check_health():
    response = requests.get(
        f"{API_BASE_URL}/health",
        timeout=10,
    )
    response.raise_for_status()
    return response.json()


def upload_document(uploaded_file):
    response = requests.post(
        f"{API_BASE_URL}/documents/upload",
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
        timeout=30,
    )
    response.raise_for_status()
    return response.json()


def delete_document(document_id):
    response = requests.delete(
        f"{API_BASE_URL}/documents/{document_id}",
        timeout=30,
    )
    response.raise_for_status()
    return response.json()


def ask_question(question):
    response = requests.post(
        f"{API_BASE_URL}/ask",
        json={"question": question},
        timeout=120,
    )
    response.raise_for_status()
    return response.json()
