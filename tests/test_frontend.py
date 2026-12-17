
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest


# Resolve the frontend file relative to the project root.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_PATH = PROJECT_ROOT / "frontend" / "streamlit_app.py"


class FakeResponse:
    def __init__(self, data):
        self.data = data

    def raise_for_status(self):
        pass

    def json(self):
        return self.data


def mock_get(url, **kwargs):
    if url.endswith("/health"):
        return FakeResponse({"status": "healthy"})

    if url.endswith("/documents"):
        return FakeResponse([])

    raise AssertionError(f"Unexpected GET request: {url}")


def test_frontend_loads_successfully():
    with patch("requests.get", side_effect=mock_get):
        app = AppTest.from_file(str(APP_PATH)).run()

    assert not app.exception
    assert app.title[0].value == (
        "📚 Enterprise GenAI Knowledge Assistant"
    )


def test_frontend_displays_chat_and_document_tabs():
    with patch("requests.get", side_effect=mock_get):
        app = AppTest.from_file(str(APP_PATH)).run()

    tab_labels = [tab.label for tab in app.tabs]

    assert "💬 Ask Questions" in tab_labels
    assert "📁 Manage Documents" in tab_labels


def test_clear_chat_history():
    with patch("requests.get", side_effect=mock_get):
        app = AppTest.from_file(str(APP_PATH))

        app.session_state["messages"] = [
            {"role": "user", "content": "Test question"},
            {"role": "assistant", "content": "Test answer"},
        ]

        app.run()

        clear_button = next(
            button
            for button in app.button
            if button.label == "Clear Chat History"
        )

        clear_button.click().run()

    assert not app.exception
    assert len(app.session_state["messages"]) == 0
