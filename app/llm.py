
import os
from typing import Protocol

from groq import Groq


class LLMProvider(Protocol):
    """Common interface for language model providers."""

    def generate(
        self,
        prompt: str,
        system_prompt: str = "You are a helpful enterprise knowledge assistant.",
        max_tokens: int = 600,
        temperature: float = 0.2,
    ) -> str:
        ...


class GroqProvider:
    """Language model provider using the Groq API."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        client=None,
    ):
        self.api_key = api_key or os.getenv("GROQ_API_KEY")
        self.model = model or os.getenv(
            "GROQ_MODEL", "openai/gpt-oss-20b"
        )

        if client is not None:
            self.client = client
        else:
            if not self.api_key:
                raise ValueError(
                    "GROQ_API_KEY is missing. Configure it in your .env file."
                )
            self.client = Groq(api_key=self.api_key)

    def generate(
        self,
        prompt: str,
        system_prompt: str = "You are a helpful enterprise knowledge assistant.",
        max_tokens: int = 600,
        temperature: float = 0.2,
    ) -> str:
        if not prompt or not prompt.strip():
            raise ValueError("Prompt cannot be empty.")

        if not 1 <= max_tokens <= 600:
            raise ValueError("max_tokens must be between 1 and 600.")

        if not 0 <= temperature <= 2:
            raise ValueError("temperature must be between 0 and 2.")

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
            max_tokens=max_tokens,
            temperature=temperature,
        )

        content = response.choices[0].message.content

        if not content:
            raise RuntimeError("The LLM returned an empty response.")

        return content.strip()
