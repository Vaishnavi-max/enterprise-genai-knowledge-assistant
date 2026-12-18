
import os
from typing import Protocol

from groq import (
    Groq,
    RateLimitError as GroqRateLimitError,
    APITimeoutError as GroqTimeoutError,
    APIConnectionError as GroqConnectionError,
    InternalServerError as GroqServerError,
)

from google import genai
from google.genai import types


DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful enterprise knowledge assistant."
)


class LLMProvider(Protocol):
    """Common interface for language model providers."""

    def generate(
        self,
        prompt: str,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        max_tokens: int = 600,
        temperature: float = 0.2,
    ) -> str:
        ...


def is_transient_error(error: Exception) -> bool:
    """Identify temporary provider failures suitable for fallback."""

    if isinstance(
        error,
        (
            GroqRateLimitError,
            GroqTimeoutError,
            GroqConnectionError,
            GroqServerError,
        ),
    ):
        return True

    status_code = getattr(error, "status_code", None)

    if status_code is None:
        status_code = getattr(error, "code", None)

    if status_code in (408, 429, 500, 502, 503, 504):
        return True

    error_name = type(error).__name__.lower()

    return error_name in {
        "servererror",
        "ratelimiterror",
        "timeouterror",
        "apitimeouterror",
        "apiconnectionerror",
    }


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
            "GROQ_MODEL",
            "openai/gpt-oss-20b",
        )

        if client is not None:
            self.client = client
        else:
            if not self.api_key:
                raise ValueError(
                    "GROQ_API_KEY is missing."
                )

            self.client = Groq(api_key=self.api_key)

    def generate(
        self,
        prompt: str,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        max_tokens: int = 600,
        temperature: float = 0.2,
    ) -> str:

        if not prompt or not prompt.strip():
            raise ValueError("Prompt cannot be empty.")

        if not 1 <= max_tokens <= 600:
            raise ValueError(
                "max_tokens must be between 1 and 600."
            )

        if not 0 <= temperature <= 2:
            raise ValueError(
                "temperature must be between 0 and 2."
            )

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": system_prompt,
                },
                {
                    "role": "user",
                    "content": prompt,
                },
            ],
            max_tokens=max_tokens,
            temperature=temperature,
        )

        content = response.choices[0].message.content

        if not content:
            raise RuntimeError(
                "Groq returned an empty response."
            )

        return content.strip()


class GeminiProvider:
    """Language model provider using Google's Gemini API."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        client=None,
    ):
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        self.model = model or os.getenv(
            "GEMINI_MODEL",
            "gemini-3.8-flash",
        )

        if client is not None:
            self.client = client
        else:
            if not self.api_key:
                raise ValueError(
                    "GEMINI_API_KEY is missing."
                )

            self.client = genai.Client(
                api_key=self.api_key
            )

    def generate(
        self,
        prompt: str,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        max_tokens: int = 600,
        temperature: float = 0.2,
    ) -> str:

        if not prompt or not prompt.strip():
            raise ValueError("Prompt cannot be empty.")

        if not 1 <= max_tokens <= 600:
            raise ValueError(
                "max_tokens must be between 1 and 600."
            )

        if not 0 <= temperature <= 2:
            raise ValueError(
                "temperature must be between 0 and 2."
            )

        response = self.client.models.generate_content(
            model=self.model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                max_output_tokens=max_tokens,
                temperature=temperature,
            ),
        )

        content = response.text

        if not content:
            raise RuntimeError(
                "Gemini returned an empty response."
            )

        return content.strip()


class FallbackLLMProvider:
    """Try the primary LLM and fall back to secondary providers."""

    def __init__(self, providers: list[LLMProvider]):
        if not providers:
            raise ValueError(
                "At least one LLM provider must be configured."
            )

        self.providers = providers

    def generate(
        self,
        prompt: str,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        max_tokens: int = 600,
        temperature: float = 0.2,
    ) -> str:

        errors = []

        for provider in self.providers:
            provider_name = type(provider).__name__

            try:
                print(
                    f"Trying LLM provider: {provider_name}"
                )

                answer = provider.generate(
                    prompt=prompt,
                    system_prompt=system_prompt,
                    max_tokens=max_tokens,
                    temperature=temperature,
                )

                print(
                    f"LLM response received from: {provider_name}"
                )

                return answer

            except Exception as error:
                errors.append(
                    f"{provider_name}: {type(error).__name__}: {error}"
                )

                if not is_transient_error(error):
                    raise

                print(
                    f"{provider_name} temporarily unavailable. "
                    "Trying the next provider."
                )

        raise RuntimeError(
            "All configured LLM providers failed.\n"
            + "\n".join(errors)
        )


def create_llm_provider() -> FallbackLLMProvider:
    """Build the configured primary and fallback LLM providers."""

    providers = []

    groq_key = os.getenv("GROQ_API_KEY")
    gemini_key = os.getenv("GEMINI_API_KEY")

    if groq_key:
        providers.append(GroqProvider())

    if gemini_key:
        providers.append(GeminiProvider())

    if not providers:
        raise ValueError(
            "No LLM API keys configured. "
            "Configure GROQ_API_KEY or GEMINI_API_KEY."
        )

    return FallbackLLMProvider(providers)
