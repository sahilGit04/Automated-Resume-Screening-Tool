"""Provider-neutral JSON completion client with bounded retries and caching."""

import hashlib
import json
import time
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from src.config import get_setting
from src.prompts import SYSTEM_PROMPT

ResponseModel = TypeVar("ResponseModel", bound=BaseModel)


class LLMClient:
    """Call an OpenAI-compatible chat endpoint and validate JSON responses."""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        cache_dir: Path | str = ".llm_cache",
        client: object | None = None,
        sleep_func=time.sleep,
    ) -> None:
        """Store provider settings, cache location, and optional test client."""
        self.base_url = base_url if base_url is not None else get_setting("LLM_BASE_URL", "")
        self.api_key = api_key if api_key is not None else get_setting("LLM_API_KEY", "")
        self.model = model if model is not None else get_setting("LLM_MODEL", "")
        self.cache_dir = Path(cache_dir)
        self._client = client
        self._sleep = sleep_func
        self.last_error: str | None = None

    def generate_json(
        self, user_prompt: str, response_model: type[ResponseModel]
    ) -> ResponseModel | None:
        """Generate a schema-validated response or return None on failure."""
        if not self.model:
            self.last_error = "configuration_missing"
            return None

        cache_path = self._cache_path(user_prompt)
        cached = self._read_cache(cache_path, response_model)
        if cached is not None:
            self.last_error = None
            return cached

        if self._client is None and (not self.base_url or not self.api_key):
            self.last_error = "configuration_missing"
            return None

        client = self._get_client()
        if client is None:
            self.last_error = "configuration_missing"
            return None

        current_prompt = user_prompt
        for validation_attempt in range(2):
            try:
                completion = self._request(client, current_prompt, response_model)
                if completion is None:
                    return None
                result = self._parse_completion(completion, response_model)
            except (ValidationError, json.JSONDecodeError, ValueError) as error:
                if validation_attempt == 1:
                    self.last_error = "invalid_json"
                    return None
                current_prompt = (
                    f"{user_prompt}\n\nYour previous response failed schema validation. "
                    f"Correct these validation issues and return only valid JSON: "
                    f"{self._validation_summary(error)}"
                )
                continue

            self._write_cache(cache_path, result)
            self.last_error = None
            return result

        self.last_error = "invalid_json"
        return None

    def _get_client(self):
        """Create the OpenAI-compatible client when configured."""
        if self._client is None:
            try:
                from openai import OpenAI

                self._client = OpenAI(
                    api_key=self.api_key,
                    base_url=self.base_url,
                    timeout=30.0,
                    max_retries=0,
                )
            except Exception:
                self.last_error = "configuration_missing"
                return None
        return self._client

    def _request(self, client, user_prompt: str, response_model: type[ResponseModel]):
        """Request structured output with bounded retries for transient failures."""
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]

        for attempt in range(3):
            try:
                return client.beta.chat.completions.parse(
                    model=self.model,
                    messages=messages,
                    response_format=response_model,
                )
            except (ValidationError, json.JSONDecodeError, ValueError):
                raise
            except Exception as error:
                if self._is_response_parse_error(error):
                    raise ValueError("The provider response was incomplete or invalid JSON.") from error
                if self._quota_exhausted(error):
                    self.last_error = "quota_exhausted"
                    return None
                if attempt == 2 or self._non_retryable_status(error):
                    self.last_error = (
                        "rate_limited" if self._status_code(error) == 429 else "provider_error"
                    )
                    return None
                self._sleep(2**attempt)
        return None

    @staticmethod
    def _parse_completion(completion, response_model: type[ResponseModel]) -> ResponseModel:
        """Validate the provider's parsed object or JSON text against a schema."""
        message = completion.choices[0].message
        parsed = getattr(message, "parsed", None)
        if isinstance(parsed, response_model):
            return parsed

        content = message.content
        if not isinstance(content, str):
            raise ValueError("The provider returned no JSON text.")
        return response_model.model_validate_json(content)

    def _cache_path(self, user_prompt: str) -> Path:
        """Build a stable cache path from the model and full prompt identity."""
        identity = f"{self.model}\0{SYSTEM_PROMPT}\0{user_prompt}".encode("utf-8")
        return self.cache_dir / f"{hashlib.sha256(identity).hexdigest()}.json"

    @staticmethod
    def _read_cache(path: Path, response_model: type[ResponseModel]) -> ResponseModel | None:
        """Load and validate a cached response, ignoring invalid cache files."""
        try:
            return response_model.model_validate_json(path.read_text(encoding="utf-8"))
        except (OSError, ValidationError, json.JSONDecodeError, ValueError):
            return None

    @staticmethod
    def _write_cache(path: Path, result: BaseModel) -> None:
        """Save a valid structured response when the cache is writable."""
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(result.model_dump_json(), encoding="utf-8")
        except OSError:
            pass

    @staticmethod
    def _validation_summary(error: Exception) -> str:
        """Return a short, safe-to-send summary of schema validation errors."""
        if isinstance(error, ValidationError):
            issues = [
                {key: issue[key] for key in ("loc", "msg", "type") if key in issue}
                for issue in error.errors(include_url=False)
            ]
            return json.dumps(issues[:8], ensure_ascii=True)
        return str(error)[:500]

    @staticmethod
    def _is_response_parse_error(error: Exception) -> bool:
        """Identify provider errors that mean its structured output was incomplete."""
        return type(error).__name__ in {
            "ContentFilterFinishReasonError",
            "LengthFinishReasonError",
        }

    @staticmethod
    def _status_code(error: Exception) -> int | None:
        """Return an integer HTTP status code if the exception has one."""
        status = getattr(error, "status_code", None)
        return status if isinstance(status, int) else None

    @classmethod
    def _quota_exhausted(cls, error: Exception) -> bool:
        """Identify common provider messages for exhausted request quota."""
        message = str(error).lower()
        return any(
            marker in message
            for marker in (
                "quota exceeded",
                "insufficient_quota",
                "quotaexceeded",
                "resource_exhausted",
                "billing",
            )
        )

    @classmethod
    def _non_retryable_status(cls, error: Exception) -> bool:
        """Identify client errors that should not be retried."""
        status = cls._status_code(error)
        return status is not None and status != 429 and status < 500
