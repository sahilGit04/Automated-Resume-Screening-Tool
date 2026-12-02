import os
import json
import hashlib
import time
from typing import Type, TypeVar, Optional, Any
from pydantic import BaseModel
from openai import OpenAI, RateLimitError, APIError, APITimeoutError

T = TypeVar("T", bound=BaseModel)

CACHE_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), ".llm_cache")
os.makedirs(CACHE_DIR, exist_ok=True)

def get_client() -> OpenAI:
    base_url = os.getenv("LLM_BASE_URL", "http://localhost:20128/v1")
    api_key = os.getenv("LLM_API_KEY", "dummy-key")
    return OpenAI(base_url=base_url, api_key=api_key, timeout=30.0)

def _get_cache_path(prompt: str, model: str) -> str:
    key_str = f"{model}:{prompt}"
    h = hashlib.sha256(key_str.encode("utf-8")).hexdigest()
    return os.path.join(CACHE_DIR, f"{h}.json")

def call_llm_json(prompt: str, response_model: Type[T], system_prompt: str = "You are a professional HR recruiter and technical hiring assistant. Return ONLY valid JSON matching the requested schema.") -> Optional[T]:
    model = os.getenv("LLM_MODEL", "gpt-4o-mini")
    cache_path = _get_cache_path(prompt + system_prompt, model)

    # Check cache
    if os.path.exists(cache_path):
        try:
            with open(cache_path, "r", encoding="utf-8") as f:
                cached_data = json.load(f)
                return response_model(**cached_data)
        except Exception:
            pass

    client = get_client()
    max_retries = 3
    delay = 1.0

    messages = [
        {"role": "system", "content": system_prompt + f"\n\nYou must output a JSON object adhering strictly to the following JSON schema:\n{json.dumps(response_model.model_json_schema(), indent=2)}"},
        {"role": "user", "content": prompt}
    ]

    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                response_format={"type": "json_object"},
                temperature=0.1
            )
            content = response.choices[0].message.content
            data = json.loads(content)

            # Validate with pydantic
            validated = response_model(**data)

            # Save to cache
            try:
                with open(cache_path, "w", encoding="utf-8") as f:
                    json.dump(data, f)
            except Exception:
                pass

            return validated

        except RateLimitError as e:
            if attempt == max_retries - 1:
                print(f"LLM RateLimitError after {max_retries} attempts: {e}")
                return None
            time.sleep(delay)
            delay *= 2
        except (APIError, APITimeoutError) as e:
            if attempt == max_retries - 1:
                print(f"LLM API/Timeout error: {e}")
                return None
            time.sleep(delay)
            delay *= 2
        except (json.JSONDecodeError, ValueError) as e:
            # On validation or parse failure, try one self-correction retry with error feedback
            if attempt == 0:
                messages.append({"role": "assistant", "content": content if 'content' in locals() else "{}"})
                messages.append({"role": "user", "content": f"Your previous output failed validation or JSON parsing: {e}. Please correct it and return valid JSON matching the schema."})
                continue
            print(f"LLM JSON validation/parse error: {e}")
            return None
        except Exception as e:
            print(f"Unexpected LLM error: {e}")
            return None

    return None
