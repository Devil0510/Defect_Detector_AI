"""
DeepSeek API Client for Steel Surface Defect Report Interpretation.

Provides an OpenAI-compatible REST client specifically configured for DeepSeek-V3
(deepseek-chat) with:
- Zero credential leakage (credentials never logged or printed)
- Environment-based API key discovery (DEEPSEEK_API_KEY)
- Exponential backoff retries for transient HTTP errors (429, 500, 502, 503, 504)
- Structured JSON output mode support
- Infallible fallback integration
"""

import os
import time
import json
import socket
import urllib.request
import urllib.error
from typing import Optional, Dict, Any, List

from src.utils.logger import get_logger
from src.assistant.llm_client import BaseLLMClient

logger = get_logger("assistant.deepseek_client")

DEFAULT_DEEPSEEK_ENDPOINT = "https://api.deepseek.com/chat/completions"
DEFAULT_DEEPSEEK_MODEL = "deepseek-chat"


def sanitize_text(text: str, secret: Optional[str] = None) -> str:
    """Removes sensitive credentials or tokens from text/exceptions."""
    if not text:
        return ""
    sanitized = text
    if secret and len(secret) > 4:
        sanitized = sanitized.replace(secret, "[REDACTED_API_KEY]")
    # Also sanitize common bearer patterns
    import re
    sanitized = re.sub(r'Bearer\s+[a-zA-Z0-9_\-\.]{8,}', 'Bearer [REDACTED_TOKEN]', sanitized)
    return sanitized


class DeepSeekAPIError(RuntimeError):
    """Exception raised when the DeepSeek API fails."""
    pass


class DeepSeekClient(BaseLLMClient):
    """
    Dedicated client for DeepSeek-V3 chat completions.
    
    Reads DEEPSEEK_API_KEY from environment or explicit parameter.
    Never exposes credentials in logs, console output, or error messages.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model_name: Optional[str] = None,
        temperature: float = 0.2,
        max_tokens: int = 1024,
        timeout: float = 30.0,
        max_retries: int = 3,
        backoff_factor: float = 1.5
    ):
        self._api_key = api_key or os.environ.get("DEEPSEEK_API_KEY")
        self.base_url = (base_url or os.environ.get("DEEPSEEK_BASE_URL", DEFAULT_DEEPSEEK_ENDPOINT)).strip()
        self.model_name = model_name or os.environ.get("DEEPSEEK_MODEL", DEFAULT_DEEPSEEK_MODEL)
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)
        self.timeout = float(timeout)
        self.max_retries = max(1, int(max_retries))
        self.backoff_factor = float(backoff_factor)

        # Do not log or print the actual API key
        if self._api_key:
            logger.info(f"Initialized DeepSeekClient (model={self.model_name}, endpoint={self.base_url})")
        else:
            logger.warning("DeepSeekClient initialized without API key. External calls will fail over to local fallback.")

    @property
    def is_configured(self) -> bool:
        """Returns True if an API key is present."""
        return bool(self._api_key and self._api_key.strip())

    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        json_mode: bool = False
    ) -> str:
        """
        Sends a chat completion request to DeepSeek API with retry logic.
        
        Args:
            prompt: User message / prompt.
            system_prompt: Optional system instruction prompt.
            json_mode: If True, requests structured JSON output format.
            
        Returns:
            Completed text string response.
            
        Raises:
            DeepSeekAPIError: If the API fails after all retries or credentials missing.
        """
        if not self.is_configured:
            raise DeepSeekAPIError(
                "DEEPSEEK_API_KEY is not set or empty. Cannot communicate with DeepSeek API."
            )

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        payload: Dict[str, Any] = {
            "model": self.model_name,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "stream": False
        }

        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        payload_bytes = json.dumps(payload).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self._api_key.strip()}"
        }

        last_error: Optional[Exception] = None

        for attempt in range(1, self.max_retries + 1):
            req = urllib.request.Request(
                self.base_url,
                data=payload_bytes,
                headers=headers,
                method="POST"
            )

            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    resp_bytes = resp.read()
                    resp_json = json.loads(resp_bytes.decode("utf-8"))

                    choices = resp_json.get("choices", [])
                    if not choices:
                        raise DeepSeekAPIError("DeepSeek API returned an empty choices array.")

                    message_obj = choices[0].get("message", {})
                    content = message_obj.get("content", "")
                    if content is None:
                        content = ""
                    return content.strip()

            except urllib.error.HTTPError as e:
                status_code = e.code
                error_body = ""
                try:
                    error_body = e.read().decode("utf-8", errors="replace")
                except Exception:
                    pass

                sanitized_body = sanitize_text(error_body, self._api_key)
                sanitized_msg = sanitize_text(str(e), self._api_key)

                # Transient retryable status codes: 429, 500, 502, 503, 504
                if status_code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                    sleep_time = self.backoff_factor ** attempt
                    logger.warning(
                        f"DeepSeek API HTTP {status_code} on attempt {attempt}/{self.max_retries}. "
                        f"Retrying in {sleep_time:.1f}s... Details: {sanitized_body[:120]}"
                    )
                    time.sleep(sleep_time)
                    last_error = e
                    continue
                else:
                    err_detail = f"DeepSeek API HTTP {status_code}: {sanitized_msg}. Response: {sanitized_body[:200]}"
                    logger.error(err_detail)
                    raise DeepSeekAPIError(err_detail) from e

            except (urllib.error.URLError, socket.timeout, TimeoutError) as e:
                sanitized_msg = sanitize_text(str(e), self._api_key)
                if attempt < self.max_retries:
                    sleep_time = self.backoff_factor ** attempt
                    logger.warning(
                        f"DeepSeek API network/timeout error ({sanitized_msg}) on attempt "
                        f"{attempt}/{self.max_retries}. Retrying in {sleep_time:.1f}s..."
                    )
                    time.sleep(sleep_time)
                    last_error = e
                    continue
                else:
                    err_detail = f"DeepSeek API network failure after {self.max_retries} attempts: {sanitized_msg}"
                    logger.error(err_detail)
                    raise DeepSeekAPIError(err_detail) from e

            except json.JSONDecodeError as e:
                err_detail = f"DeepSeek API returned invalid JSON: {sanitize_text(str(e), self._api_key)}"
                logger.error(err_detail)
                raise DeepSeekAPIError(err_detail) from e

            except Exception as e:
                sanitized_msg = sanitize_text(str(e), self._api_key)
                err_detail = f"Unexpected error during DeepSeek API call: {sanitized_msg}"
                logger.error(err_detail)
                raise DeepSeekAPIError(err_detail) from e

        if last_error:
            raise DeepSeekAPIError(f"DeepSeek API failed after {self.max_retries} attempts: {sanitize_text(str(last_error), self._api_key)}")
        raise DeepSeekAPIError("DeepSeek API call failed without explicit error.")
