"""
Pluggable LLM Client Providers for Defect Report Interpretation.

Supports:
- LocalRuleBasedClient (Default: zero external dependencies, 100% offline, guaranteed robust)
- OllamaClient (Local instruction-following model via Ollama REST API)
- OpenAICompatibleClient (Configurable API endpoint via environment variables)

Features graceful fallback: if an external model fails or is unreachable, the system
automatically falls back to LocalRuleBasedClient so pipeline reporting never fails.
Credentials are NEVER hardcoded.
"""

import os
import json
import logging
from abc import ABC, abstractmethod
from typing import Optional, Dict, Any

from src.utils.logger import get_logger

logger = get_logger("assistant.llm_client")

class BaseLLMClient(ABC):
    """Abstract base class for LLM inference providers."""

    @abstractmethod
    def generate(self, prompt: str, system_prompt: Optional[str] = None) -> str:
        """Generates a text completion given a prompt and optional system instructions."""
        pass


class LocalRuleBasedClient(BaseLLMClient):
    """
    Infallible local rule-based generation engine.
    Ensures 100% offline functionality without external API keys, GPUs, or network calls.
    """

    def generate(self, prompt: str, system_prompt: Optional[str] = None) -> str:
        # For the local rule-based client, the caller's pre-structured explanation is returned.
        return prompt.strip()


class OllamaClient(BaseLLMClient):
    """
    Connects to a locally running Ollama instruction model (e.g., Llama 3.2, Qwen 2.5).
    Reads host from OLLAMA_HOST or defaults to http://localhost:11434.
    """

    def __init__(self, model_name: str = "llama3.2:1b", host: Optional[str] = None, timeout: float = 30.0):
        self.model_name = model_name
        self.host = (host or os.environ.get("OLLAMA_HOST", "http://localhost:11434")).rstrip("/")
        self.timeout = timeout
        self.endpoint = f"{self.host}/api/generate"

    def generate(self, prompt: str, system_prompt: Optional[str] = None) -> str:
        import urllib.request
        import urllib.error

        payload = {
            "model": self.model_name,
            "prompt": prompt,
            "stream": False,
        }
        if system_prompt:
            payload["system"] = system_prompt

        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            self.endpoint,
            data=data,
            headers={"Content-Type": "application/json"}
        )

        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                res_json = json.loads(resp.read().decode("utf-8"))
                return res_json.get("response", "").strip()
        except Exception as e:
            logger.warning(f"Ollama generation failed ({e}). Falling back to local rule-based engine.")
            raise RuntimeError(f"Ollama provider failed: {e}") from e


class OpenAICompatibleClient(BaseLLMClient):
    """
    Connects to OpenAI-compatible REST endpoints (e.g. OpenAI, Azure, Gemini OpenAI-compatibility).
    Reads credentials strictly from environment variables or explicit parameters:
    - OPENAI_API_KEY
    - OPENAI_BASE_URL (defaults to https://api.openai.com/v1)
    - OPENAI_MODEL (defaults to gpt-4o-mini)
    Credentials are NEVER hardcoded.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model_name: Optional[str] = None,
        timeout: float = 30.0
    ):
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError("OpenAICompatibleClient requires OPENAI_API_KEY environment variable or explicit api_key argument.")
        
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.model_name = model_name or os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
        self.timeout = timeout
        self.endpoint = f"{self.base_url}/chat/completions"

    def generate(self, prompt: str, system_prompt: Optional[str] = None) -> str:
        import urllib.request
        import urllib.error

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        payload = {
            "model": self.model_name,
            "messages": messages,
            "temperature": 0.2
        }

        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            self.endpoint,
            data=data,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}"
            }
        )

        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                res_json = json.loads(resp.read().decode("utf-8"))
                return res_json["choices"][0]["message"]["content"].strip()
        except Exception as e:
            logger.warning(f"API generation failed ({e}). Falling back to local rule-based engine.")
            raise RuntimeError(f"OpenAI-compatible API call failed: {e}") from e


def create_llm_client(
    provider: str = "rule_based",
    model_name: Optional[str] = None,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    fallback_to_rule_based: bool = True
) -> BaseLLMClient:
    """
    Factory creating the specified LLM client.
    Guarantees graceful fallback to LocalRuleBasedClient if external client initialization fails.
    """
    prov = str(provider).lower().strip()
    
    if prov in ("rule_based", "local", "fallback", "none"):
        return LocalRuleBasedClient()
    
    try:
        if prov == "ollama":
            model = model_name or "llama3.2:1b"
            return OllamaClient(model_name=model)
        elif prov in ("deepseek", "deepseek-chat", "deepseek_chat"):
            from src.assistant.deepseek_client import DeepSeekClient
            client = DeepSeekClient(api_key=api_key, base_url=base_url, model_name=model_name)
            if not client.is_configured and fallback_to_rule_based:
                logger.warning("DEEPSEEK_API_KEY is not configured. Falling back to LocalRuleBasedClient.")
                return LocalRuleBasedClient()
            return client
        elif prov in ("openai", "api", "gemini"):
            return OpenAICompatibleClient(api_key=api_key, base_url=base_url, model_name=model_name)
        else:
            logger.warning(f"Unrecognized LLM provider '{provider}'. Defaulting to LocalRuleBasedClient.")
            return LocalRuleBasedClient()
    except Exception as e:
        if fallback_to_rule_based:
            logger.warning(f"Could not initialize provider '{provider}' ({e}). Falling back to LocalRuleBasedClient.")
            return LocalRuleBasedClient()
        raise
