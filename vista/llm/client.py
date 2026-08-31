"""LLM client module

Client for interacting with LLM APIs, supporting:
- OpenAI SDK mode (via the openai library)
- REST mode (direct HTTP API calls)
- Custom base URL and model configuration
- JSON-formatted responses
"""
from __future__ import annotations

import importlib
import json
import os
import ssl
import time
import urllib.error
import urllib.request
from typing import Any


def _normalize_base_url_for_sdk(base_url: str) -> str:
    url = base_url.strip().rstrip("/")
    if url.endswith("/chat/completions"):
        url = url[: -len("/chat/completions")]
    if not url.endswith("/v1"):
        url = url + "/v1"
    return url


def _normalize_base_url_for_rest(base_url: str) -> str:
    url = base_url.strip().rstrip("/")
    if url.endswith("/chat/completions"):
        return url
    if not url.endswith("/v1"):
        url = url + "/v1"
    return url + "/chat/completions"


class LLMClient:
    # LLM API client, supporting OpenAI SDK and REST modes
    def __init__(self, session: dict[str, Any]) -> None:
        # Initialize the client from the session configuration
        self.api_key = str(session.get("api_key", "") or "").strip()  # API key
        self.model = str(session.get("model", "") or "").strip()  # model name
        base_url_raw = str(session.get("base_url", "") or "").strip()  # base URL
        self.sdk_mode = str(session.get("sdk", "auto") or "auto").strip().lower()  # SDK mode
        self.force_json = bool(session.get("force_json", True))  # whether to force JSON output
        self.response_mime_type = str(session.get("response_mime_type", "") or "").strip()
        self.temperature = float(session.get("temperature", 0.1))  # temperature
        self.timeout = float(session.get("timeout", 120))  # timeout in seconds
        self.max_retries = int(session.get("max_retries", 1))  # max retries
        self.max_tokens = session.get("max_tokens", None)  # max tokens
        self.max_completion_tokens = session.get("max_completion_tokens", None)  # max completion tokens

        self.base_url = base_url_raw
        self._client = None

        openai_cls = None
        if self.sdk_mode != "rest":
            try:
                openai_mod = importlib.import_module("openai")
                openai_cls = getattr(openai_mod, "OpenAI", None)
            except Exception:
                openai_cls = None

        if self.sdk_mode == "rest":
            self._use_sdk = False
        elif self.sdk_mode == "openai":
            self._use_sdk = openai_cls is not None
        else:
            self._use_sdk = openai_cls is not None

        if self._use_sdk and openai_cls is not None:
            self.base_url = _normalize_base_url_for_sdk(base_url_raw)
            try:
                self._client = openai_cls(
                    api_key=self.api_key,
                    base_url=self.base_url,
                    timeout=self.timeout,
                    max_retries=self.max_retries,
                )
            except TypeError:
                self._client = openai_cls(api_key=self.api_key, base_url=self.base_url)
        else:
            # The Google Gemini API format needs no normalization (do not append /v1/chat/completions)
            if "google" in base_url_raw.lower():
                base_url = base_url_raw.strip().rstrip("/")
                if base_url.startswith("http://"):
                    base_url = "https://" + base_url[len("http://"):]
                elif not base_url.startswith("https://"):
                    base_url = "https://" + base_url.lstrip("/")
                self.base_url = base_url
            else:
                self.base_url = _normalize_base_url_for_rest(base_url_raw)

    def is_configured(self) -> bool:
        return bool(self.api_key and self.model and self.base_url)

    def chat(self, messages: list[dict[str, str]], temperature: float | None = None) -> str:
        if temperature is None:
            temperature = self.temperature
        if self._use_sdk and self._client:
            return self._chat_sdk(messages, temperature)
        return self._chat_rest(messages, temperature)

    def _chat_sdk(self, messages: list[dict[str, str]], temperature: float) -> str:
        if not self._client:
            raise RuntimeError("OpenAI SDK client not initialized")
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
        }
        self._apply_token_limit(payload)
        if self.force_json:
            payload["response_format"] = {"type": "json_object"}
        try:
            response = self._client.chat.completions.create(**payload)
        except Exception as exc:
            if self.force_json and "response_format" in str(exc):
                payload.pop("response_format", None)
                response = self._client.chat.completions.create(**payload)
            else:
                raise
        
        usage = getattr(response, "usage", None)
        if usage:
            from vista.util.token_tracker import get_tracker
            get_tracker().add_text_tokens(getattr(usage, "prompt_tokens", 0), getattr(usage, "completion_tokens", 0))

        content = response.choices[0].message.content or ""
        if not content and self.force_json:
            payload.pop("response_format", None)
            response = self._client.chat.completions.create(**payload)
            retry_usage = getattr(response, "usage", None)
            if retry_usage:
                from vista.util.token_tracker import get_tracker
                get_tracker().add_text_tokens(
                    getattr(retry_usage, "prompt_tokens", 0) or 0,
                    getattr(retry_usage, "completion_tokens", 0) or 0,
                )
            content = response.choices[0].message.content or ""
        if not content:
            raise RuntimeError("LLM response missing content")
        return content

    def _chat_rest(self, messages: list[dict[str, str]], temperature: float) -> str:
        # Detect whether the Google Gemini API format is in use
        is_google_gemini = "google" in self.base_url.lower()
        
        if is_google_gemini:
            return self._chat_google_gemini(messages, temperature)
        else:
            return self._chat_openai_rest(messages, temperature)

    def _post_with_retry(self, req: urllib.request.Request) -> str:
        """POST the request with exponential backoff on transient failures."""
        attempts = max(1, self.max_retries + 1)
        last_exc: Exception | None = None
        for attempt in range(attempts):
            try:
                context = ssl.create_default_context()
                with urllib.request.urlopen(req, timeout=self.timeout, context=context) as resp:
                    return resp.read().decode("utf-8")
            except urllib.error.HTTPError as exc:
                body = exc.read().decode("utf-8", errors="replace") if exc.fp else ""
                if exc.code in (429, 500, 502, 503, 504) and attempt < attempts - 1:
                    last_exc = RuntimeError(f"LLM request failed: {exc.code} {exc.reason} {body}")
                    time.sleep(2 ** attempt)
                    continue
                raise RuntimeError(f"LLM request failed: {exc.code} {exc.reason} {body}") from exc
            except (urllib.error.URLError, OSError) as exc:
                if attempt < attempts - 1:
                    last_exc = RuntimeError(f"LLM request failed: {exc.reason}")
                    time.sleep(2 ** attempt)
                    continue
                raise RuntimeError(f"LLM request failed: {exc.reason}") from exc
        raise last_exc if last_exc else RuntimeError("LLM request failed")

    def _chat_google_gemini(self, messages: list[dict[str, str]], temperature: float) -> str:
        """Call the official Google Gemini API format"""
        # Build the request in Google Gemini format
        # Convert OpenAI-style messages into Gemini-style contents
        contents = []
        system_texts = []
        for msg in messages:
            role = msg.get("role", "user")
            text = msg.get("content", "")
            if role == "system":
                system_texts.append(text)
                continue
            # In Gemini: user -> user, assistant -> model
            gemini_role = "user" if role == "user" else "model"
            contents.append({
                "role": gemini_role,
                "parts": [{"text": text}]
            })
        
        generation_config: dict[str, Any] = {
            "temperature": temperature,
        }
        if self.response_mime_type:
            generation_config["responseMimeType"] = self.response_mime_type

        payload: dict[str, Any] = {
            "contents": contents,
            "generationConfig": generation_config,
        }
        if system_texts:
            payload["systemInstruction"] = {
                "parts": [{"text": "\n\n".join(system_texts)}]
            }
        
        # Apply the token limit
        if self.max_completion_tokens:
            payload["generationConfig"]["maxOutputTokens"] = int(self.max_completion_tokens)
        elif self.max_tokens:
            payload["generationConfig"]["maxOutputTokens"] = int(self.max_tokens)

        # Google Gemini API URL format
        url = self.base_url
        if url.startswith("http://"):
            url = "https://" + url[len("http://"):]
        elif not url.startswith("https://"):
            url = "https://" + url.lstrip("/")
        if not url.endswith(":generateContent"):
            # If the URL does not end with :generateContent, append the model and operation
            if not url.endswith("/"):
                url += "/"
            url += f"models/{self.model}:generateContent"

        if os.environ.get("VISTA_DEBUG_LLM_URL"):
            import sys
            print(f"DEBUG: Gemini request URL = {url}", file=sys.stderr)

        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            headers={
                "Content-Type": "application/json",
                "X-goog-api-key": self.api_key,
            },
            method="POST",
        )
        raw = self._post_with_retry(req)

        try:
            response = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise RuntimeError("LLM response is not valid JSON") from exc

        # Parse the Google Gemini-format response
        candidates = response.get("candidates")
        
        # Token Tracking
        usage_meta = response.get("usageMetadata") or {}
        prompt_tokens = usage_meta.get("promptTokenCount") or 0
        completion_tokens = usage_meta.get("candidatesTokenCount") or 0
        from vista.util.token_tracker import get_tracker
        get_tracker().add_text_tokens(prompt_tokens, completion_tokens)
        
        if not candidates:
            # Debug: print the full response
            import sys
            print(f"DEBUG: Full API response: {json.dumps(response, indent=2, ensure_ascii=False)}", file=sys.stderr)
            raise RuntimeError(f"LLM response missing candidates: {json.dumps(response, ensure_ascii=False)}")
        
        content_obj = candidates[0].get("content", {})
        parts = content_obj.get("parts", [])
        if not parts:
            raise RuntimeError("LLM response missing parts")

        text_parts: list[str] = []
        for part in parts:
            if not isinstance(part, dict):
                continue
            text = part.get("text", "")
            if isinstance(text, str) and text:
                text_parts.append(text)

        content = "".join(text_parts)
        if not content:
            raise RuntimeError("LLM response missing content")
        return content

    def _chat_openai_rest(self, messages: list[dict[str, str]], temperature: float) -> str:
        """Call the OpenAI-compatible API format"""
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
        }
        self._apply_token_limit(payload)
        if self.force_json:
            payload["response_format"] = {"type": "json_object"}

        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            self.base_url,
            data=data,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        raw = self._post_with_retry(req)

        try:
            response = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise RuntimeError("LLM response is not valid JSON") from exc

        # Token Tracking
        usage = response.get("usage") or {}
        prompt_tokens = usage.get("prompt_tokens") or 0
        completion_tokens = usage.get("completion_tokens") or 0
        from vista.util.token_tracker import get_tracker
        get_tracker().add_text_tokens(prompt_tokens, completion_tokens)

        choices = response.get("choices")
        if not choices:
            raise RuntimeError("LLM response missing choices")
        message = choices[0].get("message", {})
        content = message.get("content")
        if not content:
            raise RuntimeError("LLM response missing content")
        return content

    def _apply_token_limit(self, payload: dict[str, Any]) -> None:
        if self.max_completion_tokens:
            payload["max_completion_tokens"] = int(self.max_completion_tokens)
            return
        if self.max_tokens:
            payload["max_tokens"] = int(self.max_tokens)
