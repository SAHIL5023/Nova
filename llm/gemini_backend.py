"""Direct Google Gemini streaming backend using the google-genai SDK."""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any, AsyncIterator

from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from config import AssistantConfig, get_gemini_api_key
from llm.base import (
    BackendName,
    LLMBackendError,
    LLMTimeoutError,
    StreamEvent,
    ToolCallRequest,
)

# google-genai's Schema model does not accept every JSON Schema keyword that
# OpenAI-compatible models accept (for example exclusiveMinimum). Keep only the
# keys the SDK understands and translate the few camelCase aliases.
_SCHEMA_KEY_MAP = {
    "anyOf": "any_of",
    "maxItems": "max_items",
    "maxLength": "max_length",
    "maxProperties": "max_properties",
    "minItems": "min_items",
    "minLength": "min_length",
    "minProperties": "min_properties",
    "propertyOrdering": "property_ordering",
}
_SCHEMA_ALLOWED_KEYS = frozenset(
    {
        "any_of",
        "default",
        "description",
        "enum",
        "example",
        "format",
        "items",
        "max_items",
        "max_length",
        "max_properties",
        "maximum",
        "min_items",
        "min_length",
        "min_properties",
        "minimum",
        "nullable",
        "pattern",
        "properties",
        "property_ordering",
        "required",
        "title",
        "type",
    }
)


def _sanitize_schema(value: Any) -> Any:
    """Converts an OpenAI JSON Schema fragment into a google-genai Schema dict."""
    if isinstance(value, list):
        return [_sanitize_schema(item) for item in value]
    if not isinstance(value, dict):
        return value

    cleaned: dict[str, Any] = {}
    for raw_key, raw_value in value.items():
        key = _SCHEMA_KEY_MAP.get(raw_key, raw_key)
        if key not in _SCHEMA_ALLOWED_KEYS:
            continue
        if key == "properties" and isinstance(raw_value, dict):
            cleaned[key] = {
                str(prop_name): _sanitize_schema(prop_schema)
                for prop_name, prop_schema in raw_value.items()
            }
        elif key in {"items", "any_of"}:
            cleaned[key] = _sanitize_schema(raw_value)
        else:
            cleaned[key] = raw_value
    return cleaned


def _openai_tools_to_gemini(tools: list[dict[str, Any]]) -> list[types.Tool]:
    declarations: list[types.FunctionDeclaration] = []
    for tool in tools:
        fn = tool.get("function") if isinstance(tool, dict) else None
        if not isinstance(fn, dict):
            continue
        name = str(fn.get("name") or "").strip()
        if not name:
            continue
        parameters = _sanitize_schema(fn.get("parameters") or {})
        declarations.append(
            types.FunctionDeclaration(
                name=name,
                description=str(fn.get("description") or ""),
                parameters=parameters,
            )
        )
    return [types.Tool(function_declarations=declarations)] if declarations else []


def _convert_messages(
    messages: list[dict[str, Any]],
    thought_signatures: dict[str, Any] | None = None,
) -> tuple[str | None, list[types.Content]]:
    """Maps OpenAI-style messages (including tool calls/results) to Gemini contents."""
    system_parts: list[str] = []
    contents: list[types.Content] = []
    tool_names: dict[str, str] = {}

    for message in messages:
        role = str(message.get("role") or "")
        if role == "system":
            text = str(message.get("content") or "").strip()
            if text:
                system_parts.append(text)
            continue

        if role == "user":
            text = str(message.get("content") or "")
            contents.append(types.Content(role="user", parts=[types.Part(text=text)]))
            continue

        if role == "assistant":
            parts: list[types.Part] = []
            content = message.get("content")
            if content:
                parts.append(types.Part(text=str(content)))
            for raw_call in message.get("tool_calls") or []:
                if not isinstance(raw_call, dict):
                    continue
                fn = raw_call.get("function") or {}
                if not isinstance(fn, dict):
                    continue
                name = str(fn.get("name") or "").strip()
                if not name:
                    continue
                call_id = str(raw_call.get("id") or "").strip()
                if call_id:
                    tool_names[call_id] = name
                try:
                    args = json.loads(str(fn.get("arguments") or "{}"))
                except json.JSONDecodeError:
                    args = {"raw": str(fn.get("arguments") or "")}
                if not isinstance(args, dict):
                    args = {"value": args}
                part_kwargs: dict[str, Any] = {
                    "function_call": types.FunctionCall(
                        id=call_id or None,
                        name=name,
                        args=args,
                    )
                }
                signature = (thought_signatures or {}).get(call_id)
                if signature is not None:
                    # Gemini 2.5/3 require replaying the encrypted thought
                    # signature on every function-call part in the history.
                    part_kwargs["thought_signature"] = signature
                parts.append(types.Part(**part_kwargs))
            if parts:
                contents.append(types.Content(role="model", parts=parts))
            continue

        if role == "tool":
            call_id = str(message.get("tool_call_id") or "").strip()
            name = tool_names.get(call_id, "tool_result")
            result_text = str(message.get("content") or "")
            contents.append(
                types.Content(
                    role="user",
                    parts=[
                        types.Part(
                            function_response=types.FunctionResponse(
                                id=call_id or None,
                                name=name,
                                response={"result": result_text},
                            )
                        )
                    ],
                )
            )

    return ("\n\n".join(system_parts) or None), contents


def _function_call_args(raw_args: Any) -> dict[str, Any]:
    if isinstance(raw_args, dict):
        return dict(raw_args)
    if raw_args is None:
        return {}
    return {"value": str(raw_args)}


_DEFAULT_GEMINI_FALLBACKS: tuple[str, ...] = (
    "gemini-3.5-flash-lite",
    "gemini-2.5-flash",
    "gemini-3.5-flash",
)


def _is_transient_gemini_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(
        tok in msg
        for tok in (
            "503",
            "unavailable",
            "high demand",
            "overloaded",
            "429",
            "resource_exhausted",
            "404",
            "not_found",
        )
    )


class GeminiBackend:
    """Streaming tool-calling backend for the Google Gemini API."""

    def __init__(
        self,
        *,
        name: BackendName = "gemini",
        api_key: str,
        model: str,
        ttft_timeout_s: float,
        total_timeout_s: float = 45.0,
        temperature: float = 0.2,
        fallback_models: tuple[str, ...] = _DEFAULT_GEMINI_FALLBACKS,
        client: Any | None = None,
    ) -> None:
        self.name: BackendName = name
        self.model = model
        self.ttft_timeout_s = ttft_timeout_s
        self.total_timeout_s = total_timeout_s
        self.temperature = temperature
        self.fallback_models = tuple(m for m in fallback_models if m and m != model)
        self._owns_client = client is None
        self._client = client or genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(
                retry_options=types.HttpRetryOptions(attempts=1)
            ),
        )
        # call_id -> encrypted thought signature emitted with the function call.
        # Needed so the tool-result follow-up request passes Gemini validation.
        self._thought_signatures: dict[str, Any] = {}
        self._max_thought_signatures = 256

    def _remember_thought_signature(self, call_id: str, signature: Any) -> None:
        if not call_id or signature is None:
            return
        self._thought_signatures[call_id] = signature
        if len(self._thought_signatures) > self._max_thought_signatures:
            oldest = next(iter(self._thought_signatures))
            self._thought_signatures.pop(oldest, None)

    def _build_config(self, *, system_instruction: str | None, tools: list[dict[str, Any]] | None) -> types.GenerateContentConfig:
        kwargs: dict[str, Any] = {
            "temperature": self.temperature,
            "automatic_function_calling": types.AutomaticFunctionCallingConfig(disable=True),
        }
        if system_instruction:
            kwargs["system_instruction"] = system_instruction
        gemini_tools = _openai_tools_to_gemini(tools or [])
        if gemini_tools:
            kwargs["tools"] = gemini_tools
        return types.GenerateContentConfig(**kwargs)

    async def stream_chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> AsyncIterator[StreamEvent]:
        system_instruction, contents = _convert_messages(
            messages, self._thought_signatures
        )
        if not contents:
            raise LLMBackendError("Gemini request contained no user or assistant content.")

        config = self._build_config(system_instruction=system_instruction, tools=tools)
        candidates_order = [self.model, *self.fallback_models]
        last_exc: Exception | None = None

        for idx, active_model in enumerate(candidates_order):
            start = time.perf_counter()
            ttft_deadline = start + self.ttft_timeout_s
            total_deadline = start + self.total_timeout_s
            first_token_seen = False
            pending_calls: dict[str, dict[str, Any]] = {}
            stream: Any = None

            try:
                remaining_ttft = max(0.001, ttft_deadline - time.perf_counter())
                stream = await asyncio.wait_for(
                    self._client.aio.models.generate_content_stream(
                        model=active_model,
                        contents=contents,
                        config=config,
                    ),
                    timeout=remaining_ttft,
                )
                stream_iter = stream.__aiter__()

                while True:
                    deadline = total_deadline if first_token_seen else ttft_deadline
                    remaining = deadline - time.perf_counter()
                    if remaining <= 0:
                        raise self._timeout_error(first_token_seen, model_name=active_model)

                    try:
                        chunk = await asyncio.wait_for(stream_iter.__anext__(), timeout=remaining)
                    except StopAsyncIteration:
                        break
                    except asyncio.TimeoutError as exc:
                        raise self._timeout_error(first_token_seen, model_name=active_model) from exc

                    saw_token = False
                    candidates = getattr(chunk, "candidates", None) or []
                    for candidate in candidates:
                        content = getattr(candidate, "content", None)
                        parts = getattr(content, "parts", None) or []
                        for part in parts:
                            function_call = getattr(part, "function_call", None)
                            if function_call is not None:
                                name = str(getattr(function_call, "name", "") or "").strip()
                                if not name:
                                    continue
                                call_id = str(getattr(function_call, "id", "") or "").strip()
                                key = call_id or f"call_{len(pending_calls) + 1}"
                                entry = pending_calls.setdefault(
                                    key,
                                    {"id": call_id or key, "name": name, "args": {}},
                                )
                                entry["name"] = name
                                entry["args"].update(
                                    _function_call_args(getattr(function_call, "args", None))
                                )
                                signature = getattr(part, "thought_signature", None)
                                if signature is not None:
                                    self._remember_thought_signature(
                                        str(entry["id"]), signature
                                    )
                                saw_token = True
                                continue

                            part_text = getattr(part, "text", None)
                            if part_text and not getattr(part, "thought", False):
                                saw_token = True
                                if not first_token_seen:
                                    first_token_seen = True
                                yield StreamEvent(kind="text_delta", text=str(part_text))

                    if saw_token and not first_token_seen:
                        first_token_seen = True
                        yield StreamEvent(kind="first_token")

                if pending_calls:
                    ordered = tuple(
                        ToolCallRequest(
                            id=str(entry["id"]),
                            name=str(entry["name"]),
                            arguments_json=json.dumps(
                                entry["args"], ensure_ascii=False, default=str
                            ),
                        )
                        for entry in pending_calls.values()
                    )
                    yield StreamEvent(kind="tool_calls", tool_calls=ordered)
                yield StreamEvent(kind="done")
                return

            except LLMTimeoutError:
                raise
            except asyncio.TimeoutError as exc:
                raise self._timeout_error(first_token_seen, model_name=active_model) from exc
            except genai_errors.APIError as exc:
                if (
                    not first_token_seen
                    and idx < len(candidates_order) - 1
                    and _is_transient_gemini_error(exc)
                ):
                    last_exc = exc
                    continue
                message = str(exc)
                if "timeout" in message.lower() or "deadline" in message.lower():
                    raise LLMTimeoutError(
                        f"gemini ({active_model}) request timed out: {message}"
                    ) from exc
                raise LLMBackendError(f"gemini ({active_model}) API error: {message}") from exc
            except Exception as exc:
                if (
                    not first_token_seen
                    and idx < len(candidates_order) - 1
                    and _is_transient_gemini_error(exc)
                ):
                    last_exc = exc
                    continue
                if isinstance(exc, LLMBackendError):
                    raise
                raise LLMBackendError(f"gemini ({active_model}) failed: {exc}") from exc
            finally:
                if stream is not None and hasattr(stream, "aclose"):
                    try:
                        await stream.aclose()
                    except Exception:
                        pass

        if last_exc is not None:
            raise LLMBackendError(f"gemini ({self.model}) API error: {last_exc}") from last_exc

    def _timeout_error(self, first_token_seen: bool, *, model_name: str | None = None) -> LLMTimeoutError:
        m = model_name or self.model
        if not first_token_seen:
            return LLMTimeoutError(
                f"gemini ({m}) timed out waiting for first token "
                f"after {self.ttft_timeout_s:.1f}s"
            )
        return LLMTimeoutError(
            f"gemini ({m}) exceeded total timeout of {self.total_timeout_s:.1f}s"
        )

    async def close(self) -> None:
        if not self._owns_client:
            return
        try:
            await self._client.aio.aclose()
        except Exception:
            try:
                self._client.close()
            except Exception:
                pass


def build_gemini_backend(
    cfg: AssistantConfig,
    *,
    require_gemini: bool = False,
) -> GeminiBackend | None:
    """Constructs the direct Gemini backend when GEMINI_API_KEY is configured."""
    api_key = get_gemini_api_key(
        cfg,
        required=require_gemini or cfg.llm.default_backend == "gemini",
        load_dotenv_file=False,
    )
    if api_key is None:
        return None
    gemini_cfg = cfg.llm.gemini
    return GeminiBackend(
        api_key=api_key,
        model=gemini_cfg.model,
        ttft_timeout_s=gemini_cfg.ttft_timeout_s,
        total_timeout_s=gemini_cfg.total_timeout_s,
        temperature=gemini_cfg.temperature,
    )
