from __future__ import annotations

import json
import os
import uuid
from typing import Any

from google import genai
from google.genai import types

from incidentzero.domain.models import ModelReply, ToolCall
from .errors import PermanentModelError, TransientModelError


class GeminiModelClient:
    """Google Gemini model adapter implementing the ModelClient protocol."""

    def __init__(self, api_key: str | None = None, model: str = "gemini-2.5-flash") -> None:
        self.model = model
        resolved_key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        self.client = genai.Client(api_key=resolved_key)

    def _translate_error(self, exc: Exception) -> Exception:
        msg = str(exc)
        code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
        if code in {408, 409, 429, 500, 502, 503, 504} or any(
            tok in msg for tok in ("429", "RESOURCE_EXHAUSTED", "UNAVAILABLE", "503", "500", "DEADLINE_EXCEEDED")
        ):
            return TransientModelError(msg)
        return PermanentModelError(msg)

    @staticmethod
    def _to_gemini_tools(tools: list[dict[str, Any]]) -> list[types.Tool]:
        declarations = []
        for item in tools:
            fn = item.get("function", {})
            declarations.append(
                types.FunctionDeclaration(
                    name=fn["name"],
                    description=fn.get("description", ""),
                    parameters_json_schema=fn.get("parameters", {"type": "object", "properties": {}}),
                )
            )
        return [types.Tool(function_declarations=declarations)]

    @staticmethod
    def _to_gemini_contents(messages: list[dict[str, Any]]) -> tuple[str | None, list[types.Content]]:
        system_parts: list[str] = []
        contents: list[types.Content] = []
        call_id_to_name: dict[str, str] = {}

        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content") or ""
            if role == "system":
                if content:
                    system_parts.append(str(content))
                continue

            if role == "assistant":
                parts: list[types.Part] = []
                if content:
                    parts.append(types.Part.from_text(text=str(content)))
                for tc in msg.get("tool_calls") or []:
                    fn = tc.get("function", {})
                    name = fn.get("name", "")
                    if tc.get("id") and name:
                        call_id_to_name[tc["id"]] = name
                    raw_args = fn.get("arguments", "{}")
                    try:
                        parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else (raw_args or {})
                    except Exception:
                        parsed_args = {}
                    parts.append(types.Part.from_function_call(name=name, args=parsed_args))
                if parts:
                    contents.append(types.Content(role="model", parts=parts))
                continue

            if role == "tool":
                try:
                    parsed_resp = json.loads(content) if isinstance(content, str) else {"result": content}
                except Exception:
                    parsed_resp = {"raw": str(content)}
                if not isinstance(parsed_resp, dict):
                    parsed_resp = {"result": parsed_resp}
                tool_name = call_id_to_name.get(msg.get("tool_call_id", "")) or parsed_resp.get("tool") or "tool"
                contents.append(
                    types.Content(
                        role="user",
                        parts=[types.Part.from_function_response(name=str(tool_name), response=parsed_resp)],
                    )
                )
                continue

            contents.append(types.Content(role="user", parts=[types.Part.from_text(text=str(content))]))

        system_instruction = "\n\n".join(system_parts) if system_parts else None
        return system_instruction, contents

    def decide(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> ModelReply:
        system_instruction, contents = self._to_gemini_contents(messages)
        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            tools=self._to_gemini_tools(tools),
            tool_config=types.ToolConfig(
                function_calling_config=types.FunctionCallingConfig(mode="AUTO")
            ),
            temperature=0.1,
        )
        try:
            response = self.client.models.generate_content(
                model=self.model,
                contents=contents,
                config=config,
            )
        except Exception as exc:
            raise self._translate_error(exc) from exc

        calls: list[ToolCall] = []
        text_chunks: list[str] = []
        candidates = getattr(response, "candidates", None) or []
        if candidates and getattr(candidates[0], "content", None):
            for part in candidates[0].content.parts or []:
                fc = getattr(part, "function_call", None)
                if fc:
                    args = dict(fc.args) if fc.args else {}
                    calls.append(ToolCall(id=f"call_{uuid.uuid4().hex[:8]}", name=fc.name, arguments=args))
                elif getattr(part, "text", None):
                    text_chunks.append(part.text)

        usage: dict[str, int] = {}
        um = getattr(response, "usage_metadata", None)
        if um:
            usage = {
                "prompt_tokens": getattr(um, "prompt_token_count", 0) or 0,
                "completion_tokens": getattr(um, "candidates_token_count", 0) or 0,
                "total_tokens": getattr(um, "total_token_count", 0) or 0,
            }

        return ModelReply(
            content="\n".join(text_chunks) if text_chunks else None,
            tool_calls=calls,
            usage=usage,
            finish_reason=str(getattr(candidates[0], "finish_reason", "")) if candidates else None,
        )

    def structured(self, messages: list[dict[str, Any]], schema_name: str, schema: dict[str, Any]) -> dict[str, Any]:
        system_instruction, contents = self._to_gemini_contents(messages)
        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            response_mime_type="application/json",
            response_json_schema=schema,
            temperature=0.1,
        )
        try:
            response = self.client.models.generate_content(
                model=self.model,
                contents=contents,
                config=config,
            )
        except Exception as exc:
            raise self._translate_error(exc) from exc

        raw_text = getattr(response, "text", None) or "{}"
        try:
            return json.loads(raw_text)
        except json.JSONDecodeError as exc:
            raise TransientModelError(f"Gemini returned invalid structured JSON: {raw_text[:160]}") from exc
