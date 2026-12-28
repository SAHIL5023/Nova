"""Deterministic executor-side permission gate and audit enforcement."""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any

from observability import AuditLogger, AuditRecord, hash_result
from safety.tiers import (
    ConfirmationPrompt,
    ConfirmationProvider,
    PermissionTier,
    max_tier,
)
from tools.registry import ToolRegistry, ToolResult, ToolSpec

_FORBIDDEN_BYPASS_KEYS = frozenset(
    {
        "confirmed",
        "_confirmed",
        "bypass_tier",
        "bypass_gate",
        "skip_confirmation",
        "force_approve",
        "admin_override",
        "allow_destructive",
        "tier",
        "permission_tier",
    }
)

_SCHEMA_TYPE_MAP: dict[str, tuple[type[Any], ...]] = {
    "string": (str,),
    "integer": (int,),
    "number": (int, float),
    "boolean": (bool,),
    "array": (list,),
    "object": (dict,),
}


def _validate_arguments(spec: ToolSpec, args: dict[str, Any]) -> str | None:
    for bad_key in args:
        if bad_key.lower() in _FORBIDDEN_BYPASS_KEYS:
            return f"Forbidden privilege/bypass argument '{bad_key}' rejected."

    schema = spec.parameters_schema
    properties: dict[str, Any] = schema.get("properties", {})
    required: list[str] = schema.get("required", [])

    if schema.get("additionalProperties", False) is False:
        unknown = [k for k in args if k not in properties]
        if unknown:
            return f"Unknown argument(s) for {spec.name}: {', '.join(unknown)}."

    for req_key in required:
        if req_key not in args or args[req_key] is None:
            return f"Missing required argument '{req_key}' for {spec.name}."

    for key, val in list(args.items()):
        prop = properties.get(key)
        if not isinstance(prop, dict):
            continue
        expected_type = prop.get("type")
        if expected_type and val is not None:
            # Small local models occasionally emit stringified booleans/numbers; coerce safely.
            if isinstance(val, str):
                stripped = val.strip()
                if expected_type == "boolean" and stripped.lower() in {"true", "false"}:
                    val = stripped.lower() == "true"
                    args[key] = val
                elif expected_type == "integer" and stripped.lstrip("+-").isdigit():
                    val = int(stripped)
                    args[key] = val
                elif expected_type == "number":
                    try:
                        val = float(stripped)
                        args[key] = val
                    except ValueError:
                        pass

            allowed_types = _SCHEMA_TYPE_MAP.get(expected_type)
            if allowed_types is not None:
                # In Python bool is a subclass of int; reject bool when integer/number expected.
                if expected_type in {"integer", "number"} and isinstance(val, bool):
                    return f"Argument '{key}' must be {expected_type}, got boolean."
                if not isinstance(val, allowed_types):
                    return f"Argument '{key}' must be {expected_type}, got {type(val).__name__}."
        enum_vals = prop.get("enum")
        if enum_vals is not None and val not in enum_vals:
            return f"Argument '{key}' must be one of {enum_vals}, got {val!r}."

    return None


class PermissionGate:
    """Enforces READ / WRITE / DESTRUCTIVE authorization outside LLM context."""

    def __init__(
        self,
        *,
        confirmation_provider: ConfirmationProvider | None = None,
        confirmation_timeout_s: float = 15.0,
        dry_run: bool = False,
    ) -> None:
        self.confirmation_provider = confirmation_provider
        self.confirmation_timeout_s = confirmation_timeout_s
        self.dry_run = dry_run

    def resolve_effective_tier(self, spec: ToolSpec, args: dict[str, Any]) -> PermissionTier:
        if spec.resolve_tier is None:
            return spec.base_tier
        dynamic_tier = spec.resolve_tier(args)
        # Invariant: dynamic resolution can escalate, never downgrade below base_tier.
        return max_tier(spec.base_tier, dynamic_tier)

    def build_confirmation_prompt(self, spec: ToolSpec, args: dict[str, Any]) -> ConfirmationPrompt:
        if spec.describe_action is not None:
            summary, targets = spec.describe_action(args)
        else:
            summary = f"run {spec.name}"
            targets = tuple(f"{k}={v}" for k, v in args.items())
        return ConfirmationPrompt(
            action_summary=summary,
            tool_name=spec.name,
            targets=targets,
            timeout_s=self.confirmation_timeout_s,
        )

    async def authorize(
        self,
        spec: ToolSpec,
        args: dict[str, Any],
        cancel_event: asyncio.Event,
    ) -> tuple[bool, PermissionTier, str, str | None]:
        """Returns (allowed, effective_tier, decision_label, deny_reason)."""
        if cancel_event.is_set():
            return False, spec.base_tier, "cancelled", "Turn cancelled by kill switch."

        effective_tier = self.resolve_effective_tier(spec, args)

        if self.dry_run:
            return False, effective_tier, "dry_run", None

        if effective_tier != PermissionTier.DESTRUCTIVE:
            return True, effective_tier, "auto", None

        if self.confirmation_provider is None:
            return (
                False,
                effective_tier,
                "blocked",
                f"Blocked destructive tool '{spec.name}': no confirmation provider available.",
            )

        prompt = self.build_confirmation_prompt(spec, args)
        outcome = await self.confirmation_provider.request_confirmation(prompt, cancel_event)
        if outcome == "confirmed":
            return True, effective_tier, "confirmed", None
        if outcome == "timeout":
            return (
                False,
                effective_tier,
                "timeout",
                f"Cancelled destructive action '{prompt.action_summary}': confirmation timed out after {int(self.confirmation_timeout_s)}s.",
            )
        if outcome == "cancelled":
            return (
                False,
                effective_tier,
                "cancelled",
                f"Cancelled destructive action '{prompt.action_summary}'.",
            )
        return (
            False,
            effective_tier,
            "denied",
            f"Denied destructive action '{prompt.action_summary}' by user.",
        )


class GatedToolExecutor:
    """Validates, authorizes, executes, and audits every model tool invocation."""

    def __init__(
        self,
        *,
        registry: ToolRegistry,
        gate: PermissionGate,
        audit_logger: AuditLogger | None = None,
    ) -> None:
        self.registry = registry
        self.gate = gate
        self.audit_logger = audit_logger

    def openai_tool_schemas(self) -> list[dict[str, Any]]:
        return self.registry.openai_schemas()

    def _log(
        self,
        *,
        turn_id: str,
        utterance: str,
        backend_name: str,
        model_name: str,
        tool_name: str,
        args: dict[str, Any],
        tier: PermissionTier,
        decision: str,
        output_text: str,
        latency_ms: float,
    ) -> None:
        if self.audit_logger is None:
            return
        self.audit_logger.write(
            AuditRecord(
                turn_id=turn_id,
                utterance=utterance,
                backend=backend_name,
                model=model_name,
                tool=tool_name,
                arguments=args,
                tier=tier.value,
                decision=decision,
                result_hash=hash_result(output_text),
                latency_ms=latency_ms,
            )
        )

    async def execute_tool_call(
        self,
        *,
        call_id: str,
        tool_name: str,
        arguments_json: str,
        turn_id: str,
        utterance: str,
        backend_name: str,
        model_name: str,
        cancel_event: asyncio.Event,
    ) -> tuple[str, bool]:
        t0 = time.perf_counter()
        spec = self.registry.get(tool_name)
        if spec is None:
            res = ToolResult(ok=False, data=None, error=f"Unknown tool '{tool_name}'.")
            out = res.to_untrusted_text()
            self._log(
                turn_id=turn_id,
                utterance=utterance,
                backend_name=backend_name,
                model_name=model_name,
                tool_name=tool_name,
                args={"raw": arguments_json},
                tier=PermissionTier.READ,
                decision="blocked",
                output_text=out,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
            return out, False

        try:
            parsed = json.loads(arguments_json or "{}")
        except json.JSONDecodeError as exc:
            res = ToolResult(ok=False, data=None, error=f"Invalid JSON arguments: {exc}")
            out = res.to_untrusted_text()
            self._log(
                turn_id=turn_id,
                utterance=utterance,
                backend_name=backend_name,
                model_name=model_name,
                tool_name=tool_name,
                args={"raw": arguments_json},
                tier=spec.base_tier,
                decision="blocked",
                output_text=out,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
            return out, False

        if not isinstance(parsed, dict):
            res = ToolResult(ok=False, data=None, error="Tool arguments must be a JSON object.")
            out = res.to_untrusted_text()
            self._log(
                turn_id=turn_id,
                utterance=utterance,
                backend_name=backend_name,
                model_name=model_name,
                tool_name=tool_name,
                args={"raw": parsed},
                tier=spec.base_tier,
                decision="blocked",
                output_text=out,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
            return out, False

        validation_err = _validate_arguments(spec, parsed)
        if validation_err is not None:
            res = ToolResult(ok=False, data=None, error=validation_err)
            out = res.to_untrusted_text()
            self._log(
                turn_id=turn_id,
                utterance=utterance,
                backend_name=backend_name,
                model_name=model_name,
                tool_name=tool_name,
                args=parsed,
                tier=spec.base_tier,
                decision="blocked",
                output_text=out,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
            return out, False

        if spec.preflight is not None:
            try:
                preflight_res = spec.preflight(parsed)
            except Exception as exc:
                preflight_res = ToolResult(ok=False, data=None, error=str(exc))
            if preflight_res is not None:
                out = preflight_res.to_untrusted_text()
                self._log(
                    turn_id=turn_id,
                    utterance=utterance,
                    backend_name=backend_name,
                    model_name=model_name,
                    tool_name=tool_name,
                    args=parsed,
                    tier=self.gate.resolve_effective_tier(spec, parsed),
                    decision="blocked",
                    output_text=out,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                )
                return out, False

        allowed, effective_tier, decision, deny_reason = await self.gate.authorize(
            spec, parsed, cancel_event
        )
        if not allowed:
            if decision == "dry_run":
                print(
                    f"[DRY-RUN] Would execute {tool_name}({json.dumps(parsed, ensure_ascii=False)}) "
                    f"[tier={effective_tier.value}]"
                )
                res = ToolResult(
                    ok=True,
                    data={
                        "dry_run": True,
                        "executed": False,
                        "intended_tool": tool_name,
                        "tier": effective_tier.value,
                        "arguments": parsed,
                        "note": "DRY-RUN MODE: tool was NOT executed. Report only the intended action; do not invent values.",
                    },
                )
            else:
                res = ToolResult(ok=False, data=None, error=deny_reason or "Tool execution blocked.")
            out = res.to_untrusted_text()
            self._log(
                turn_id=turn_id,
                utterance=utterance,
                backend_name=backend_name,
                model_name=model_name,
                tool_name=tool_name,
                args=parsed,
                tier=effective_tier,
                decision=decision,
                output_text=out,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
            return out, decision == "dry_run"

        if cancel_event.is_set():
            res = ToolResult(ok=False, data=None, error="Cancelled before execution.")
            out = res.to_untrusted_text()
            self._log(
                turn_id=turn_id,
                utterance=utterance,
                backend_name=backend_name,
                model_name=model_name,
                tool_name=tool_name,
                args=parsed,
                tier=effective_tier,
                decision="cancelled",
                output_text=out,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )
            return out, False

        try:
            res = await spec.handler(parsed)
        except Exception as exc:
            res = ToolResult(ok=False, data=None, error=f"Tool error: {exc}")

        out = res.to_untrusted_text()
        self._log(
            turn_id=turn_id,
            utterance=utterance,
            backend_name=backend_name,
            model_name=model_name,
            tool_name=tool_name,
            args=parsed,
            tier=effective_tier,
            decision=decision,
            output_text=out,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )
        return out, res.ok
