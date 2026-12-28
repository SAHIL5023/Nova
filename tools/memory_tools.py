"""Tools for persistent contacts and long-term user memory/preferences."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

from safety.tiers import PermissionTier
from storage.sqlite_store import SQLiteStore
from tools.registry import ToolRegistry, ToolResult, ToolSpec


def register_memory_tools(registry: ToolRegistry, store: SQLiteStore) -> None:
    async def _save_contact(args: dict[str, Any]) -> ToolResult:
        name = str(args["name"]).strip()
        if not name:
            return ToolResult(ok=False, data=None, error="Contact name cannot be empty.")
        entry = store.upsert_contact(
            name,
            phone=str(args.get("phone") or ""),
            email=str(args.get("email") or ""),
            whatsapp=str(args.get("whatsapp") or ""),
            notes=str(args.get("notes") or ""),
        )
        return ToolResult(ok=True, data=asdict(entry))

    registry.register(
        ToolSpec(
            name="save_contact",
            description=(
                "Saves or updates a contact (phone, email, WhatsApp name/number, notes) "
                "for messaging and email lookups."
            ),
            parameters_schema={
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "Contact display name"},
                    "phone": {"type": "string", "description": "Phone number with country code if known"},
                    "email": {"type": "string", "description": "Email address"},
                    "whatsapp": {"type": "string", "description": "WhatsApp display name or phone"},
                    "notes": {"type": "string", "description": "Optional notes"},
                },
                "required": ["name"],
            },
            base_tier=PermissionTier.WRITE,
            handler=_save_contact,
        )
    )

    async def _lookup_contact(args: dict[str, Any]) -> ToolResult:
        query = str(args.get("query") or "").strip()
        matches = store.find_contacts(query)
        return ToolResult(
            ok=True,
            data={"count": len(matches), "contacts": [asdict(m) for m in matches]},
        )

    registry.register(
        ToolSpec(
            name="lookup_contact",
            description="Looks up saved contacts by name, phone, email, or WhatsApp handle.",
            parameters_schema={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Name or partial match (empty lists all)"}
                },
            },
            base_tier=PermissionTier.READ,
            handler=_lookup_contact,
        )
    )

    def _preflight_delete_contact(args: dict[str, Any]) -> ToolResult | None:
        name = str(args.get("name") or "").strip()
        matches = store.find_contacts(name)
        if not matches:
            return ToolResult(ok=False, data=None, error=f"No contact found matching '{name}'.")
        exact = [m for m in matches if m.name.lower() == name.lower()]
        if not exact and len(matches) > 1:
            return ToolResult(
                ok=False,
                data=None,
                error=f"Multiple contacts match '{name}'.",
                ambiguous_candidates=tuple(m.name for m in matches),
            )
        return None

    async def _delete_contact(args: dict[str, Any]) -> ToolResult:
        name = str(args["name"]).strip()
        matches = store.find_contacts(name)
        if not matches:
            return ToolResult(ok=False, data=None, error=f"No contact found matching '{name}'.")
        exact = [m for m in matches if m.name.lower() == name.lower()]
        target = exact[0] if exact else matches[0]
        deleted = store.delete_contact(target.name)
        return ToolResult(ok=deleted, data={"deleted": target.name if deleted else None})

    registry.register(
        ToolSpec(
            name="delete_contact",
            description="Deletes a saved contact by name.",
            parameters_schema={
                "type": "object",
                "properties": {"name": {"type": "string"}},
                "required": ["name"],
            },
            base_tier=PermissionTier.DESTRUCTIVE,
            preflight=_preflight_delete_contact,
            describe_action=lambda args: ("delete contact", (str(args.get("name", "")),)),
            handler=_delete_contact,
        )
    )

    async def _save_memory(args: dict[str, Any]) -> ToolResult:
        key = str(args["key"]).strip()
        value = str(args["value"]).strip()
        if not key or not value:
            return ToolResult(ok=False, data=None, error="Memory key and value must not be empty.")
        entry = store.save_memory(
            key,
            value,
            category=str(args.get("category") or "general"),
        )
        return ToolResult(ok=True, data=asdict(entry))

    registry.register(
        ToolSpec(
            name="save_memory",
            description=(
                "Stores a persistent user fact, preference, workspace path, or habit "
                "across sessions."
            ),
            parameters_schema={
                "type": "object",
                "properties": {
                    "key": {"type": "string", "description": "Short unique memory key"},
                    "value": {"type": "string", "description": "Fact or preference to remember"},
                    "category": {"type": "string", "description": "Optional category (e.g. work, coding, personal)"},
                },
                "required": ["key", "value"],
            },
            base_tier=PermissionTier.WRITE,
            handler=_save_memory,
        )
    )

    async def _recall_memory(args: dict[str, Any]) -> ToolResult:
        query = str(args.get("query") or "").strip()
        category = str(args.get("category") or "").strip()
        entries = store.search_memories(query=query, category=category)
        return ToolResult(
            ok=True,
            data={"count": len(entries), "memories": [asdict(e) for e in entries]},
        )

    registry.register(
        ToolSpec(
            name="recall_memory",
            description="Searches saved long-term user memories and preferences.",
            parameters_schema={
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "category": {"type": "string"},
                },
            },
            base_tier=PermissionTier.READ,
            handler=_recall_memory,
        )
    )

    def _preflight_delete_memory(args: dict[str, Any]) -> ToolResult | None:
        key = str(args.get("key") or "").strip()
        if store.get_memory(key) is None:
            return ToolResult(ok=False, data=None, error=f"Memory '{key}' not found.")
        return None

    async def _delete_memory(args: dict[str, Any]) -> ToolResult:
        key = str(args["key"]).strip()
        deleted = store.delete_memory(key)
        return ToolResult(ok=deleted, data={"deleted": key if deleted else None})

    registry.register(
        ToolSpec(
            name="delete_memory",
            description="Deletes a saved long-term memory entry by key.",
            parameters_schema={
                "type": "object",
                "properties": {"key": {"type": "string"}},
                "required": ["key"],
            },
            base_tier=PermissionTier.DESTRUCTIVE,
            preflight=_preflight_delete_memory,
            describe_action=lambda args: ("delete saved memory", (str(args.get("key", "")),)),
            handler=_delete_memory,
        )
    )
