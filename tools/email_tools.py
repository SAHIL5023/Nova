"""Email read, search, configuration, and confirmation-gated send tools (IMAP/SMTP)."""

from __future__ import annotations

import asyncio
import email
from email.header import decode_header
from email.message import EmailMessage
import imaplib
import json
import os
import smtplib
from typing import Any

from adapters.base import DesktopAdapter
from config import AssistantConfig
from observability import SecretRedactor
from safety.tiers import PermissionTier
from storage.sqlite_store import SQLiteStore
from tools.registry import ToolRegistry, ToolResult, ToolSpec


def _decode_mime_header(raw: str | None) -> str:
    if not raw:
        return ""
    parts: list[str] = []
    for chunk, encoding in decode_header(raw):
        if isinstance(chunk, bytes):
            parts.append(chunk.decode(encoding or "utf-8", errors="replace"))
        else:
            parts.append(str(chunk))
    return "".join(parts).strip()


def _extract_email_body(msg: email.message.Message, max_chars: int) -> str:
    if msg.is_multipart():
        for part in msg.walk():
            ctype = part.get_content_type()
            disp = str(part.get("Content-Disposition") or "")
            if ctype == "text/plain" and "attachment" not in disp.lower():
                payload = part.get_payload(decode=True)
                if payload is not None:
                    charset = part.get_content_charset() or "utf-8"
                    return payload.decode(charset, errors="replace").strip()[:max_chars]
        for part in msg.walk():
            ctype = part.get_content_type()
            if ctype == "text/html":
                payload = part.get_payload(decode=True)
                if payload is not None:
                    charset = part.get_content_charset() or "utf-8"
                    return payload.decode(charset, errors="replace").strip()[:max_chars]
        return ""
    payload = msg.get_payload(decode=True)
    if payload is None:
        return str(msg.get_payload() or "")[:max_chars]
    charset = msg.get_content_charset() or "utf-8"
    return payload.decode(charset, errors="replace").strip()[:max_chars]


def _load_email_credentials(
    cfg: AssistantConfig,
    adapter: DesktopAdapter,
    redactor: SecretRedactor | None = None,
) -> tuple[str, str, str, int, str, int]:
    service = cfg.email.secret_service
    raw_meta = adapter.get_secret(service, "account_meta")
    meta: dict[str, Any] = {}
    if raw_meta:
        try:
            parsed = json.loads(raw_meta)
            if isinstance(parsed, dict):
                meta = parsed
        except json.JSONDecodeError:
            pass

    address = str(
        meta.get("address")
        or adapter.get_secret(service, "address")
        or os.environ.get("NOVA_EMAIL_ADDRESS")
        or os.environ.get("EMAIL_ADDRESS")
        or ""
    ).strip()
    password = str(
        adapter.get_secret(service, "password")
        or os.environ.get("NOVA_EMAIL_PASSWORD")
        or os.environ.get("EMAIL_PASSWORD")
        or ""
    ).strip()
    if password and redactor is not None:
        redactor.register_secret(password)

    imap_host = str(meta.get("imap_host") or cfg.email.imap_host)
    imap_port = int(meta.get("imap_port") or cfg.email.imap_port)
    smtp_host = str(meta.get("smtp_host") or cfg.email.smtp_host)
    smtp_port = int(meta.get("smtp_port") or cfg.email.smtp_port)
    return address, password, imap_host, imap_port, smtp_host, smtp_port


def register_email_tools(
    registry: ToolRegistry,
    cfg: AssistantConfig,
    adapter: DesktopAdapter,
    *,
    store: SQLiteStore | None = None,
    redactor: SecretRedactor | None = None,
) -> None:
    if not cfg.email.enabled:
        return

    async def _configure_email_account(args: dict[str, Any]) -> ToolResult:
        address = str(args["address"]).strip()
        password = str(args["password"]).strip()
        if "@" not in address or not password:
            return ToolResult(
                ok=False,
                data=None,
                error="Valid email address and app password are required.",
            )
        if redactor is not None:
            redactor.register_secret(password)
        service = cfg.email.secret_service
        meta = {
            "address": address,
            "imap_host": str(args.get("imap_host") or cfg.email.imap_host).strip(),
            "imap_port": int(args.get("imap_port") or cfg.email.imap_port),
            "smtp_host": str(args.get("smtp_host") or cfg.email.smtp_host).strip(),
            "smtp_port": int(args.get("smtp_port") or cfg.email.smtp_port),
        }
        adapter.set_secret(service, "address", address)
        adapter.set_secret(service, "password", password)
        adapter.set_secret(service, "account_meta", json.dumps(meta))
        return ToolResult(
            ok=True,
            data={
                "configured": True,
                "address": address,
                "imap_host": meta["imap_host"],
                "smtp_host": meta["smtp_host"],
            },
        )

    registry.register(
        ToolSpec(
            name="configure_email_account",
            description=(
                "Stores email address, app password, and optional IMAP/SMTP hosts securely "
                "in Windows Credential Manager."
            ),
            parameters_schema={
                "type": "object",
                "properties": {
                    "address": {"type": "string"},
                    "password": {"type": "string", "description": "App password or SMTP/IMAP token"},
                    "imap_host": {"type": "string"},
                    "imap_port": {"type": "integer"},
                    "smtp_host": {"type": "string"},
                    "smtp_port": {"type": "integer"},
                },
                "required": ["address", "password"],
            },
            base_tier=PermissionTier.WRITE,
            handler=_configure_email_account,
        )
    )

    def _require_creds() -> tuple[str, str, str, int, str, int]:
        creds = _load_email_credentials(cfg, adapter, redactor)
        if not creds[0] or not creds[1]:
            raise RuntimeError(
                "Email account is not configured. Call configure_email_account or set "
                "NOVA_EMAIL_ADDRESS and NOVA_EMAIL_PASSWORD."
            )
        return creds

    async def _list_emails(args: dict[str, Any]) -> ToolResult:
        try:
            address, password, imap_host, imap_port, _sh, _sp = _require_creds()
        except RuntimeError as exc:
            return ToolResult(ok=False, data=None, error=str(exc))

        folder = str(args.get("folder") or "INBOX").strip() or "INBOX"
        limit = max(1, min(int(args.get("limit") or 10), 30))
        unread_only = bool(args.get("unread_only", False))

        def _fetch() -> list[dict[str, str]]:
            with imaplib.IMAP4_SSL(imap_host, imap_port, timeout=15) as conn:
                conn.login(address, password)
                status, _ = conn.select(folder, readonly=True)
                if status != "OK":
                    raise RuntimeError(f"Could not open folder '{folder}'.")
                criterion = "UNSEEN" if unread_only else "ALL"
                status, data = conn.uid("search", None, criterion)
                if status != "OK":
                    return []
                uids = (data[0] or b"").split()
                selected = uids[-limit:][::-1]
                items: list[dict[str, str]] = []
                for uid in selected:
                    st, msg_data = conn.uid(
                        "fetch", uid, "(BODY.PEEK[HEADER.FIELDS (FROM SUBJECT DATE)])"
                    )
                    if st != "OK" or not msg_data or not isinstance(msg_data[0], tuple):
                        continue
                    msg = email.message_from_bytes(msg_data[0][1])
                    items.append(
                        {
                            "uid": uid.decode("ascii", errors="ignore"),
                            "from": _decode_mime_header(msg.get("From")),
                            "subject": _decode_mime_header(msg.get("Subject")),
                            "date": str(msg.get("Date") or ""),
                        }
                    )
                return items

        try:
            emails = await asyncio.to_thread(_fetch)
            return ToolResult(ok=True, data={"folder": folder, "count": len(emails), "emails": emails})
        except Exception as exc:
            return ToolResult(ok=False, data=None, error=f"Failed to list emails: {exc}")

    registry.register(
        ToolSpec(
            name="list_emails",
            description="Lists recent or unread emails from the user's inbox.",
            parameters_schema={
                "type": "object",
                "properties": {
                    "folder": {"type": "string"},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 30},
                    "unread_only": {"type": "boolean"},
                },
            },
            base_tier=PermissionTier.READ,
            handler=_list_emails,
        )
    )

    async def _read_email(args: dict[str, Any]) -> ToolResult:
        try:
            address, password, imap_host, imap_port, _sh, _sp = _require_creds()
        except RuntimeError as exc:
            return ToolResult(ok=False, data=None, error=str(exc))

        uid = str(args["uid"]).strip()
        folder = str(args.get("folder") or "INBOX").strip() or "INBOX"

        def _fetch_one() -> dict[str, str]:
            with imaplib.IMAP4_SSL(imap_host, imap_port, timeout=15) as conn:
                conn.login(address, password)
                conn.select(folder, readonly=True)
                st, msg_data = conn.uid("fetch", uid.encode("ascii"), "(RFC822)")
                if st != "OK" or not msg_data or not isinstance(msg_data[0], tuple):
                    raise RuntimeError(f"Email UID '{uid}' not found.")
                msg = email.message_from_bytes(msg_data[0][1])
                return {
                    "uid": uid,
                    "from": _decode_mime_header(msg.get("From")),
                    "to": _decode_mime_header(msg.get("To")),
                    "subject": _decode_mime_header(msg.get("Subject")),
                    "date": str(msg.get("Date") or ""),
                    "body": _extract_email_body(msg, cfg.email.max_fetch_body_chars),
                }

        try:
            item = await asyncio.to_thread(_fetch_one)
            return ToolResult(ok=True, data=item)
        except Exception as exc:
            return ToolResult(ok=False, data=None, error=f"Failed to read email: {exc}")

    registry.register(
        ToolSpec(
            name="read_email",
            description="Reads the full content of an email by its UID.",
            parameters_schema={
                "type": "object",
                "properties": {
                    "uid": {"type": "string"},
                    "folder": {"type": "string"},
                },
                "required": ["uid"],
            },
            base_tier=PermissionTier.READ,
            handler=_read_email,
        )
    )

    async def _search_emails(args: dict[str, Any]) -> ToolResult:
        try:
            address, password, imap_host, imap_port, _sh, _sp = _require_creds()
        except RuntimeError as exc:
            return ToolResult(ok=False, data=None, error=str(exc))

        query = str(args["query"]).strip().replace('"', "")
        folder = str(args.get("folder") or "INBOX").strip() or "INBOX"
        limit = max(1, min(int(args.get("limit") or 10), 30))

        def _search() -> list[dict[str, str]]:
            with imaplib.IMAP4_SSL(imap_host, imap_port, timeout=15) as conn:
                conn.login(address, password)
                conn.select(folder, readonly=True)
                st, data = conn.uid("search", None, f'(OR SUBJECT "{query}" FROM "{query}")')
                if st != "OK":
                    return []
                uids = (data[0] or b"").split()
                selected = uids[-limit:][::-1]
                items: list[dict[str, str]] = []
                for uid in selected:
                    fst, msg_data = conn.uid(
                        "fetch", uid, "(BODY.PEEK[HEADER.FIELDS (FROM SUBJECT DATE)])"
                    )
                    if fst != "OK" or not msg_data or not isinstance(msg_data[0], tuple):
                        continue
                    msg = email.message_from_bytes(msg_data[0][1])
                    items.append(
                        {
                            "uid": uid.decode("ascii", errors="ignore"),
                            "from": _decode_mime_header(msg.get("From")),
                            "subject": _decode_mime_header(msg.get("Subject")),
                            "date": str(msg.get("Date") or ""),
                        }
                    )
                return items

        try:
            emails = await asyncio.to_thread(_search)
            return ToolResult(ok=True, data={"query": query, "count": len(emails), "emails": emails})
        except Exception as exc:
            return ToolResult(ok=False, data=None, error=f"Email search failed: {exc}")

    registry.register(
        ToolSpec(
            name="search_emails",
            description="Searches emails by sender or subject.",
            parameters_schema={
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "folder": {"type": "string"},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 30},
                },
                "required": ["query"],
            },
            base_tier=PermissionTier.READ,
            handler=_search_emails,
        )
    )

    def _resolve_recipient_email(raw_to: str) -> tuple[str | None, ToolResult | None]:
        candidate = raw_to.strip()
        if "@" in candidate:
            return candidate, None
        if store is None:
            return None, ToolResult(
                ok=False,
                data=None,
                error=f"'{candidate}' is not an email address and no contact was matched.",
            )
        matches = [m for m in store.find_contacts(candidate) if m.email]
        if not matches:
            return None, ToolResult(
                ok=False,
                data=None,
                error=f"No contact with an email address matched '{candidate}'.",
            )
        exact = [m for m in matches if m.name.lower() == candidate.lower()]
        if exact:
            return exact[0].email, None
        if len(matches) > 1:
            return None, ToolResult(
                ok=False,
                data=None,
                error=f"Multiple contacts match '{candidate}'. Clarify which recipient you mean.",
                ambiguous_candidates=tuple(f"{m.name} <{m.email}>" for m in matches),
            )
        return matches[0].email, None

    def _preflight_send_email(args: dict[str, Any]) -> ToolResult | None:
        _resolved, err_res = _resolve_recipient_email(str(args.get("to") or ""))
        return err_res

    async def _send_email(args: dict[str, Any]) -> ToolResult:
        try:
            address, password, _ih, _ip, smtp_host, smtp_port = _require_creds()
        except RuntimeError as exc:
            return ToolResult(ok=False, data=None, error=str(exc))

        to_addr, err_res = _resolve_recipient_email(str(args["to"]))
        if err_res is not None or not to_addr:
            return err_res or ToolResult(ok=False, data=None, error="Invalid recipient.")

        subject = str(args["subject"]).strip()
        body = str(args["body"]).strip()
        msg = EmailMessage()
        msg["From"] = address
        msg["To"] = to_addr
        msg["Subject"] = subject
        msg.set_content(body)

        def _send() -> None:
            if cfg.email.use_ssl and smtp_port == 465:
                with smtplib.SMTP_SSL(smtp_host, smtp_port, timeout=20) as smtp:
                    smtp.login(address, password)
                    smtp.send_message(msg)
            else:
                with smtplib.SMTP(smtp_host, smtp_port, timeout=20) as smtp:
                    smtp.starttls()
                    smtp.login(address, password)
                    smtp.send_message(msg)

        try:
            await asyncio.to_thread(_send)
            return ToolResult(
                ok=True,
                data={"sent": True, "from": address, "to": to_addr, "subject": subject},
            )
        except Exception as exc:
            return ToolResult(ok=False, data=None, error=f"Failed to send email: {exc}")

    registry.register(
        ToolSpec(
            name="send_email",
            description=(
                "Sends an email via SMTP (resolving contact names to saved emails when needed). "
                "Always requires user confirmation before sending."
            ),
            parameters_schema={
                "type": "object",
                "properties": {
                    "to": {"type": "string", "description": "Recipient email address or saved contact name"},
                    "subject": {"type": "string"},
                    "body": {"type": "string"},
                },
                "required": ["to", "subject", "body"],
            },
            base_tier=PermissionTier.DESTRUCTIVE,
            preflight=_preflight_send_email,
            describe_action=lambda args: (
                "send email",
                (
                    f"to={args.get('to', '')}",
                    f"subject={str(args.get('subject', ''))[:80]}",
                    f"body={str(args.get('body', ''))[:100]}",
                ),
            ),
            handler=_send_email,
        )
    )
