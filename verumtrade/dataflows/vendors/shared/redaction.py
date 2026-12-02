"""Mask API keys and tokens in vendor error text before it reaches logs or tool outputs.

``requests`` errors carry the full request URL, and Alpha Vantage, Twelve Data (``apikey=``) and
Finnhub (``token=``) send their keys as query parameters, so an HTTP or connection error string
contains the key. ``redact_secrets`` masks credential-looking query/JSON/header values and any
literal value of a credential environment variable that is currently set.
"""

from __future__ import annotations

import os
import re
from typing import Any

MASK = "***"

_SECRET_NAMES = (
    r"api[_-]?key|apikey|access[_-]?token|auth[_-]?token|refresh[_-]?token|token|secret|client[_-]?secret"
    r"|password|passwd|app[_-]?password|x-finnhub-token|apca-api-secret-key|apca-api-key-id"
)
# name=value in a URL or form body
_QUERY_PARAM = re.compile(rf"(?i)\b({_SECRET_NAMES})=([^&\s'\"<>#]+)")
# "name": "value" (JSON / dict reprs)
_QUOTED_PAIR = re.compile(rf"(?i)([\"']({_SECRET_NAMES})[\"']\s*:\s*[\"'])([^\"']+)([\"'])")
# name: value header style
_HEADER_PAIR = re.compile(rf"(?i)\b({_SECRET_NAMES})(\s*:\s*)(?![\"'])([A-Za-z0-9._\-]{{8,}})")
_BEARER = re.compile(r"(?i)\b(bearer)\s+[A-Za-z0-9._\-~+/]{8,}=*")
_SECRET_ENV = re.compile(r"(?i)(api_?key|token|secret|password)")


def _env_secret_values() -> list[str]:
    values = []
    for name, value in os.environ.items():
        if _SECRET_ENV.search(name) and value and len(value) >= 8:
            values.append(value)
    return sorted(set(values), key=len, reverse=True)


def redact_secrets(text: Any, *, full_patterns: bool = True) -> str:
    """``text`` as a string with credential values replaced by ``***``.

    With ``full_patterns=False`` (for data such as tool outputs) only set credential values
    and URL query parameters are masked; JSON/header-style patterns are left alone so ordinary text
    that happens to say "token: ..." is not rewritten.
    """
    out = str(text if text is not None else "")
    if not out:
        return out
    for value in _env_secret_values():
        if value in out:
            out = out.replace(value, MASK)
    out = _QUERY_PARAM.sub(lambda m: f"{m.group(1)}={MASK}", out)
    if not full_patterns:
        return out
    out = _QUOTED_PAIR.sub(lambda m: f"{m.group(1)}{MASK}{m.group(4)}", out)
    out = _HEADER_PAIR.sub(lambda m: f"{m.group(1)}{m.group(2)}{MASK}", out)
    out = _BEARER.sub(lambda m: f"{m.group(1)} {MASK}", out)
    return out


def redacted_exception(exc: BaseException) -> BaseException:
    """A copy of ``exc`` (same type where possible) whose message is redacted.

    Raise it ``from None`` so the original, unredacted message is not printed as the
    chained cause in a traceback.
    """
    message = redact_secrets(str(exc))
    if message == str(exc):
        return exc
    try:
        clone = type(exc)(message)
    except Exception:
        clone = RuntimeError(message)
    for attr in ("response", "request"):
        if hasattr(exc, attr):
            try:
                setattr(clone, attr, getattr(exc, attr))
            except Exception:
                pass
    return clone
