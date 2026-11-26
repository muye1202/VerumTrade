"""Deterministic stand-in model for offline checks. It makes no network calls and costs nothing.

With tools bound it calls each offered tool once (so a replay exercises every data path), then
answers with plain text. Asked for a final decision, it returns a schema-valid one.
"""

from __future__ import annotations

import json
import re
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

_EXTRA_ARGS = {
    "indicator": "rsi", "look_back_days": 30, "question": "revenue and gross margin", "form_types": "10-Q,8-K",
    "freq": "quarterly", "limit": 5,
}


class StubChatModel(BaseChatModel):
    ticker: str
    as_of: str
    action: str = "BUY"
    reference_price: float = 100.0
    tools: list[Any] = []
    exercise_tools: bool = True

    @property
    def _llm_type(self) -> str:
        return "backtest-stub"

    def bind_tools(self, tools, **kwargs):
        return self.model_copy(update={"tools": list(tools)})

    def with_structured_output(self, schema, **kwargs):
        raise NotImplementedError("stub model has no structured output")

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        text = "\n".join(str(getattr(m, "content", m)) for m in messages)
        calls = self._tool_calls(messages) if self.tools and self.exercise_tools else []
        content = "" if calls else self._answer(text)
        message = AIMessage(
            content=content,
            tool_calls=calls,
            usage_metadata={
                "input_tokens": len(text) // 4, "output_tokens": max(1, len(content) // 4),
                "total_tokens": len(text) // 4 + max(1, len(content) // 4),
            },
        )
        return ChatResult(generations=[ChatGeneration(message=message)])

    def _tool_calls(self, messages) -> list[dict[str, Any]]:
        done = {m.name for m in messages if isinstance(m, ToolMessage)}
        accession = next(
            iter(re.findall(r"\d{10}-\d{2}-\d{6}", "\n".join(str(m.content) for m in messages if isinstance(m, ToolMessage)))), ""
        )
        calls = []
        for tool in self.tools:
            name = getattr(tool, "name", "")
            if not name or name in done:
                continue
            args: dict[str, Any] = {}
            skip = False
            for key, spec in (getattr(tool, "args", None) or {}).items():
                if key in {"symbol", "ticker"}:
                    args[key] = self.ticker
                elif key in {"curr_date", "end_date"}:
                    args[key] = self.as_of
                elif key == "start_date":
                    args[key] = f"{int(self.as_of[:4]) - 1}{self.as_of[4:]}" if name == "get_stock_data" else self._days_before(20)
                elif key == "accession_number":
                    skip, args[key] = not accession, accession
                elif "default" not in spec and key in _EXTRA_ARGS:
                    args[key] = _EXTRA_ARGS[key]
            if not skip:
                calls.append({"name": name, "args": args, "id": f"stub-{name}"})
        return calls

    def _days_before(self, days: int) -> str:
        from datetime import date, timedelta

        return (date.fromisoformat(self.as_of) - timedelta(days=days)).isoformat()

    def _answer(self, text: str) -> str:
        if "BEGIN_DECISION_JSON" in text and "Risk Management Judge" in text:
            return f"Stub decision.\nBEGIN_DECISION_JSON\n{json.dumps(self._decision())}\nEND_DECISION_JSON"
        return f"Stub analysis of {self.ticker} as of {self.as_of}. EXECUTION_INTENT: ACT_NOW"

    def _decision(self) -> dict[str, Any]:
        hold = self.action == "HOLD"
        ref = self.reference_price
        return {
            "action": self.action, "ticker": self.ticker, "quantity": None,
            "order_type": "MARKET" if hold else "LIMIT", "time_in_force": "DAY", "extended_hours": False,
            "limit_price": None if hold else round(ref, 2), "stop_price": None, "trail_percent": None, "trail_price": None,
            "stop_loss": round(ref * 0.94, 2), "take_profit": round(ref * 1.08, 2),
            "position_size_pct": None if hold else 0.05, "time_horizon": "1-2 weeks", "confidence": "LOW",
            "rationale": "stub", "decision_version": "v1", "execution_intent": "act_now", "override_reason": None,
            "rationale_evidence_ids": ["E-MKT-001"], "accepted_patches": [], "rejected_patches": [],
            "no_material_change_reason": "stub model proposes no changes",
        }
