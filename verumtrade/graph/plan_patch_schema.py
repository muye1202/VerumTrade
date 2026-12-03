from __future__ import annotations

from typing import Any, TypedDict
import json
import re

from pydantic import ValidationError

from verumtrade.graph.debate_schema import ALLOWED_DECISION_FIELDS
from verumtrade.graph.structured_schemas import PlanPatch


class PatchValidationResult(TypedDict, total=False):
    patch_id: str
    valid: bool
    reason: str
    patch: dict[str, Any]
    normalized: dict[str, Any]


def validate_plan_patches(
    patches: list[dict[str, Any]] | None,
    *,
    trader_plan: dict[str, Any] | None,
    evidence_ids: list[str] | set[str],
    target_plan_version: str | None = None,
    evidence_aliases: dict[str, list[str]] | None = None,
) -> list[PatchValidationResult]:
    """Validate risk-analyst plan patches against the live trader plan.

    ``evidence_ids`` are the citable evidence-ledger IDs. ``evidence_aliases`` maps other IDs the
    debate uses (evidence-graph inference IDs such as ``inf_market_001``, fact/source refs) to the
    ledger IDs behind them; a cited alias counts only if at least one of those is citable.
    """
    valid_evidence = {str(item) for item in evidence_ids}
    aliases = {str(k): [str(v) for v in vals or []] for k, vals in (evidence_aliases or {}).items()}
    plan = trader_plan if isinstance(trader_plan, dict) else {}
    # Without an explicit version, the live version is the plan's own id.
    target_plan_version = str(target_plan_version or live_plan_version(plan))
    results: list[PatchValidationResult] = []

    for raw in patches or []:
        raw = dict(raw or {})
        # Set by unique_patch_ids, not part of the patch schema.
        original_patch_id = raw.pop("original_patch_id", None)
        patch, normalized = _normalize_patch(raw, target_plan_version)
        if original_patch_id:
            normalized["patch_id"] = original_patch_id
        patch_id = str(patch.get("patch_id") or "").strip()
        evidence_trace = _trace_cited_evidence(patch, valid_evidence, aliases)
        if evidence_trace:
            normalized["evidence_trace"] = evidence_trace
        reason = _patch_rejection_reason(
            patch,
            plan=plan,
            valid_evidence=valid_evidence | set(evidence_trace),
            target_plan_version=target_plan_version,
            untraced=_untraced_aliases(patch, valid_evidence, aliases),
        )
        result: PatchValidationResult = {
            "patch_id": patch_id,
            "valid": not bool(reason),
            "reason": reason,
            "patch": patch,
        }
        if normalized:
            result["normalized"] = normalized
        results.append(result)
    return results


def _cited_ids(patch: dict[str, Any]) -> list[str]:
    return [str(item).strip() for item in patch.get("evidence_ids") or [] if str(item).strip()]


def _trace_cited_evidence(
    patch: dict[str, Any], valid_evidence: set[str], aliases: dict[str, list[str]]
) -> dict[str, list[str]]:
    """Cited non-ledger IDs that resolve to citable ledger evidence, with the ledger IDs behind them."""
    trace: dict[str, list[str]] = {}
    for ref in _cited_ids(patch):
        if ref in valid_evidence:
            continue
        backing = [item for item in aliases.get(ref, []) if item in valid_evidence]
        if backing:
            trace[ref] = backing
    return trace


def _untraced_aliases(patch: dict[str, Any], valid_evidence: set[str], aliases: dict[str, list[str]]) -> list[str]:
    """Cited IDs that exist (as an alias) but whose backing ledger evidence is all inadmissible."""
    return [
        ref
        for ref in _cited_ids(patch)
        if ref not in valid_evidence and ref in aliases and not any(item in valid_evidence for item in aliases[ref])
    ]


# Affirmative short-side instructions. The system is long-only, so a patch that writes one into
# the long plan is rejected. Negated mentions ("no long or short authorized") and terms such as
# "short interest" or "short-term" are not short setups.
_SHORT_TOKENS = re.compile(r"[a-z0-9.]+")
_SHORT_NOT_A_SETUP = {"interest", "term", "squeeze", "ratio", "float", "dated", "covering", "cover", "seller", "sellers", "sale", "sales", "report", "volume", "lived", "window", "list"}
_NEGATORS = {"no", "not", "never", "nor", "without", "avoid", "don't", "dont", "zero"}


def short_setup_problem(value: Any) -> str:
    """Why ``value`` describes a short entry (empty when it does not)."""
    tokens = _SHORT_TOKENS.findall(str(value or "").lower().replace("_", " ").replace("-", " "))
    for idx, token in enumerate(tokens):
        if token not in {"short", "shorts", "shorting"}:
            continue
        following = tokens[idx + 1] if idx + 1 < len(tokens) else ""
        if following in _SHORT_NOT_A_SETUP:
            continue
        if any(word in _NEGATORS for word in tokens[max(0, idx - 4) : idx]):
            continue
        return "long-only system: patch proposes a short setup; express a bearish view as HOLD, smaller size or a stricter long trigger"
    return ""


# patch_type spellings analysts use for "change this field".
_PATCH_TYPE_ALIASES = {"plan_patch": "modify", "patch": "modify", "update": "modify", "change": "modify", "replace": "modify"}


def _normalize_patch(patch: dict[str, Any], live_version: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Resolve "current"-style version aliases and patch_type synonyms; returns (patch, what changed)."""
    normalized: dict[str, Any] = {}
    requested = patch.get("target_plan_version")
    resolved = resolve_target_plan_version(requested, live_version)
    if resolved != str(requested or "").strip():
        patch["target_plan_version"] = resolved
        normalized["target_plan_version"] = requested
    patch_type = str(patch.get("patch_type") or "").strip()
    alias = _PATCH_TYPE_ALIASES.get(patch_type.lower())
    if alias:
        patch["patch_type"] = alias
        normalized["patch_type"] = patch_type
    return patch, normalized


# Names an analyst may use for "the plan you are looking at"; they resolve to the live version.
CURRENT_PLAN_ALIASES = frozenset({"current", "latest", "live", "active", "current_plan", "latest_plan", "trader_plan"})


def resolve_target_plan_version(value: Any, live_version: str) -> str:
    """The plan version a patch targets, with "current"-style aliases resolved to ``live_version``."""
    text = str(value or "").strip()
    return live_version if text.lower() in CURRENT_PLAN_ALIASES else text


def live_plan_version(trader_plan: Any) -> str:
    plan = trader_plan if isinstance(trader_plan, dict) else {}
    return str(plan.get("plan_id") or "trader_plan_v1")


def patch_target_prompt_rule(state: dict[str, Any] | None) -> str:
    """Prompt lines that give risk analysts the live plan version and its executable fields."""
    plan = (state or {}).get("trader_plan_v1")
    plan = plan if isinstance(plan, dict) else {}
    version = live_plan_version(plan)
    fields = {k: v for k, v in plan.items() if k in ALLOWED_DECISION_FIELDS}
    graph = (state or {}).get("evidence_graph")
    inference_ids = [
        str(item.get("id"))
        for item in ((graph or {}).get("inferences") or [] if isinstance(graph, dict) else [])
        if isinstance(item, dict) and item.get("id") and item.get("depends_on")
    ][:20]
    inference_note = f" Inference IDs in this run: {', '.join(inference_ids)}." if inference_ids else ""
    return (
        f'- Set target_plan_version to exactly "{version}" (the live trader plan). Any other name is rejected as stale.\n'
        '- patch_type is one of "modify", "add", "remove"; materiality is one of "low", "medium", "high".\n'
        f"- old_value must equal the live plan's current value of that field: {json.dumps(fields, ensure_ascii=False)}\n"
        "- evidence_ids may cite evidence-ledger IDs (E-...) and evidence-graph inference IDs (inf_...) whose "
        f"supporting facts are admitted ledger evidence; any other ID is rejected.{inference_note}\n"
        "- The system is long-only: never propose a short entry, short trigger or short target. Express a bearish "
        "view as HOLD / no new exposure, a smaller size, or a stricter long trigger."
    )


def apply_valid_plan_patches(
    trader_plan: dict[str, Any] | None,
    validation_results: list[dict[str, Any]] | None,
) -> dict[str, Any]:
    patched = dict(trader_plan or {})
    for result in validation_results or []:
        if not isinstance(result, dict) or not result.get("valid"):
            continue
        patch = result.get("patch")
        if not isinstance(patch, dict):
            continue
        field = str(patch.get("field") or "").strip()
        if field not in ALLOWED_DECISION_FIELDS:
            continue
        patch_type = str(patch.get("patch_type") or "").strip()
        if patch_type == "remove":
            patched.pop(field, None)
        else:
            patched[field] = patch.get("new_value")
    return patched


def extract_plan_patches_from_text(text: Any) -> list[dict[str, Any]]:
    content = str(text or "")
    patches: list[dict[str, Any]] = []
    for obj in _json_objects(content):
        if str(obj.get("patch_id") or "").strip() and str(obj.get("field") or "").strip():
            patches.append(obj)
    return unique_patch_ids(patches)


def unique_patch_ids(patches: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One ID per distinct patch across the whole risk debate.

    Analysts restart their numbering each round, so a later round's different patch can reuse an
    earlier ID (``safe_patch_002`` twice). An exact repeat (same ID and content, e.g. a patch
    quoted again) is dropped; a different patch under a used ID becomes ``<id>_r2``, ``<id>_r3``...
    in debate order, with the model's ID kept as ``original_patch_id``.
    """
    seen: dict[str, list[str]] = {}
    used: set[str] = set()
    out: list[dict[str, Any]] = []
    for patch in patches:
        pid = str(patch.get("patch_id") or "").strip()
        body = json.dumps({k: v for k, v in patch.items() if k != "patch_id"}, sort_keys=True, default=str)
        if body in seen.get(pid, []):
            continue
        seen.setdefault(pid, []).append(body)
        if pid in used:
            n = 2
            while f"{pid}_r{n}" in used:
                n += 1
            patch = {**patch, "patch_id": f"{pid}_r{n}", "original_patch_id": pid}
        used.add(str(patch["patch_id"]))
        out.append(patch)
    return out


def _patch_rejection_reason(
    patch: dict[str, Any],
    *,
    plan: dict[str, Any],
    valid_evidence: set[str],
    target_plan_version: str,
    untraced: list[str] | None = None,
) -> str:
    targeted = str(patch.get("target_plan_version") or "").strip()
    if targeted != target_plan_version:
        return f"patch targets stale plan version {targeted or '(none)'!r}; live version is {target_plan_version!r}"
    if str(patch.get("patch_type") or "").strip() not in {"modify", "add", "remove"}:
        return "invalid patch_type"
    field = str(patch.get("field") or "").strip()
    if field not in ALLOWED_DECISION_FIELDS:
        return "invalid patch field"
    evidence_ids = [str(item) for item in patch.get("evidence_ids") or [] if str(item)]
    if not evidence_ids:
        return "missing evidence_ids"
    untraced_set = set(untraced or [])
    not_admitted = [item for item in evidence_ids if item in untraced_set]
    if not_admitted:
        return f"evidence_ids do not trace to admitted ledger evidence: {', '.join(not_admitted)}"
    missing = [item for item in evidence_ids if item not in valid_evidence]
    if missing:
        return f"unknown evidence_ids: {', '.join(missing)}"
    if patch.get("old_value") == patch.get("new_value"):
        return "patch does not change executable field"
    short_problem = short_setup_problem(patch.get("new_value"))
    if short_problem:
        return short_problem
    if field in plan and patch.get("old_value") != plan.get(field):
        return "old_value does not match target plan"
    if not str(patch.get("reason") or "").strip():
        return "missing reason"
    schema_reason = _schema_validation_reason(patch)
    if schema_reason:
        return schema_reason
    return ""


def _schema_validation_reason(patch: dict[str, Any]) -> str:
    try:
        PlanPatch.model_validate(patch)
    except ValidationError as exc:
        first = exc.errors()[0] if exc.errors() else {}
        loc = ".".join(str(part) for part in first.get("loc", ()))
        msg = str(first.get("msg") or "invalid contract schema")
        return f"schema validation failed: {loc} {msg}".strip()
    return ""


def _json_objects(text: str) -> list[dict[str, Any]]:
    objects: list[dict[str, Any]] = []
    starts = [idx for idx, char in enumerate(text) if char == "{"]
    for start in starts:
        depth = 0
        for end, char in enumerate(text[start:], start=start):
            if char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    try:
                        parsed = json.loads(text[start : end + 1])
                    except Exception:
                        break
                    if isinstance(parsed, dict):
                        objects.append(parsed)
                    break
    return objects
