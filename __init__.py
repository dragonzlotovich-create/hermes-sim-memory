"""Self-Improvement Memory (SIM) plugin for Hermes Agent.

Brings the SIM pattern from arXiv:2611.18856 into Hermes's skill evolution loop:
- `sim_memory` tool for reading, recording, and verifying SIM entries.
- `/sim` slash command for human inspection, verification, merging, and unlocking guards.
- `pre_api_request` model/provider/platform provenance tracking keyed by `(session_id, task_id)`.
- `pre_tool_call` anti-loop guard on `skill_manage` mutations (model-aware CRSI).
- `post_tool_call` auto-capture fallback (batch-grouped); explicit records whose write never
  landed (failed, blocked, or staged) are rolled back.
- `on_skill_lifecycle` cross-session reuse tracking to flag attempts ready for verification.
- `transform_tool_result` verification nudge on `skill_view` when reused pending patches exist.
- Static system prompt section (cache-friendly, never goes stale mid-session).
"""

from __future__ import annotations

import json
import logging
import threading
import time
from collections import OrderedDict
from typing import Any, Callable, Mapping, Optional

from .store import SimStore, VALID_OBSERVED, default_skill_failure_limit

logger = logging.getLogger(__name__)

_DEFAULT_MAX_CONSECUTIVE_FAILURES = 3
_DEFAULT_MAX_PENDING_UNVERIFIED = 6
_RECORD_DEDUP_TTL_SECONDS = 120.0
_MAX_SESSION_CACHE = 512
_MAX_NUDGE_ITEMS = 5
_MAX_NUDGE_PREDICTED_CHARS = 120
# Hermes platforms whose skill loads are maintenance passes, not real reuse of a skill.
_NON_REUSE_PLATFORMS = frozenset({"curator"})

_MUTATING_SKILL_ACTIONS = frozenset({"patch", "edit", "write_file", "create", "remove_file", "delete"})
# `create` is guarded too: it can only succeed when the skill is gone, i.e. a blocked skill being re-created.
_GUARDED_SKILL_ACTIONS = _MUTATING_SKILL_ACTIONS

_STATIC_PROMPT_SECTION = """### Self-Improvement Memory (SIM) for Skills
Before mutating any skill with `skill_manage` (use `tool_call(name="sim_memory", ...)` if deferred behind Tool Search):
1. Call `sim_memory(action="read", skill="<name>")` to inspect prior root causes, edits, models, and observed outcomes.
2. Call `sim_memory(action="record", skill="<name>", root_cause="..." or problem_id="P...", what="...", predicted="...")` **BEFORE** calling `skill_manage`.
3. Once a subsequent session has reused a previously patched skill, close the loop with `sim_memory(action="verify", problem_id="P...", observed="fixed|partial|missed|regressed", outcome_notes="<concrete evidence>")`.
4. Never repeat an edit that already failed on the same model without new evidence; reassess inherited fixes when switching models."""

_state_lock = threading.Lock()
# LRU: (session_id, task_id) -> (model, provider, platform)
_model_cache: OrderedDict[tuple[str, str], tuple[str, str, str]] = OrderedDict()
# (session_id, skill) -> list of (monotonic expiry, problem_id, attempt_idx) tokens,
# consumed 1-for-1 on post_tool_call so a recorded attempt can be rolled back if its write never lands.
_recent_explicit_records: dict[tuple[str, str], list[tuple[float, str, int]]] = {}
# LRU set: (session_id, skill) already nudged via transform_tool_result in this session.
_nudged_skill_views: OrderedDict[tuple[str, str], None] = OrderedDict()
# Active runtime config / get_config getter captured at register(ctx)
_plugin_cfg: dict[str, Any] = {}
_get_config_fn: Optional[Callable[[str, Any], Any]] = None


def _get_store() -> SimStore:
    base_dir = _plugin_cfg.get("base_dir")
    return SimStore(base_dir=base_dir)


def _int_cfg(key: str, default: int) -> int:
    val = _plugin_cfg.get(key)
    if val is None and _get_config_fn is not None:
        try:
            val = _get_config_fn(key, default)
        except Exception:
            val = default
    if val is None:
        return default
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


def _guard_limits() -> dict[str, int]:
    """Resolve all guard thresholds from runtime config (0 disables a guard)."""
    max_fail = _int_cfg("max_consecutive_failures", _DEFAULT_MAX_CONSECUTIVE_FAILURES)
    return {
        "max_consecutive_failures": max_fail,
        "max_pending_unverified": _int_cfg("max_pending_unverified", _DEFAULT_MAX_PENDING_UNVERIFIED),
        "max_skill_consecutive_failures": _int_cfg(
            "max_skill_consecutive_failures", default_skill_failure_limit(max_fail)
        ),
    }


def _remember_model(
    session_id: str,
    task_id: str,
    model: Optional[str],
    provider: Optional[str] = None,
    platform: Optional[str] = None,
) -> None:
    if not model:
        return
    clean_sid = (session_id or "").strip()
    clean_tid = (task_id or "").strip()
    if not clean_sid and not clean_tid:
        return
    entry = (str(model), str(provider or ""), str(platform or "").strip().lower())
    with _state_lock:
        for key in ((clean_sid, clean_tid), (clean_sid, "")) if (clean_sid and clean_tid) else ((clean_sid, clean_tid),):
            _model_cache[key] = entry
            _model_cache.move_to_end(key)
            while len(_model_cache) > _MAX_SESSION_CACHE:
                _model_cache.popitem(last=False)


def _lookup_entry(session_id: str, task_id: str = "") -> Optional[tuple[str, str, str]]:
    clean_sid = (session_id or "").strip()
    clean_tid = (task_id or "").strip()
    with _state_lock:
        for key in ((clean_sid, clean_tid), (clean_sid, "")) if clean_sid else ((("", clean_tid),) if clean_tid else ()):
            if key in _model_cache:
                _model_cache.move_to_end(key)
                return _model_cache[key]
    return None


def _lookup_model(session_id: str, task_id: str = "") -> tuple[str, str]:
    """Return exact (model, provider) for `(session_id, task_id)` or `(session_id, "")`; never guess."""
    entry = _lookup_entry(session_id, task_id)
    return (entry[0], entry[1]) if entry else ("unknown", "")


def _lookup_platform(session_id: str, task_id: str = "") -> str:
    entry = _lookup_entry(session_id, task_id)
    return entry[2] if entry else ""


def _mark_explicit_record(session_id: str, skill: str, problem_id: str, attempt_idx: int) -> None:
    clean_sid = (session_id or "").strip()
    expires = time.monotonic() + _RECORD_DEDUP_TTL_SECONDS
    with _state_lock:
        bucket = _recent_explicit_records.setdefault((clean_sid, skill), [])
        bucket.append((expires, str(problem_id), int(attempt_idx)))


def _consume_explicit_record(session_id: str, skill: str) -> Optional[tuple[str, int]]:
    """Consume the oldest live explicit-record token for `(session_id, skill)`; return `(problem_id, idx)`."""
    clean_sid = (session_id or "").strip()
    now = time.monotonic()
    with _state_lock:
        key = (clean_sid, skill)
        live = [tok for tok in _recent_explicit_records.get(key, []) if tok[0] >= now]
        if not live:
            _recent_explicit_records.pop(key, None)
            return None
        _expires, pid, idx = live.pop(0)
        if live:
            _recent_explicit_records[key] = live
        else:
            _recent_explicit_records.pop(key, None)
        return (pid, idx)


def _extract_skill_ops(args: Optional[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Normalize both batch (`operations=[...]`) and legacy flat `skill_manage` args."""
    if not isinstance(args, Mapping):
        return []
    ops = args.get("operations")
    if isinstance(ops, list) and ops:
        default_name = str(args.get("name") or "").strip()
        out = []
        for op in ops:
            if isinstance(op, Mapping):
                action = str(op.get("action") or "").strip().lower()
                name = str(op.get("name") or default_name).strip()
                out.append({"action": action, "name": name, "raw": dict(op)})
        return out
    action = str(args.get("action") or "").strip().lower()
    name = str(args.get("name") or "").strip()
    if action and name:
        return [{"action": action, "name": name, "raw": dict(args)}]
    return []


def _canonical_skill_name(name: str) -> str:
    """Strip optional `category/` prefix so SIM keys stay consistent with skill_usage."""
    clean = (name or "").strip().strip("/")
    return clean.rsplit("/", 1)[-1] if "/" in clean else clean


def _summarize_op(op: Mapping[str, Any]) -> tuple[str, list[str]]:
    raw = op.get("raw") or {}
    action = op.get("action") or "patch"
    file_path = str(raw.get("file_path") or "SKILL.md").strip()
    files = [file_path] if file_path else ["SKILL.md"]
    if action == "patch":
        if raw.get("content") and not raw.get("old_string"):
            return f"Auto-captured full SKILL.md rewrite ({file_path})", files
        old_s = str(raw.get("old_string") or "").strip().replace("\n", " ")[:80]
        new_s = str(raw.get("new_string") or "").strip().replace("\n", " ")[:80]
        if old_s or new_s:
            return f"Auto-captured patch on {file_path}: '{old_s}' -> '{new_s}'", files
    elif action == "write_file":
        return f"Auto-captured write_file on {file_path}", files
    elif action == "remove_file":
        return f"Auto-captured remove_file on {file_path}", files
    elif action == "delete":
        return "Auto-captured skill deletion", files
    elif action == "edit":
        return f"Auto-captured full edit of {file_path}", files
    elif action == "create":
        return f"Auto-captured skill creation ({file_path})", files
    return f"Auto-captured {action} on {file_path}", files


def _parse_tool_result(result: Any) -> Optional[dict[str, Any]]:
    if isinstance(result, dict):
        return result
    if isinstance(result, str):
        text = result.strip()
        if text.startswith("{"):
            try:
                parsed = json.loads(text)
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                return None
    return None


# --- Hooks -------------------------------------------------------------------

def _on_pre_api_request(
    session_id: str = "",
    task_id: str = "",
    model: Optional[str] = None,
    provider: Optional[str] = None,
    platform: Optional[str] = None,
    **_: Any,
) -> None:
    """Capture exact (model, provider, platform) on every LLM API request (turns, /refine, forks, failovers)."""
    try:
        _remember_model(session_id, task_id, model, provider, platform)
    except Exception:
        logger.debug("sim-memory pre_api_request failed", exc_info=True)


def _on_pre_tool_call(
    tool_name: str = "",
    args: Optional[dict[str, Any]] = None,
    session_id: str = "",
    task_id: str = "",
    **_: Any,
) -> Optional[dict[str, str]]:
    """Model-aware anti-loop gate before `skill_manage` mutations (fail-open on internal errors)."""
    if tool_name != "skill_manage":
        return None
    try:
        ops = _extract_skill_ops(args)
        if not ops:
            return None
        store = _get_store()
        current_model, _ = _lookup_model(session_id, task_id)
        limits = _guard_limits()
        state = None  # loaded lazily, once per call, without taking the store lock
        seen_skills: set[str] = set()
        for op in ops:
            if op["action"] not in _GUARDED_SKILL_ACTIONS:
                continue
            skill = _canonical_skill_name(op["name"])
            if not skill or skill in seen_skills:
                continue
            seen_skills.add(skill)
            if state is None:
                state = store.load()
            blk = store.check_churn_guard(skill, current_model=current_model, state=state, **limits)
            if blk is None:
                continue
            prefix = f"SIM loop guard blocked {op['action']} on skill '{skill}': "
            suffix = (
                f" Do not work around this by editing the skill's files with other tools; "
                f"ask the user to run `/sim unlock {skill}` if a retry is justified."
            )
            if blk["reason"] == "consecutive_failures":
                detail = (
                    f"problem {blk['problem_id']} ({blk['root_cause']!r}) already has "
                    f"{blk['count']} failed/regressed attempts on model '{blk['model']}' (limit {blk['limit']}). "
                    f"Inspect sim_memory(action='read', skill='{skill}') and switch strategy or model."
                )
            elif blk["reason"] == "skill_consecutive_failures":
                detail = (
                    f"{blk['count']} failed/regressed attempts across its problems on model '{blk['model']}' "
                    f"since the last fix (limit {blk['limit']}). Rephrasing the root cause does not reset this. "
                    f"Inspect sim_memory(action='read', skill='{skill}') and switch strategy or model."
                )
            else:
                detail = (
                    f"{blk['count']} consecutive unverified pending patches (limit {blk['limit']}). "
                    f"Verify earlier attempts with sim_memory(action='verify', ...) after reuse in a later session."
                )
            return {"action": "block", "message": prefix + detail + suffix}
    except Exception:
        logger.debug("sim-memory pre_tool_call guard error (fail-open)", exc_info=True)
    return None


def _on_post_tool_call(
    tool_name: str = "",
    args: Optional[dict[str, Any]] = None,
    result: Any = None,
    status: str = "",
    session_id: str = "",
    task_id: str = "",
    **_: Any,
) -> None:
    """Auto-capture skill_manage edits that bypassed explicit `sim_memory(action='record')`."""
    if tool_name != "skill_manage":
        return
    try:
        ops = _extract_skill_ops(args)
        if not ops:
            return

        # Check failure or staged-for-approval outcomes via parsed JSON.
        parsed = _parse_tool_result(result)
        not_applied = bool(status and str(status).lower() in {"error", "blocked", "cancelled"})
        if parsed is not None:
            if parsed.get("success") is False or (parsed.get("error") and not parsed.get("success")):
                not_applied = True
            if parsed.get("staged") is True:
                # Staged for approval: nothing landed now, and approval replays outside tool hooks.
                not_applied = True
        if not_applied:
            # Roll back the explicit record prepared for this call (one token per skill) so it neither
            # lingers as a pending attempt that never landed nor swallows a later edit.
            store = _get_store()
            for sk in dict.fromkeys(_canonical_skill_name(op["name"]) for op in ops):
                if not sk:
                    continue
                token = _consume_explicit_record(session_id, sk)
                if token is not None:
                    store.discard_attempt(token[0], token[1])
            return

        # Group batch operations per skill so a multi-op edit counts as ONE attempt per skill.
        by_skill: dict[str, list[dict[str, Any]]] = {}
        for op in ops:
            if op["action"] not in _MUTATING_SKILL_ACTIONS:
                continue
            skill = _canonical_skill_name(op["name"])
            if skill:
                by_skill.setdefault(skill, []).append(op)
        if not by_skill:
            return

        store = _get_store()
        resolved_model, resolved_provider = _lookup_model(session_id, task_id)
        for skill, skill_ops in by_skill.items():
            if _consume_explicit_record(session_id, skill) is not None:
                continue
            summaries: list[str] = []
            files: list[str] = []
            for op in skill_ops:
                s, f_list = _summarize_op(op)
                summaries.append(s)
                for f in f_list:
                    if f not in files:
                        files.append(f)
            what = summaries[0] if len(summaries) == 1 else f"Auto-captured {len(summaries)}-op batch: " + "; ".join(summaries[:3])
            # One synthetic problem per (skill, session): unrelated unrecorded edits from different
            # sessions must not share a failure streak or a guard message.
            scope = (session_id or "").strip() or "no session"
            store.record_attempt(
                skill=skill,
                root_cause=f"Unclassified maintenance on {skill} (session {scope})",
                what=what,
                files=files,
                predicted="Unspecified (auto-captured; verify on next skill reuse)",
                action=skill_ops[0]["action"],
                model=resolved_model,
                provider=resolved_provider,
                session_id=session_id,
                auto_captured=True,
            )
    except Exception:
        logger.debug("sim-memory post_tool_call auto-capture failed", exc_info=True)


def _has_nudged_skill_view(session_id: str, skill: str) -> bool:
    key = ((session_id or "").strip(), (skill or "").strip())
    with _state_lock:
        if key in _nudged_skill_views:
            _nudged_skill_views.move_to_end(key)
            return True
    return False


def _mark_nudged_skill_view(session_id: str, skill: str) -> bool:
    """Record `(session_id, skill)` as nudged; return False if already present."""
    key = ((session_id or "").strip(), (skill or "").strip())
    with _state_lock:
        if key in _nudged_skill_views:
            _nudged_skill_views.move_to_end(key)
            return False
        _nudged_skill_views[key] = None
        while len(_nudged_skill_views) > _MAX_SESSION_CACHE:
            _nudged_skill_views.popitem(last=False)
        return True


def _collect_reused_pending(state: Mapping[str, Any], skill: str) -> list[tuple[str, int, str]]:
    """Collect `(problem_id, idx, predicted)` for independently reused pending attempts, oldest first."""
    matches: list[tuple[str, int, str, str]] = []
    problems = state.get("problems", [])
    if not isinstance(problems, list):
        return []
    for prob in problems:
        if not isinstance(prob, Mapping):
            continue
        pid = str(prob.get("id") or "")
        attempts = prob.get("attempts", [])
        if not isinstance(attempts, list):
            continue
        for att in attempts:
            if not isinstance(att, Mapping):
                continue
            if att.get("skill") != skill or att.get("observed") != "pending":
                continue
            if not att.get("reused_after_patch"):
                continue
            reused_sid = str(att.get("reused_session_id") or "").strip()
            if not reused_sid:
                continue
            att_sid = str(att.get("session_id") or "").strip()
            if att_sid and reused_sid == att_sid:
                continue
            try:
                idx = int(att.get("idx", 0))
            except (TypeError, ValueError):
                idx = 0
            ts = str(att.get("ts") or "")
            predicted = str(att.get("predicted") or "")
            matches.append((ts, idx, pid, predicted))
    matches.sort(key=lambda item: (item[0], item[1]))
    return [(pid, idx, predicted) for _ts, idx, pid, predicted in matches]


def _format_sim_nudge(skill: str, items: list[tuple[str, int, str]], *, total: int) -> str:
    cap_note = f" (showing {len(items)} most recent)" if total > len(items) else ""
    header = (
        f"[SIM] Skill '{skill}' has {total} reused pending patch(es) ready for verification{cap_note}. "
        f"After exercising this skill, close the loop with "
        f"sim_memory(action='verify', problem_id='P...', attempt_idx=..., "
        f"observed='fixed|partial|missed|regressed', outcome_notes='<concrete evidence>'):"
    )
    lines = [header]
    for pid, idx, predicted in items:
        compact = " ".join(predicted.split())
        if len(compact) > _MAX_NUDGE_PREDICTED_CHARS:
            compact = compact[: _MAX_NUDGE_PREDICTED_CHARS - 3].rstrip() + "..."
        lines.append(f"  - {pid}#{idx}: {compact}")
    return "\n".join(lines)


def _on_transform_tool_result(
    tool_name: str = "",
    args: Optional[Mapping[str, Any]] = None,
    result: Any = None,
    status: str = "",
    error_type: Optional[str] = None,
    session_id: str = "",
    task_id: str = "",
    **_: Any,
) -> Optional[str]:
    """Append a compact [SIM] verification nudge to `skill_view` results with reused pending patches."""
    if tool_name != "skill_view":
        return None
    try:
        if not isinstance(args, Mapping):
            return None
        raw_fp = args.get("file_path")
        if raw_fp is not None and (not isinstance(raw_fp, str) or raw_fp.strip()):
            return None
        if not isinstance(result, str):
            return None
        stripped = result.strip()
        if not stripped:
            return None
        if error_type or (status and str(status).strip().lower() not in {"ok", "success"}):
            return None

        clean_sid = (session_id or "").strip()
        clean_tid = (task_id or "").strip()
        sid = clean_sid or clean_tid
        if not sid:
            return None
        platform = _lookup_platform(clean_sid, clean_tid) or (
            _lookup_platform(sid, "") if not clean_sid else ""
        )
        if platform in _NON_REUSE_PLATFORMS:
            return None

        parsed = _parse_tool_result(stripped)
        if stripped.startswith("{") and parsed is None:
            return None
        if parsed is not None:
            if parsed.get("success") is False or (parsed.get("error") and parsed.get("success") is not True):
                return None
            if (
                parsed.get("dedup") is True
                or parsed.get("status") == "unchanged"
                or parsed.get("content_returned") is False
                or parsed.get("file")
            ):
                return None
            parsed_name = parsed.get("name")
            arg_name = args.get("name")
            raw_name = (
                parsed_name.strip()
                if isinstance(parsed_name, str) and parsed_name.strip()
                else (arg_name.strip() if isinstance(arg_name, str) else "")
            )
        else:
            arg_name = args.get("name")
            raw_name = arg_name.strip() if isinstance(arg_name, str) else ""

        skill = _canonical_skill_name(raw_name)
        if not skill or _has_nudged_skill_view(sid, skill):
            return None

        state = _get_store().load()
        eligible = _collect_reused_pending(state, skill)
        if not eligible:
            return None
        if not _mark_nudged_skill_view(sid, skill):
            return None

        shown = eligible[-_MAX_NUDGE_ITEMS:]
        nudge = _format_sim_nudge(skill, shown, total=len(eligible))
        if parsed is not None:
            updated = dict(parsed)
            if isinstance(updated.get("content"), str):
                updated["content"] = f"{updated['content']}\n\n{nudge}" if updated["content"] else nudge
            else:
                updated["sim_nudge"] = nudge
            return json.dumps(updated, ensure_ascii=False)
        return f"{result}\n\n{nudge}"
    except Exception:
        logger.debug("sim-memory transform_tool_result failed", exc_info=True)
        return None


def _on_skill_lifecycle(
    action: str = "",
    skill_name: str = "",
    session_id: str = "",
    task_id: str = "",
    **_: Any,
) -> None:
    """Mark pending SIM attempts as exercised when a patched skill is loaded in a subsequent session.

    `/<skill>` and cron loads pass only `task_id` (which carries the session id there), so fall back
    to it. Loads without any identity, and curator maintenance passes, never count as reuse.
    """
    try:
        if action != "loaded" or not skill_name:
            return
        sid = (session_id or "").strip() or (task_id or "").strip()
        if not sid:
            return
        if _lookup_platform(sid, task_id if session_id else "") in _NON_REUSE_PLATFORMS:
            return
        _get_store().mark_skill_reused(_canonical_skill_name(skill_name), session_id=sid)
    except Exception:
        logger.debug("sim-memory on_skill_lifecycle failed", exc_info=True)


def _on_session_finalize(session_id: str = "", **_: Any) -> None:
    """Clean up per-session ephemeral caches only when the session truly finalizes (not per-turn)."""
    clean_sid = (session_id or "").strip()
    if not clean_sid:
        return
    with _state_lock:
        for key in [k for k in _model_cache if k[0] == clean_sid]:
            _model_cache.pop(key, None)
        for key in [k for k in _recent_explicit_records if k[0] == clean_sid]:
            _recent_explicit_records.pop(key, None)
        for key in [k for k in _nudged_skill_views if k[0] == clean_sid]:
            _nudged_skill_views.pop(key, None)


# --- Tool (`sim_memory`) -----------------------------------------------------

_SIM_TOOL_SCHEMA: dict[str, Any] = {
    "name": "sim_memory",
    "description": (
        "Read and update Self-Improvement Memory (SIM) for Hermes skills. "
        "Tracks recurring root causes, edit rationale, model provenance, predicted fixes, "
        "and observed outcomes across sessions and model switches. "
        "Loop-guard unlocks and manual overrides are human-only via `/sim`."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["read", "record", "verify", "status"],
                "description": (
                    "read: inspect SIM entries (filter by skill/problem_id/pending_only); "
                    "record: log a skill edit with root_cause (or problem_id), what, and predicted outcome BEFORE calling skill_manage; "
                    "verify: set observed outcome (fixed|partial|missed|regressed) on a pending attempt; fixed/partial "
                    "require reuse in a later session than the edit plus outcome_notes evidence; "
                    "status: aggregate counts and guarded skills."
                ),
            },
            "skill": {"type": "string", "description": "Skill name (for read/record/verify)."},
            "problem_id": {
                "type": "string",
                "description": "Existing P<n> ID from action='read' (e.g. P1); omit when opening a new problem with root_cause.",
            },
            "root_cause": {"type": "string", "description": "Root-cause hypothesis (for record when opening/matching a problem)."},
            "what": {"type": "string", "description": "Concise description of the edit and rationale (for record)."},
            "predicted": {"type": "string", "description": "Expected fix or symptom resolved by this edit (for record)."},
            "files": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Relative files touched inside the skill directory (optional, for record).",
            },
            "edit_action": {"type": "string", "description": "patch | edit | write_file | create | remove_file | delete (optional, for record)."},
            "attempt_idx": {"type": "integer", "description": "1-based attempt index on problem_id (optional, for verify)."},
            "observed": {
                "type": "string",
                "enum": ["fixed", "partial", "missed", "regressed"],
                "description": "Observed outcome after reusing the patched skill (for verify).",
            },
            "outcome_notes": {"type": "string", "description": "Concrete evidence for the observed outcome (for verify; required for fixed/partial)."},
            "pending_only": {"type": "boolean", "description": "Only return pending attempts (for read)."},
        },
        "required": ["action"],
    },
}


def _handle_sim_tool(args: Optional[dict[str, Any]], **kwargs: Any) -> str:
    safe_args = args if isinstance(args, dict) else {}
    store = _get_store()
    action = str(safe_args.get("action") or "").strip().lower()
    session_id = str(kwargs.get("session_id") or "")
    task_id = str(kwargs.get("task_id") or "")
    detected_model, detected_provider = _lookup_model(session_id, task_id)

    try:
        if action == "status":
            stats = store.summary(current_model=detected_model, **_guard_limits())
            return json.dumps({"success": True, "current_model": detected_model, **stats}, ensure_ascii=False)

        if action == "read":
            skill = _canonical_skill_name(str(safe_args.get("skill") or "")) or None
            entries = store.query(
                skill=skill,
                problem_id=safe_args.get("problem_id"),
                pending_only=bool(safe_args.get("pending_only", False)),
            )
            return json.dumps({"success": True, "count": len(entries), "problems": entries}, ensure_ascii=False)

        if action == "record":
            skill = _canonical_skill_name(str(safe_args.get("skill") or ""))
            res = store.record_attempt(
                skill=skill,
                what=str(safe_args.get("what") or ""),
                predicted=str(safe_args.get("predicted") or ""),
                root_cause=safe_args.get("root_cause"),
                problem_id=safe_args.get("problem_id"),
                action=str(safe_args.get("edit_action") or "patch"),
                files=safe_args.get("files") if isinstance(safe_args.get("files"), list) else None,
                model=detected_model,
                provider=detected_provider,
                session_id=session_id,
                auto_captured=False,
            )
            if not res.get("duplicate"):
                _mark_explicit_record(
                    session_id, res["attempt"]["skill"], res["problem_id"], res["attempt"]["idx"]
                )
            return json.dumps({"success": True, **res}, ensure_ascii=False)

        if action == "verify":
            skill = _canonical_skill_name(str(safe_args.get("skill") or "")) or None
            res = store.verify_attempt(
                problem_id=str(safe_args.get("problem_id") or ""),
                attempt_idx=safe_args.get("attempt_idx"),
                observed=str(safe_args.get("observed") or ""),
                outcome_notes=str(safe_args.get("outcome_notes") or ""),
                model=detected_model,
                provider=detected_provider,
                session_id=session_id,
                skill=skill,
                force=False,
                manual=False,
            )
            return json.dumps({"success": True, **res}, ensure_ascii=False)

        if action == "merge":
            return json.dumps(
                {"success": False, "error": "merge is human-only; ask the user to run `/sim merge <source> <target>`."},
                ensure_ascii=False,
            )

        return json.dumps({"success": False, "error": f"Unknown action: {action!r}"}, ensure_ascii=False)
    except Exception as exc:
        return json.dumps({"success": False, "error": str(exc)}, ensure_ascii=False)


# --- Slash Command (`/sim`) --------------------------------------------------

_HELP_TEXT = """Usage: /sim <subcommand>
  status                                    Show SIM summary and loop-guarded skills
  list [skill]                              List problems (optionally filtered by skill)
  pending                                   Show attempts awaiting observed outcome verification
  show <P-id>                               Show full attempt history for a problem
  verify <P-id> <idx> <status> [notes...]   Manually set observed outcome (fixed|partial|missed|regressed)
  merge <source-id> <target-id>             Merge duplicate problem into canonical ID
  unlock <skill>                            Clear loop-guard block for a skill (human-only)
"""


def _fmt_problem_brief(prob: Mapping[str, Any]) -> str:
    attempts = prob.get("attempts", [])
    last = attempts[-1] if attempts else {}
    obs = last.get("observed", "none")
    reused = " [reused]" if obs == "pending" and last.get("reused_after_patch") else ""
    skills = ",".join(prob.get("skills", []))
    return (
        f"  {prob['id']} [{skills}] ({len(attempts)} attempt(s), last={obs}{reused}, "
        f"model={last.get('model', '?')}): {prob.get('root_cause', '')}"
    )


def _handle_slash(raw_args: str, **kwargs: Any) -> str:
    argv = (raw_args or "").strip().split()
    store = _get_store()
    sub = argv[0].lower() if argv else "status"

    if sub in {"help", "-h", "--help"}:
        return _HELP_TEXT

    try:
        if sub == "status":
            stats = store.summary(**_guard_limits())
            lines = [
                f"[sim-memory] Problems: {stats['problems']} | Attempts: {stats['attempts']} "
                f"(fixed={stats['fixed']}, partial={stats['partial']}, failed={stats['failed']}, "
                f"pending={stats['pending']}, reused_pending={stats['reused_pending']})",
                f"  Store: {store.store_path}",
                f"  Models: {', '.join(stats['models']) or 'none'}",
            ]
            if stats["guarded"]:
                lines.append("  Loop-guarded:")
                for blk in stats["guarded"]:
                    lines.append(
                        f"    - {blk['skill']}: {blk['reason']} ({blk['count']}/{blk['limit']}, model={blk['model']})"
                    )
            return "\n".join(lines)

        if sub == "list":
            skill = _canonical_skill_name(argv[1]) if len(argv) > 1 else None
            entries = store.query(skill=skill)
            if not entries:
                return f"[sim-memory] No problems recorded{f' for {skill}' if skill else ''}."
            return "\n".join([f"[sim-memory] {len(entries)} problem(s):"] + [_fmt_problem_brief(p) for p in entries])

        if sub == "pending":
            entries = store.query(pending_only=True)
            if not entries:
                return "[sim-memory] No pending attempts."
            lines = ["[sim-memory] Pending attempts:"]
            for prob in entries:
                for att in prob["attempts"]:
                    tag = " [REUSED — READY TO VERIFY]" if att.get("reused_after_patch") else ""
                    lines.append(
                        f"  {prob['id']}#{att['idx']} ({att['skill']}, model={att['model']}){tag}: "
                        f"{att['what']} | predicted: {att['predicted']}"
                    )
            return "\n".join(lines)

        if sub == "show":
            if len(argv) < 2:
                return "Usage: /sim show <P-id>"
            entries = store.query(problem_id=argv[1], max_attempts=0)
            if not entries:
                return f"[sim-memory] Problem not found: {argv[1]}"
            prob = entries[0]
            lines = [
                f"{prob['id']}: {prob['root_cause']}",
                f"  Skills: {', '.join(prob.get('skills', []))} | Opened: {prob.get('opened_at')}",
            ]
            for att in prob.get("attempts", []):
                reused = " (reused)" if att.get("reused_after_patch") else ""
                auto = " [auto]" if att.get("auto_captured") else ""
                same_m = " [same-model-verify]" if att.get("same_model_verified") else ""
                prov = f"/{att['provider']}" if att.get("provider") else ""
                lines.append(
                    f"  #{att['idx']} [{att['ts']}] {att['skill']} ({att['action']}, model={att['model']}{prov}){auto}: "
                    f"observed={att['observed']}{reused}{same_m}"
                )
                lines.append(f"      what: {att['what']}")
                lines.append(f"      predicted: {att['predicted']}")
                if att.get("outcome_notes"):
                    lines.append(f"      outcome: {att['outcome_notes']}")
            return "\n".join(lines)

        if sub == "verify":
            if len(argv) < 4:
                return "Usage: /sim verify <P-id> <idx> <fixed|partial|missed|regressed> [notes...]"
            pid = argv[1]
            idx = int(argv[2])
            obs = argv[3].lower()
            if obs not in VALID_OBSERVED or obs == "pending":
                return f"Invalid status {obs!r}. Use one of: fixed, partial, missed, regressed."
            notes = " ".join(argv[4:]) if len(argv) > 4 else ""
            res = store.verify_attempt(
                problem_id=pid,
                attempt_idx=idx,
                observed=obs,
                outcome_notes=notes,
                manual=True,
            )
            return f"[sim-memory] Verified {res['problem_id']}#{res['attempt']['idx']} -> {obs}."

        if sub == "merge":
            if len(argv) < 3:
                return "Usage: /sim merge <source-id> <target-id>"
            res = store.merge_problems(argv[1], argv[2])
            return f"[sim-memory] Merged {res['merged']} -> {res['into']} ({res['total_attempts']} total attempts)."

        if sub == "unlock":
            if len(argv) < 2:
                return "Usage: /sim unlock <skill>"
            skill = _canonical_skill_name(argv[1])
            store.unlock_skill(skill, reason="slash /sim unlock")
            return f"[sim-memory] Unlocked loop guard for skill '{skill}'."

        return f"Unknown subcommand: {sub}\n\n{_HELP_TEXT}"
    except Exception as exc:
        return f"[sim-memory] Error: {exc}"


def register(ctx: Any) -> None:
    """Register SIM hooks, `sim_memory` tool, `/sim` command, and static prompt section."""
    global _get_config_fn
    _plugin_cfg.clear()
    _get_config_fn = getattr(ctx, "get_config", None)

    ctx.register_tool(
        name="sim_memory",
        toolset="skills",
        schema=_SIM_TOOL_SCHEMA,
        handler=_handle_sim_tool,
        description="Read, record, verify, and merge Self-Improvement Memory (SIM) entries for skills.",
    )
    ctx.register_command(
        "sim",
        handler=_handle_slash,
        description="Inspect and manage Self-Improvement Memory (SIM) for skills.",
        args_hint="[status|list|pending|show|verify|merge|unlock]",
    )
    ctx.register_system_prompt_section(
        "sim-memory",
        _STATIC_PROMPT_SECTION,
        position="after_memory",
        max_chars=1200,
    )
    ctx.register_hook("pre_api_request", _on_pre_api_request)
    ctx.register_hook("pre_tool_call", _on_pre_tool_call)
    ctx.register_hook("post_tool_call", _on_post_tool_call)
    ctx.register_hook("transform_tool_result", _on_transform_tool_result)
    ctx.register_hook("on_skill_lifecycle", _on_skill_lifecycle)
    ctx.register_hook("on_session_finalize", _on_session_finalize)
