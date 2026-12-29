"""Self-Improvement Memory (SIM) plugin for Hermes Agent.

Brings the SIM pattern from arXiv:2611.18856 into Hermes's skill evolution loop:
- `sim_memory` tool for reading, recording, verifying, and merging SIM entries.
- `/sim` slash command for inspecting history, verifying outcomes, and unlocking guards.
- `pre_tool_call` anti-loop guard on `skill_manage` mutations (blocks blind thrashing).
- `post_tool_call` auto-capture fallback so skill patches never go unrecorded.
- `on_skill_lifecycle` tracking to flag reused-after-patch attempts ready for verification.
- Model provenance tracking via `pre_llm_call`, `post_llm_call`, and `pre_background_review`.
- Frozen system prompt section reminding both the live agent and review forks to use SIM.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from typing import Any, Mapping, Optional

from .store import FAILURE_OUTCOMES, SimStore, VALID_OBSERVED

logger = logging.getLogger(__name__)

_DEFAULT_MAX_CONSECUTIVE_FAILURES = 3
_DEFAULT_MAX_PENDING_UNVERIFIED = 6
_RECORD_DEDUP_TTL_SECONDS = 120.0
_MAX_SESSION_CACHE = 256

_MUTATING_SKILL_ACTIONS = frozenset({"patch", "edit", "write_file", "create"})
_GUARDED_SKILL_ACTIONS = frozenset({"patch", "edit", "write_file"})

_state_lock = threading.Lock()
# session_id -> (model, provider)
_session_models: dict[str, tuple[str, str]] = {}
# thread_id -> (model, provider) for forks/subagents that omit session_id
_thread_models: dict[int, tuple[str, str]] = {}
# (session_id, skill) -> list of monotonic expiry timestamps (consumed 1-for-1 on post_tool_call)
_recent_explicit_records: dict[tuple[str, str], list[float]] = {}
# Active runtime config captured at register(ctx)
_plugin_cfg: dict[str, Any] = {}


def _get_store() -> SimStore:
    base_dir = _plugin_cfg.get("base_dir")
    return SimStore(base_dir=base_dir)


def _int_cfg(key: str, default: int) -> int:
    val = _plugin_cfg.get(key, default)
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


def _remember_session_model(session_id: str, model: Optional[str], provider: Optional[str] = None) -> None:
    if not model:
        return
    entry = (str(model), str(provider or ""))
    tid = threading.get_ident()
    with _state_lock:
        if len(_thread_models) >= _MAX_SESSION_CACHE and tid not in _thread_models:
            _thread_models.pop(next(iter(_thread_models)), None)
        _thread_models[tid] = entry
        if session_id:
            if len(_session_models) >= _MAX_SESSION_CACHE and session_id not in _session_models:
                _session_models.pop(next(iter(_session_models)), None)
            _session_models[session_id] = entry


def _lookup_session_model(session_id: str) -> tuple[str, str]:
    """Return exact (model, provider) for this session or thread; never guess from another session."""
    tid = threading.get_ident()
    with _state_lock:
        if session_id and session_id in _session_models:
            return _session_models[session_id]
        if tid in _thread_models:
            return _thread_models[tid]
    return ("unknown", "")


def _mark_explicit_record(session_id: str, skill: str) -> None:
    expires = time.monotonic() + _RECORD_DEDUP_TTL_SECONDS
    with _state_lock:
        bucket = _recent_explicit_records.setdefault((session_id or "", skill), [])
        bucket.append(expires)


def _consume_explicit_record(session_id: str, skill: str) -> bool:
    """Consume one pending explicit record token (1-for-1 with the next skill_manage op)."""
    now = time.monotonic()
    with _state_lock:
        for key in ((session_id or "", skill), ("", skill)):
            bucket = _recent_explicit_records.get(key)
            if not bucket:
                continue
            live = [exp for exp in bucket if exp >= now]
            if live:
                live.pop(0)
                if live:
                    _recent_explicit_records[key] = live
                else:
                    _recent_explicit_records.pop(key, None)
                return True
            _recent_explicit_records.pop(key, None)
    return False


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
        old_s = str(raw.get("old_string") or "").strip().replace("\n", " ")[:80]
        new_s = str(raw.get("new_string") or "").strip().replace("\n", " ")[:80]
        if old_s or new_s:
            return f"Auto-captured patch on {file_path}: '{old_s}' -> '{new_s}'", files
    elif action == "write_file":
        return f"Auto-captured write_file on {file_path}", files
    elif action == "edit":
        return f"Auto-captured full edit of {file_path}", files
    elif action == "create":
        return f"Auto-captured skill creation ({file_path})", files
    return f"Auto-captured {action} on {file_path}", files


# --- Hooks -------------------------------------------------------------------

def _on_pre_llm_call(session_id: str = "", model: Optional[str] = None,
                     provider: Optional[str] = None, **_: Any) -> None:
    try:
        _remember_session_model(session_id, model, provider)
    except Exception:
        logger.debug("sim-memory pre_llm_call failed", exc_info=True)


def _on_post_llm_call(session_id: str = "", model: Optional[str] = None,
                      provider: Optional[str] = None, **_: Any) -> None:
    try:
        _remember_session_model(session_id, model, provider)
    except Exception:
        logger.debug("sim-memory post_llm_call failed", exc_info=True)


def _on_pre_background_review(
    session_id: str = "",
    model: Optional[str] = None,
    provider: Optional[str] = None,
    parent_model: Optional[str] = None,
    parent_provider: Optional[str] = None,
    **_: Any,
) -> None:
    try:
        _remember_session_model(session_id, model or parent_model, provider or parent_provider)
    except Exception:
        logger.debug("sim-memory pre_background_review failed", exc_info=True)


def _on_pre_tool_call(
    tool_name: str = "",
    args: Optional[dict[str, Any]] = None,
    session_id: str = "",
    **_: Any,
) -> Optional[dict[str, str]]:
    """Anti-loop gate before `skill_manage` mutations (fail-open on internal errors)."""
    if tool_name != "skill_manage":
        return None
    try:
        ops = _extract_skill_ops(args)
        if not ops:
            return None
        store = _get_store()
        max_fail = _int_cfg("max_consecutive_failures", _DEFAULT_MAX_CONSECUTIVE_FAILURES)
        max_pend = _int_cfg("max_pending_unverified", _DEFAULT_MAX_PENDING_UNVERIFIED)
        for op in ops:
            if op["action"] not in _GUARDED_SKILL_ACTIONS:
                continue
            skill = _canonical_skill_name(op["name"])
            if not skill:
                continue
            blk = store.check_churn_guard(
                skill,
                max_consecutive_failures=max_fail,
                max_pending_unverified=max_pend,
            )
            if blk is None:
                continue
            if blk["reason"] == "consecutive_failures":
                return {
                    "action": "block",
                    "message": (
                        f"SIM loop guard blocked {op['action']} on skill '{skill}': "
                        f"problem {blk['problem_id']} ({blk['root_cause']!r}) already has "
                        f"{blk['count']} consecutive failed/regressed attempts (limit {blk['limit']}). "
                        f"Call sim_memory(action='read', skill='{skill}') to review prior failures, "
                        f"change strategy, or ask the user to run `/sim unlock {skill}`."
                    ),
                }
            return {
                "action": "block",
                "message": (
                    f"SIM loop guard blocked {op['action']} on skill '{skill}': "
                    f"{blk['count']} consecutive unverified pending patches (limit {blk['limit']}). "
                    f"Verify earlier attempts with sim_memory(action='verify', ...) or ask the user "
                    f"to run `/sim unlock {skill}` before patching again."
                ),
            }
    except Exception:
        logger.debug("sim-memory pre_tool_call guard error (fail-open)", exc_info=True)
    return None


def _on_post_tool_call(
    tool_name: str = "",
    args: Optional[dict[str, Any]] = None,
    result: Any = None,
    status: str = "",
    session_id: str = "",
    model: Optional[str] = None,
    provider: Optional[str] = None,
    **_: Any,
) -> None:
    """Auto-capture skill_manage edits that bypassed explicit `sim_memory(action='record')`."""
    if tool_name != "skill_manage":
        return
    try:
        if status and str(status).lower() in {"error", "blocked", "cancelled", "denied"}:
            return
        if isinstance(result, str) and '"success": false' in result.lower():
            return
        ops = _extract_skill_ops(args)
        if not ops:
            return
        store = _get_store()
        if model:
            resolved_model, resolved_provider = str(model), str(provider or "")
        else:
            resolved_model, resolved_provider = _lookup_session_model(session_id)
        for op in ops:
            if op["action"] not in _MUTATING_SKILL_ACTIONS:
                continue
            skill = _canonical_skill_name(op["name"])
            if not skill or _consume_explicit_record(session_id, skill):
                continue
            what, files = _summarize_op(op)
            store.record_attempt(
                skill=skill,
                root_cause=f"Unclassified maintenance on {skill}",
                what=what,
                files=files,
                predicted="Unspecified (auto-captured; verify on next skill reuse)",
                action=op["action"],
                model=resolved_model,
                provider=resolved_provider,
                session_id=session_id,
                auto_captured=True,
            )
    except Exception:
        logger.debug("sim-memory post_tool_call auto-capture failed", exc_info=True)


def _on_skill_lifecycle(
    action: str = "",
    skill_name: str = "",
    reuse_after_patch: Optional[bool] = None,
    session_id: str = "",
    **_: Any,
) -> None:
    """Mark pending SIM attempts as exercised when a patched skill is loaded again."""
    try:
        if action == "loaded" and reuse_after_patch and skill_name:
            _get_store().mark_skill_reused(_canonical_skill_name(skill_name), session_id=session_id)
    except Exception:
        logger.debug("sim-memory on_skill_lifecycle failed", exc_info=True)


def _on_session_end(session_id: str = "", **_: Any) -> None:
    tid = threading.get_ident()
    with _state_lock:
        _thread_models.pop(tid, None)
        if session_id:
            _session_models.pop(session_id, None)
            for key in [k for k in _recent_explicit_records if k[0] == session_id]:
                _recent_explicit_records.pop(key, None)


# --- Tool (`sim_memory`) -----------------------------------------------------

_SIM_TOOL_SCHEMA: dict[str, Any] = {
    "name": "sim_memory",
    "description": (
        "Read and update Self-Improvement Memory (SIM) for Hermes skills. "
        "Tracks recurring root causes, edit rationale, model provenance, predicted fixes, "
        "and observed outcomes across sessions and model switches."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["read", "record", "verify", "merge", "status", "unlock"],
                "description": (
                    "read: inspect SIM entries (filter by skill/problem_id/pending_only); "
                    "record: log a skill edit with root_cause (or problem_id), what, and predicted outcome; "
                    "verify: set observed outcome (fixed|partial|missed|regressed) on a pending attempt; "
                    "merge: merge duplicate problem source_id into target_id; "
                    "status: aggregate counts and guarded skills; "
                    "unlock: clear a loop-guard block for a skill."
                ),
            },
            "skill": {"type": "string", "description": "Skill name (for read/record/unlock)."},
            "problem_id": {"type": "string", "description": "Existing problem ID such as P1 (for read/record/verify)."},
            "root_cause": {"type": "string", "description": "Root-cause hypothesis (for record when opening/matching a problem)."},
            "what": {"type": "string", "description": "Concise description of the edit and rationale (for record)."},
            "predicted": {"type": "string", "description": "Expected fix or symptom resolved by this edit (for record)."},
            "files": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Relative files touched inside the skill directory (optional, for record).",
            },
            "edit_action": {"type": "string", "description": "patch | edit | write_file | create (optional, for record)."},
            "attempt_idx": {"type": "integer", "description": "1-based attempt index on problem_id (optional, for verify)."},
            "observed": {
                "type": "string",
                "enum": ["fixed", "partial", "missed", "regressed"],
                "description": "Observed outcome after reusing the patched skill (for verify).",
            },
            "outcome_notes": {"type": "string", "description": "Short evidence explaining the observed outcome (for verify)."},
            "source_id": {"type": "string", "description": "Duplicate problem ID to merge from (for merge)."},
            "target_id": {"type": "string", "description": "Canonical problem ID to merge into (for merge)."},
            "pending_only": {"type": "boolean", "description": "Only return pending attempts (for read)."},
            "model": {"type": "string", "description": "Override model name (auto-detected if omitted)."},
            "force": {"type": "boolean", "description": "Allow same-session verification without reuse (for verify)."},
            "reason": {"type": "string", "description": "Reason for unlocking a guarded skill (for unlock)."},
        },
        "required": ["action"],
    },
}


def _handle_sim_tool(args: dict[str, Any], **kwargs: Any) -> str:
    store = _get_store()
    action = str((args or {}).get("action") or "").strip().lower()
    session_id = str(kwargs.get("session_id") or args.get("session_id") or "")
    detected_model, detected_provider = _lookup_session_model(session_id)
    model = str(args.get("model") or detected_model or "unknown")

    try:
        if action == "status":
            stats = store.summary()
            max_fail = _int_cfg("max_consecutive_failures", _DEFAULT_MAX_CONSECUTIVE_FAILURES)
            max_pend = _int_cfg("max_pending_unverified", _DEFAULT_MAX_PENDING_UNVERIFIED)
            guarded = [
                blk
                for sk in stats["skills"]
                if (blk := store.check_churn_guard(sk, max_consecutive_failures=max_fail, max_pending_unverified=max_pend))
            ]
            return json.dumps({"success": True, **stats, "guarded": guarded}, ensure_ascii=False)

        if action == "read":
            skill = _canonical_skill_name(str(args.get("skill") or "")) or None
            entries = store.query(
                skill=skill,
                problem_id=args.get("problem_id"),
                pending_only=bool(args.get("pending_only", False)),
            )
            return json.dumps({"success": True, "count": len(entries), "problems": entries}, ensure_ascii=False)

        if action == "record":
            skill = _canonical_skill_name(str(args.get("skill") or ""))
            res = store.record_attempt(
                skill=skill,
                what=str(args.get("what") or ""),
                predicted=str(args.get("predicted") or ""),
                root_cause=args.get("root_cause"),
                problem_id=args.get("problem_id"),
                action=str(args.get("edit_action") or "patch"),
                files=args.get("files") if isinstance(args.get("files"), list) else None,
                model=model,
                provider=detected_provider,
                session_id=session_id,
                auto_captured=False,
            )
            _mark_explicit_record(session_id, skill)
            return json.dumps({"success": True, **res}, ensure_ascii=False)

        if action == "verify":
            res = store.verify_attempt(
                problem_id=str(args.get("problem_id") or ""),
                attempt_idx=args.get("attempt_idx"),
                observed=str(args.get("observed") or ""),
                outcome_notes=str(args.get("outcome_notes") or ""),
                model=model,
                session_id=session_id,
                force=bool(args.get("force", False)),
            )
            return json.dumps({"success": True, **res}, ensure_ascii=False)

        if action == "merge":
            res = store.merge_problems(
                source_id=str(args.get("source_id") or ""),
                target_id=str(args.get("target_id") or ""),
            )
            return json.dumps({"success": True, **res}, ensure_ascii=False)

        if action == "unlock":
            skill = _canonical_skill_name(str(args.get("skill") or ""))
            res = store.unlock_skill(skill, reason=str(args.get("reason") or "tool unlock"))
            return json.dumps({"success": True, **res}, ensure_ascii=False)

        return json.dumps({"success": False, "error": f"Unknown action: {action!r}"}, ensure_ascii=False)
    except Exception as exc:
        return json.dumps({"success": False, "error": str(exc)}, ensure_ascii=False)


# --- Slash Command (`/sim`) --------------------------------------------------

_HELP_TEXT = """Usage: /sim <subcommand>
  status                                    Show SIM summary and loop-guarded skills
  list [skill]                              List problems (optionally filtered by skill)
  pending                                   Show attempts awaiting observed outcome verification
  show <P-id>                               Show full attempt history for a problem
  verify <P-id> <idx> <status> [notes...]   Set observed outcome (fixed|partial|missed|regressed)
  merge <source-id> <target-id>             Merge duplicate problem into canonical ID
  unlock <skill>                            Clear loop-guard block for a skill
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
            stats = store.summary()
            max_fail = _int_cfg("max_consecutive_failures", _DEFAULT_MAX_CONSECUTIVE_FAILURES)
            max_pend = _int_cfg("max_pending_unverified", _DEFAULT_MAX_PENDING_UNVERIFIED)
            lines = [
                f"[sim-memory] Problems: {stats['problems']} | Attempts: {stats['attempts']} "
                f"(fixed={stats['fixed']}, failed={stats['failed']}, pending={stats['pending']}, "
                f"reused_pending={stats['reused_pending']})",
                f"  Store: {store.store_path}",
                f"  Models: {', '.join(stats['models']) or 'none'}",
            ]
            guarded = [
                blk
                for sk in stats["skills"]
                if (blk := store.check_churn_guard(sk, max_consecutive_failures=max_fail, max_pending_unverified=max_pend))
            ]
            if guarded:
                lines.append("  Loop-guarded:")
                for blk in guarded:
                    lines.append(f"    - {blk['skill']}: {blk['reason']} ({blk['count']}/{blk['limit']})")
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
            entries = store.query(problem_id=argv[1])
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
                lines.append(
                    f"  #{att['idx']} [{att['ts']}] {att['skill']} ({att['action']}, model={att['model']}){auto}: "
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
            res = store.verify_attempt(problem_id=pid, attempt_idx=idx, observed=obs, outcome_notes=notes, model="manual")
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


def _render_prompt_section(_session_info: Mapping[str, Any]) -> str:
    try:
        return _get_store().format_prompt_section(
            max_consecutive_failures=_int_cfg("max_consecutive_failures", _DEFAULT_MAX_CONSECUTIVE_FAILURES),
            max_pending_unverified=_int_cfg("max_pending_unverified", _DEFAULT_MAX_PENDING_UNVERIFIED),
        )
    except Exception:
        logger.debug("sim-memory system prompt section render failed", exc_info=True)
        return ""


def register(ctx: Any) -> None:
    """Register SIM hooks, `sim_memory` tool, `/sim` command, and prompt section."""
    _plugin_cfg.clear()
    for key, default in (
        ("max_consecutive_failures", _DEFAULT_MAX_CONSECUTIVE_FAILURES),
        ("max_pending_unverified", _DEFAULT_MAX_PENDING_UNVERIFIED),
    ):
        try:
            _plugin_cfg[key] = ctx.get_config(key, default)
        except Exception:
            _plugin_cfg[key] = default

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
        _render_prompt_section,
        position="after_memory",
        max_chars=2500,
    )
    ctx.register_hook("pre_llm_call", _on_pre_llm_call)
    ctx.register_hook("post_llm_call", _on_post_llm_call)
    ctx.register_hook("pre_background_review", _on_pre_background_review)
    ctx.register_hook("pre_tool_call", _on_pre_tool_call)
    ctx.register_hook("post_tool_call", _on_post_tool_call)
    ctx.register_hook("on_skill_lifecycle", _on_skill_lifecycle)
    ctx.register_hook("on_session_end", _on_session_end)
