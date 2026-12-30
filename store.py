"""Persistent Self-Improvement Memory (SIM) store for Hermes skills.

Implements the structured SIM record format inspired by arXiv:2611.18856
("Self-Improvement Memory Enables Continual Recursive Self-Improvement"):
edits are grouped by recurring root-cause hypothesis, storing rationale,
touched files, model/provider provenance, pre-evaluation predictions, and
observed outcomes. Duplicate root causes merge deterministically while
preserving attempt history, merged root causes, and ID aliases.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import re
import tempfile
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Optional

try:
    import fcntl as _fcntl
except ImportError:  # Windows fallback
    _fcntl = None

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1
PLUGIN_DATA_NAME = "sim-memory"
STORE_FILENAME = "sim.json"

VALID_OBSERVED = frozenset({"pending", "fixed", "partial", "missed", "regressed"})
FAILURE_OUTCOMES = frozenset({"missed", "regressed"})
SUCCESS_OUTCOMES = frozenset({"fixed", "partial"})

_WHITESPACE_RE = re.compile(r"\s+")
_PID_NUM_RE = re.compile(r"^P(\d+)$", re.IGNORECASE)

# Per-path in-process locks so unrelated profiles do not serialize each other.
_LOCKS_GUARD = threading.Lock()
_PATH_LOCKS: dict[str, threading.RLock] = {}


def _lock_for_path(path: Path) -> threading.RLock:
    key = str(path.resolve())
    with _LOCKS_GUARD:
        lock = _PATH_LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _PATH_LOCKS[key] = lock
        return lock


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def normalize_root_cause(text: str) -> str:
    """Normalize root-cause text for deterministic exact-match merging."""
    cleaned = _WHITESPACE_RE.sub(" ", (text or "").strip()).rstrip(".").lower()
    return cleaned


def _pid_sort_key(pid: str) -> tuple[int, str]:
    """Sort ``P<n>`` ids numerically; anything else sorts after them alphabetically."""
    m = _PID_NUM_RE.match(str(pid or ""))
    return (int(m.group(1)), "") if m else (10**9, str(pid or ""))


def _attempt_order_key(att: dict[str, Any]) -> tuple[str, int]:
    """Chronological ordering key for attempts (timestamp, then index as a tie-breaker)."""
    try:
        idx = int(att.get("idx", 0))
    except (TypeError, ValueError):
        idx = 0
    return (str(att.get("ts") or ""), idx)


def default_skill_failure_limit(max_consecutive_failures: int) -> int:
    """Default per-skill backstop: a little looser than the per-problem limit (0 disables both)."""
    if max_consecutive_failures <= 0:
        return 0
    return max(max_consecutive_failures + 2, 5)


def _failure_buckets(attempts: list[dict[str, Any]]) -> dict[str, int]:
    """Count failed/regressed attempts per authoring model since the most recent `fixed`.

    *attempts* must be in chronological order. A `fixed` outcome from ANY model ends the streak
    for every model (the problem was solved). `partial` and `pending` are neutral. Attempts with
    unknown provenance form their own ``"unknown"`` bucket instead of matching every model.
    """
    buckets: dict[str, int] = {}
    for att in reversed(attempts):
        obs = att.get("observed")
        if obs == "fixed":
            break
        if obs in FAILURE_OUTCOMES:
            model = (att.get("model") or "").strip() or "unknown"
            buckets[model] = buckets.get(model, 0) + 1
    return buckets


def _blocked_bucket(buckets: dict[str, int], current_model: str, limit: int) -> Optional[tuple[str, int]]:
    """Return ``(model, count)`` when the relevant bucket reaches *limit*.

    A known current model is judged only by its own bucket (a different model may retry: CRSI).
    An unknown current model is judged by the worst bucket, so missing provenance never bypasses
    the guard, while unrelated models' single failures are never summed together.
    """
    if limit <= 0 or not buckets:
        return None
    cur = (current_model or "").strip()
    if cur and cur != "unknown":
        count = buckets.get(cur, 0)
        return (cur, count) if count >= limit else None
    model, count = max(buckets.items(), key=lambda kv: (kv[1], kv[0]))
    return (model, count) if count >= limit else None


def resolve_data_dir(base_dir: Optional[Path] = None) -> Path:
    """Resolve `<hermes_home>/plugin-data/sim-memory/` dynamically per active profile.

    Only falls back on `ImportError` (standalone/unit tests). Intentional
    `FileNotFoundError` from `plugin_storage.plugin_data_dir` (deleted/renamed
    named profile) is propagated so deleted profiles are never resurrected or
    redirected into the default home.
    """
    if base_dir is not None:
        base_dir.mkdir(parents=True, exist_ok=True)
        return base_dir
    try:
        from plugins.plugin_storage import plugin_data_dir
    except ImportError:
        hermes_home = Path(os.environ.get("HERMES_HOME") or (Path.home() / ".hermes"))
        target = hermes_home / "plugin-data" / PLUGIN_DATA_NAME
        target.mkdir(parents=True, exist_ok=True)
        return target
    return plugin_data_dir(PLUGIN_DATA_NAME)


def _empty_state() -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "next_id": 1,
        "aliases": {},
        "unlocked_skills": {},
        "problems": [],
    }


def _compute_next_id(state: dict[str, Any]) -> int:
    highest = 0
    for prob in state.get("problems", []):
        m = _PID_NUM_RE.match(str(prob.get("id", "")))
        if m:
            highest = max(highest, int(m.group(1)))
    for k, v in (state.get("aliases") or {}).items():
        for candidate in (k, v):
            m = _PID_NUM_RE.match(str(candidate))
            if m:
                highest = max(highest, int(m.group(1)))
    cur = state.get("next_id")
    if type(cur) is int and cur > highest:
        return cur
    return highest + 1


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    fd, tmp_name = tempfile.mkstemp(prefix=".sim-", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=2)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except Exception:
        with contextlib.suppress(OSError):
            os.unlink(tmp_name)
        raise


class SimStore:
    """Thread-safe, file-locked SIM JSON store."""

    def __init__(self, base_dir: Optional[Path] = None) -> None:
        self._base_dir = Path(base_dir) if base_dir is not None else None

    @property
    def data_dir(self) -> Path:
        return resolve_data_dir(self._base_dir)

    @property
    def store_path(self) -> Path:
        return self.data_dir / STORE_FILENAME

    @property
    def lock_path(self) -> Path:
        return self.data_dir / ".sim.lock"

    @contextlib.contextmanager
    def _locked(self) -> Iterator[None]:
        lp = self.lock_path
        proc_lock = _lock_for_path(lp)
        with proc_lock:
            with open(lp, "a+", encoding="utf-8") as lock_fh:
                if _fcntl is not None:
                    _fcntl.flock(lock_fh.fileno(), _fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    if _fcntl is not None:
                        _fcntl.flock(lock_fh.fileno(), _fcntl.LOCK_UN)

    def _quarantine_corrupt(self, path: Path, reason: str) -> None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        backup = path.with_name(f"{path.name}.corrupt-{stamp}")
        try:
            os.replace(path, backup)
            logger.warning("sim-memory: quarantined corrupt %s -> %s (%s)", path, backup, reason)
        except OSError as exc:
            logger.warning("sim-memory: failed to quarantine corrupt %s (%s): %s", path, reason, exc)

    def _read_unlocked(self, *, quarantine_on_corrupt: bool = False) -> dict[str, Any]:
        path = self.store_path
        if not path.exists():
            return _empty_state()
        try:
            raw = json.loads(path.read_text(encoding="utf-8-sig"))
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            if quarantine_on_corrupt:
                self._quarantine_corrupt(path, str(exc))
            else:
                logger.warning("sim-memory: unreadable %s (%s)", path, exc)
            return _empty_state()
        except OSError as exc:
            # Never silently wipe on transient OS errors (permissions/IO).
            raise OSError(f"sim-memory: cannot read {path}: {exc}") from exc

        if not isinstance(raw, dict):
            if quarantine_on_corrupt:
                self._quarantine_corrupt(path, f"root type {type(raw).__name__}")
            return _empty_state()

        state = _empty_state()
        state.update(raw)
        if not isinstance(state.get("problems"), list):
            state["problems"] = []
        if not isinstance(state.get("aliases"), dict):
            state["aliases"] = {}
        if not isinstance(state.get("unlocked_skills"), dict):
            state["unlocked_skills"] = {}
        state["next_id"] = _compute_next_id(state)
        return state

    def load(self) -> dict[str, Any]:
        """Lock-free snapshot read.

        Writers always publish via temp file + fsync + ``os.replace`` (see ``_atomic_write_json``),
        so a reader never observes a torn file. Skipping the lock keeps fail-closed hooks such as
        ``pre_tool_call`` from waiting on a writer's fsync. Mutators re-read under the lock.
        """
        return self._read_unlocked(quarantine_on_corrupt=False)

    def _resolve_problem_id(self, state: dict[str, Any], problem_id: str) -> str:
        pid = (problem_id or "").strip().upper()
        seen: set[str] = set()
        aliases = state.get("aliases", {})
        while pid in aliases and pid not in seen:
            seen.add(pid)
            pid = str(aliases[pid]).upper()
        return pid

    def _find_problem(self, state: dict[str, Any], problem_id: str) -> Optional[dict[str, Any]]:
        resolved = self._resolve_problem_id(state, problem_id)
        for prob in state["problems"]:
            if str(prob.get("id", "")).upper() == resolved:
                return prob
        return None

    def _find_by_root_cause(
        self, state: dict[str, Any], root_cause: str, *, skill: Optional[str] = None
    ) -> Optional[dict[str, Any]]:
        norm = normalize_root_cause(root_cause)
        if not norm:
            return None
        for prob in state["problems"]:
            if skill and skill not in prob.get("skills", []):
                continue
            candidates = [prob.get("root_cause", "")] + list(prob.get("merged_root_causes", []))
            if any(normalize_root_cause(c) == norm for c in candidates):
                return prob
        return None

    def record_attempt(
        self,
        *,
        skill: str = "",
        what: str,
        predicted: str,
        root_cause: Optional[str] = None,
        problem_id: Optional[str] = None,
        action: str = "patch",
        files: Optional[list[str]] = None,
        model: str = "unknown",
        provider: str = "",
        session_id: str = "",
        auto_captured: bool = False,
    ) -> dict[str, Any]:
        """Append a new edit attempt under an existing or newly created problem entry.

        Tolerates common agent mistakes: a label-style `problem_id` (e.g. ``P-growbar-labels``)
        instead of a real ``P<n>`` id, and an omitted `skill` when the resolved problem belongs
        to a single skill. A missing `problem_id` with a `root_cause` matches an existing problem
        or opens a new one and reports which happened in ``warning``; without a `root_cause`, the
        error lists real problem IDs.
        """
        clean_skill = (skill or "").strip()
        clean_what = (what or "").strip()
        if not clean_what:
            raise ValueError("what (edit description and rationale) is required")
        clean_predicted = (predicted or "").strip() or "unspecified"
        warning: Optional[str] = None

        with self._locked():
            state = self._read_unlocked(quarantine_on_corrupt=True)
            prob: Optional[dict[str, Any]] = None
            requested_pid = (problem_id or "").strip()
            missing_pid = False
            if requested_pid:
                prob = self._find_problem(state, requested_pid)
                if prob is None:
                    if not (root_cause or "").strip():
                        known = sorted(
                            {p["id"] for p in state["problems"] if clean_skill and clean_skill in (p.get("skills") or [])}
                            or {p["id"] for p in state["problems"]},
                            key=_pid_sort_key,
                        )
                        ids_hint = f" Known ids: {', '.join(known[:20])}." if known else ""
                        raise ValueError(
                            f"Unknown problem_id: {requested_pid}. Ids look like P1, P2, ... (see action='read')."
                            f"{ids_hint} Pass root_cause instead of problem_id to open a new problem."
                        )
                    missing_pid = True
            if prob is not None and not clean_skill:
                skills = list(dict.fromkeys(str(s).strip() for s in (prob.get("skills") or []) if str(s).strip()))
                if len(skills) == 1:
                    clean_skill = skills[0]
                elif len(skills) > 1:
                    raise ValueError(
                        f"skill is required for multi-skill problem {prob['id']} (skills: {', '.join(skills)})"
                    )
            if not clean_skill:
                raise ValueError(
                    "skill is required (the canonical skill name, e.g. 'html-data-report')"
                )
            if prob is None and root_cause:
                prob = self._find_by_root_cause(state, root_cause, skill=clean_skill)
            if prob is None:
                clean_rc = (root_cause or "").strip()
                if not clean_rc:
                    raise ValueError("Either problem_id or root_cause is required")
                pid = f"P{state['next_id']}"
                state["next_id"] += 1
                prob = {
                    "id": pid,
                    "root_cause": clean_rc,
                    "merged_root_causes": [],
                    "skills": [clean_skill],
                    "opened_at": _now_iso(),
                    "attempts": [],
                }
                state["problems"].append(prob)
                if missing_pid:
                    warning = f"problem_id {requested_pid!r} not found; opened new problem {pid} instead"
            elif missing_pid:
                warning = f"problem_id {requested_pid!r} not found; matched existing problem {prob['id']} by root_cause"

            attempts = prob.setdefault("attempts", [])
            clean_sid = (session_id or "").strip()
            if not auto_captured and clean_sid and attempts:
                prev = attempts[-1]
                new_rc = normalize_root_cause(root_cause or prob.get("root_cause") or "")
                prob_rcs = {
                    normalize_root_cause(c)
                    for c in [prob.get("root_cause", "")] + list(prob.get("merged_root_causes", []))
                    if c
                }
                if (
                    prev.get("observed") == "pending"
                    and not prev.get("auto_captured")
                    and (prev.get("session_id") or "").strip() == clean_sid
                    and (prev.get("skill") or "") == clean_skill
                    and (prev.get("what") or "").strip() == clean_what
                    and (not new_rc or new_rc in prob_rcs)
                ):
                    # Same pending record re-sent in the same session (models sometimes emit the
                    # identical tool_call twice in one turn): return it instead of double-counting.
                    dup_result: dict[str, Any] = {
                        "problem_id": prob["id"],
                        "root_cause": prob["root_cause"],
                        "attempt": prev,
                        "duplicate": True,
                    }
                    if warning:
                        dup_result["warning"] = warning
                    return dup_result

            if clean_skill not in prob.setdefault("skills", []):
                prob["skills"].append(clean_skill)
            next_idx = max((int(a.get("idx", 0)) for a in attempts), default=0) + 1
            attempt = {
                "idx": next_idx,
                "ts": _now_iso(),
                "skill": clean_skill,
                "action": (action or "patch").strip(),
                "model": (model or "unknown").strip(),
                "provider": (provider or "").strip(),
                "session_id": (session_id or "").strip(),
                "what": clean_what,
                "files": [str(f) for f in (files or []) if f],
                "predicted": clean_predicted,
                "observed": "pending",
                "outcome_notes": "",
                "reused_after_patch": False,
                "verified_at": None,
                "verified_model": None,
                "verified_provider": None,
                "verified_session_id": None,
                "same_model_verified": None,
                "auto_captured": bool(auto_captured),
            }
            attempts.append(attempt)
            _atomic_write_json(self.store_path, state)
            result = {"problem_id": prob["id"], "root_cause": prob["root_cause"], "attempt": attempt}
            if warning:
                result["warning"] = warning
            return result

    def verify_attempt(
        self,
        *,
        problem_id: str,
        attempt_idx: Optional[int] = None,
        observed: str,
        outcome_notes: str = "",
        model: str = "unknown",
        provider: str = "",
        session_id: str = "",
        skill: Optional[str] = None,
        force: bool = False,
        manual: bool = False,
    ) -> dict[str, Any]:
        """Record observed outcome for a specific (or latest pending) attempt."""
        obs = (observed or "").strip().lower()
        if obs not in VALID_OBSERVED or obs == "pending":
            raise ValueError(f"observed must be one of {sorted(VALID_OBSERVED - {'pending'})}, got {observed!r}")

        with self._locked():
            state = self._read_unlocked(quarantine_on_corrupt=True)
            clean_skill = (skill or "").strip()
            prob = self._find_problem(state, problem_id)
            if prob is None:
                known = sorted(
                    {p["id"] for p in state["problems"] if clean_skill and clean_skill in (p.get("skills") or [])}
                    or {p["id"] for p in state["problems"]},
                    key=_pid_sort_key,
                )
                ids_hint = f" Known ids: {', '.join(known[:20])}." if known else ""
                raise ValueError(
                    f"Unknown problem_id: {problem_id}. Ids look like P1, P2, ... (see action='read').{ids_hint}"
                )
            attempts = prob.get("attempts", [])
            if not attempts:
                raise ValueError(f"Problem {prob['id']} has no attempts")

            target: Optional[dict[str, Any]] = None
            if attempt_idx is not None:
                try:
                    wanted_idx = int(attempt_idx)
                except (TypeError, ValueError):
                    raise ValueError(f"attempt_idx must be an integer, got {attempt_idx!r}") from None
                for att in attempts:
                    if att.get("idx") == wanted_idx:
                        target = att
                        break
                if target is None:
                    raise ValueError(f"Attempt #{attempt_idx} not found on {prob['id']}")
            else:
                pending = [
                    att
                    for att in attempts
                    if att.get("observed") == "pending" and (not clean_skill or att.get("skill") == clean_skill)
                ]
                if pending:
                    target = max(pending, key=_attempt_order_key)
                if target is None:
                    raise ValueError(
                        f"No pending attempt found on {prob['id']}"
                        f"{f' for skill {clean_skill!r}' if clean_skill else ''}; "
                        f"pass attempt_idx explicitly to update an already-verified attempt."
                    )

            clean_model = "manual" if manual else (model or "unknown").strip()
            clean_provider = "" if manual else (provider or "").strip()
            clean_sid = (session_id or "").strip()

            if not force and not manual:
                ref = f"{prob['id']}#{target['idx']}"
                human_hint = f"ask the user to run `/sim verify {prob['id']} {target['idx']} {obs} <notes>`"
                # Agents may only close open attempts; rewriting a recorded verdict is human-only.
                if target.get("observed") != "pending":
                    raise ValueError(
                        f"{ref} is already '{target.get('observed')}'; only pending attempts can be verified "
                        f"by the agent. To change a recorded outcome, {human_hint}."
                    )
                if obs in SUCCESS_OUTCOMES:
                    if not clean_sid:
                        raise ValueError(
                            f"Cannot mark {ref} as '{obs}' without a session identity; {human_hint}."
                        )
                    # Require independent cross-session reuse before marking an edit as fixed/partial.
                    # Background-review forks share the parent's session_id (agent/background_review.py),
                    # so verifying from the authoring session is allowed only when independent reuse
                    # evidence exists (reused_after_patch=True and reused_session_id != author).
                    att_sid = (target.get("session_id") or "").strip()
                    reused_sid = (target.get("reused_session_id") or "").strip()
                    if not target.get("reused_after_patch") or not reused_sid or (att_sid and reused_sid == att_sid):
                        raise ValueError(
                            f"Cannot mark {ref} as '{obs}' before the patched skill has been reused in a "
                            f"subsequent session. Wait for real reuse or {human_hint}."
                        )
                    if not (outcome_notes or "").strip():
                        raise ValueError(f"outcome_notes (concrete evidence) is required to mark {ref} as '{obs}'.")

            author_model = (target.get("model") or "unknown").strip()
            author_provider = (target.get("provider") or "").strip()
            same_model = bool(
                not manual
                and clean_model != "unknown"
                and author_model != "unknown"
                and clean_model == author_model
                and (not clean_provider or not author_provider or clean_provider == author_provider)
            )

            target["observed"] = obs
            target["outcome_notes"] = (outcome_notes or "").strip()
            target["verified_at"] = _now_iso()
            target["verified_model"] = clean_model
            target["verified_provider"] = clean_provider
            target["verified_session_id"] = clean_sid
            target["same_model_verified"] = same_model

            _atomic_write_json(self.store_path, state)
            return {"problem_id": prob["id"], "attempt": target}

    def mark_skill_reused(self, skill: str, *, session_id: str = "") -> int:
        """Flag pending attempts for *skill* as exercised when loaded in a different session.

        Fails closed: a load without any session identity cannot prove it is a *different*
        session from the author, so it never counts as reuse.
        """
        clean_skill = (skill or "").strip()
        clean_sid = (session_id or "").strip()
        if not clean_skill or not clean_sid:
            return 0
        marked = 0
        with self._locked():
            state = self._read_unlocked(quarantine_on_corrupt=False)
            for prob in state["problems"]:
                for att in prob.get("attempts", []):
                    if att.get("skill") != clean_skill or att.get("observed") != "pending":
                        continue
                    if att.get("reused_after_patch"):
                        continue
                    # Same-session skill_view right after patching does not count as real reuse.
                    att_sid = (att.get("session_id") or "").strip()
                    if clean_sid == att_sid:
                        continue
                    att["reused_after_patch"] = True
                    att["reused_session_id"] = clean_sid
                    marked += 1
            if marked:
                _atomic_write_json(self.store_path, state)
        return marked

    def discard_attempt(self, problem_id: str, attempt_idx: int) -> bool:
        """Remove an explicit attempt whose skill write never landed (failed, blocked, or staged).

        Only pending, non-auto-captured attempts are removed. A problem left with no attempts is
        dropped unless another ID aliases to it. ``next_id`` is never rewound.
        """
        with self._locked():
            state = self._read_unlocked(quarantine_on_corrupt=True)
            prob = self._find_problem(state, problem_id)
            if prob is None:
                return False
            attempts = prob.get("attempts", [])
            keep = [
                att
                for att in attempts
                if not (
                    att.get("idx") == attempt_idx
                    and att.get("observed") == "pending"
                    and not att.get("auto_captured")
                )
            ]
            if len(keep) == len(attempts):
                return False
            prob["attempts"] = keep
            if not keep and prob["id"] not in state["aliases"].values():
                state["problems"] = [p for p in state["problems"] if p is not prob]
            _atomic_write_json(self.store_path, state)
            return True

    def merge_problems(self, source_id: str, target_id: str) -> dict[str, Any]:
        """Merge *source_id* into *target_id* (human-only via `/sim merge`).

        Existing target attempt indices are untouched; source attempts are appended in timestamp
        order with fresh indices, and their original reference is kept in ``merged_from``.
        """
        with self._locked():
            state = self._read_unlocked(quarantine_on_corrupt=True)
            src = self._find_problem(state, source_id)
            dst = self._find_problem(state, target_id)
            if src is None:
                raise ValueError(f"Unknown source problem_id: {source_id}")
            if dst is None:
                raise ValueError(f"Unknown target problem_id: {target_id}")
            if src["id"] == dst["id"]:
                raise ValueError("source_id and target_id resolve to the same problem")

            dst_attempts = list(dst.get("attempts", []))
            max_idx = max((int(a.get("idx", 0)) for a in dst_attempts), default=0)
            for att in sorted(src.get("attempts", []), key=_attempt_order_key):
                max_idx += 1
                copied = dict(att)
                copied["idx"] = max_idx
                copied["merged_from"] = f"{src['id']}#{att.get('idx')}"
                dst_attempts.append(copied)
            dst["attempts"] = dst_attempts

            merged_rcs = dst.setdefault("merged_root_causes", [])
            for rc in [src.get("root_cause", "")] + list(src.get("merged_root_causes", [])):
                if rc and rc not in merged_rcs and normalize_root_cause(rc) != normalize_root_cause(dst.get("root_cause", "")):
                    merged_rcs.append(rc)

            for sk in src.get("skills", []):
                if sk not in dst.setdefault("skills", []):
                    dst["skills"].append(sk)

            src_canonical = src["id"]
            dst_canonical = dst["id"]
            state["aliases"][src_canonical] = dst_canonical
            for k, v in list(state["aliases"].items()):
                if v == src_canonical:
                    state["aliases"][k] = dst_canonical
            state["problems"] = [p for p in state["problems"] if p["id"] != src_canonical]
            _atomic_write_json(self.store_path, state)
            return {
                "merged": src_canonical,
                "into": dst_canonical,
                "total_attempts": len(dst_attempts),
            }

    def unlock_skill(self, skill: str, *, reason: str = "manual unlock") -> dict[str, Any]:
        """Record an unlock timestamp so only NEW attempts after this point count toward guards."""
        clean_skill = (skill or "").strip()
        if not clean_skill:
            raise ValueError("skill is required")
        with self._locked():
            state = self._read_unlocked(quarantine_on_corrupt=True)
            entry = {
                "unlocked_at": _now_iso(),
                "reason": (reason or "manual unlock").strip(),
            }
            state["unlocked_skills"][clean_skill] = entry
            _atomic_write_json(self.store_path, state)
            return {"skill": clean_skill, **entry}

    def query(
        self,
        *,
        skill: Optional[str] = None,
        problem_id: Optional[str] = None,
        pending_only: bool = False,
        max_attempts: int = 20,
    ) -> list[dict[str, Any]]:
        """Return matching problem entries (bounded per problem for context budgets)."""
        state = self.load()
        if problem_id:
            prob = self._find_problem(state, problem_id)
            if prob is None:
                return []
            atts = prob.get("attempts", [])
            if max_attempts > 0 and len(atts) > max_attempts:
                return [{**prob, "attempts": atts[-max_attempts:], "truncated_attempts": len(atts) - max_attempts}]
            return [prob]

        results: list[dict[str, Any]] = []
        clean_skill = (skill or "").strip()
        for prob in state["problems"]:
            if clean_skill and clean_skill not in prob.get("skills", []):
                continue
            atts = prob.get("attempts", [])
            if pending_only:
                atts = [a for a in atts if a.get("observed") == "pending"]
                if not atts:
                    continue
            if max_attempts > 0 and len(atts) > max_attempts:
                results.append({**prob, "attempts": atts[-max_attempts:], "truncated_attempts": len(atts) - max_attempts})
            else:
                results.append({**prob, "attempts": atts})
        return results

    def _check_churn_in_state(
        self,
        state: dict[str, Any],
        skill: str,
        *,
        current_model: str = "",
        max_consecutive_failures: int = 3,
        max_pending_unverified: int = 6,
        max_skill_consecutive_failures: Optional[int] = None,
    ) -> Optional[dict[str, Any]]:
        clean_skill = (skill or "").strip()
        if not clean_skill:
            return None
        if max_skill_consecutive_failures is None:
            max_skill_consecutive_failures = default_skill_failure_limit(max_consecutive_failures)

        unlock = state.get("unlocked_skills", {}).get(clean_skill)
        unlocked_at = str(unlock.get("unlocked_at") or "") if isinstance(unlock, dict) else ""

        skill_attempts: list[tuple[str, str, dict[str, Any]]] = []
        for prob in state["problems"]:
            for att in prob.get("attempts", []):
                if att.get("skill") != clean_skill:
                    continue
                if unlocked_at and str(att.get("ts") or "") <= unlocked_at:
                    continue
                skill_attempts.append((prob["id"], prob.get("root_cause", ""), att))
        if not skill_attempts:
            return None
        skill_attempts.sort(key=lambda item: _attempt_order_key(item[2]))

        # 1) Model-aware failure streak per problem (CRSI: a different model may retry).
        if max_consecutive_failures > 0:
            by_prob: dict[str, list[dict[str, Any]]] = {}
            root_causes: dict[str, str] = {}
            for pid, rc, att in skill_attempts:
                by_prob.setdefault(pid, []).append(att)
                root_causes[pid] = rc
            for pid, atts in by_prob.items():
                hit = _blocked_bucket(_failure_buckets(atts), current_model, max_consecutive_failures)
                if hit is not None:
                    return {
                        "reason": "consecutive_failures",
                        "skill": clean_skill,
                        "problem_id": pid,
                        "root_cause": root_causes[pid],
                        "model": hit[0],
                        "count": hit[1],
                        "limit": max_consecutive_failures,
                    }

        # 2) Per-skill backstop across all problems (paraphrased root causes cannot reset the streak).
        if max_skill_consecutive_failures > 0:
            atts = [att for _pid, _rc, att in skill_attempts]
            hit = _blocked_bucket(_failure_buckets(atts), current_model, max_skill_consecutive_failures)
            if hit is not None:
                return {
                    "reason": "skill_consecutive_failures",
                    "skill": clean_skill,
                    "model": hit[0],
                    "count": hit[1],
                    "limit": max_skill_consecutive_failures,
                }

        # 3) Consecutive unverified pending attempts on this skill.
        if max_pending_unverified > 0:
            pending_streak = 0
            for _pid, _rc, att in reversed(skill_attempts):
                if att.get("observed") == "pending":
                    pending_streak += 1
                else:
                    break
            if pending_streak >= max_pending_unverified:
                return {
                    "reason": "unverified_pending_streak",
                    "skill": clean_skill,
                    "model": "any",
                    "count": pending_streak,
                    "limit": max_pending_unverified,
                }

        return None

    def check_churn_guard(
        self,
        skill: str,
        *,
        current_model: str = "",
        max_consecutive_failures: int = 3,
        max_pending_unverified: int = 6,
        max_skill_consecutive_failures: Optional[int] = None,
        state: Optional[dict[str, Any]] = None,
    ) -> Optional[dict[str, Any]]:
        """Return a block descriptor if *skill* is stuck in a failing or unverified patch loop.

        Pass a pre-loaded *state* to evaluate several skills against one snapshot.
        """
        return self._check_churn_in_state(
            state if state is not None else self.load(),
            skill,
            current_model=current_model,
            max_consecutive_failures=max_consecutive_failures,
            max_pending_unverified=max_pending_unverified,
            max_skill_consecutive_failures=max_skill_consecutive_failures,
        )

    def summary(
        self,
        *,
        current_model: str = "",
        max_consecutive_failures: int = 3,
        max_pending_unverified: int = 6,
        max_skill_consecutive_failures: Optional[int] = None,
    ) -> dict[str, Any]:
        """Single-read aggregate stats + guarded skills.

        With a known *current_model* the guard list matches what that model would hit; with an
        unknown model each entry names the worst-affected model in ``model``.
        """
        state = self.load()
        problems = state["problems"]
        total_attempts = 0
        pending = 0
        reused_pending = 0
        fixed = 0
        partial = 0
        failed = 0
        models: set[str] = set()
        skills: set[str] = set()

        for prob in problems:
            for att in prob.get("attempts", []):
                total_attempts += 1
                obs = att.get("observed", "pending")
                if obs == "pending":
                    pending += 1
                    if att.get("reused_after_patch"):
                        reused_pending += 1
                elif obs == "fixed":
                    fixed += 1
                elif obs == "partial":
                    partial += 1
                elif obs in FAILURE_OUTCOMES:
                    failed += 1
                if att.get("model"):
                    models.add(att["model"])
                if att.get("skill"):
                    skills.add(att["skill"])

        sorted_skills = sorted(skills)
        guarded = [
            blk
            for sk in sorted_skills
            if (
                blk := self._check_churn_in_state(
                    state,
                    sk,
                    current_model=current_model,
                    max_consecutive_failures=max_consecutive_failures,
                    max_pending_unverified=max_pending_unverified,
                    max_skill_consecutive_failures=max_skill_consecutive_failures,
                )
            )
        ]

        return {
            "problems": len(problems),
            "attempts": total_attempts,
            "pending": pending,
            "reused_pending": reused_pending,
            "fixed": fixed,
            "partial": partial,
            "failed": failed,
            "skills": sorted_skills,
            "models": sorted(models),
            "aliases": dict(state.get("aliases", {})),
            "guarded": guarded,
        }
