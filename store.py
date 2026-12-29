"""Persistent Self-Improvement Memory (SIM) store for Hermes skills.

Implements the structured SIM record format inspired by arXiv:2611.18856
("Self-Improvement Memory Enables Continual Recursive Self-Improvement"):
edits are grouped by recurring root-cause hypothesis, storing rationale,
touched files, model provenance, pre-evaluation predictions, and observed
outcomes. Duplicate root causes merge deterministically while preserving
attempt history and ID aliases.
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
import re
import tempfile
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Optional

SCHEMA_VERSION = 1
PLUGIN_DATA_NAME = "sim-memory"
STORE_FILENAME = "sim.json"

VALID_OBSERVED = frozenset({"pending", "fixed", "partial", "missed", "regressed"})
FAILURE_OUTCOMES = frozenset({"missed", "regressed"})
SUCCESS_OUTCOMES = frozenset({"fixed", "partial"})

_PROCESS_LOCK = threading.RLock()
_WHITESPACE_RE = re.compile(r"\s+")


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def normalize_root_cause(text: str) -> str:
    """Normalize root-cause text for deterministic exact-match merging."""
    return _WHITESPACE_RE.sub(" ", (text or "").strip()).lower()


def resolve_data_dir(base_dir: Optional[Path] = None) -> Path:
    """Resolve `<hermes_home>/plugin-data/sim-memory/` dynamically per active profile."""
    if base_dir is not None:
        base_dir.mkdir(parents=True, exist_ok=True)
        return base_dir
    try:
        from plugins.plugin_storage import plugin_data_dir

        return plugin_data_dir(PLUGIN_DATA_NAME)
    except Exception:
        hermes_home = Path(os.environ.get("HERMES_HOME") or (Path.home() / ".hermes"))
        target = hermes_home / "plugin-data" / PLUGIN_DATA_NAME
        target.mkdir(parents=True, exist_ok=True)
        return target


def _empty_state() -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "next_id": 1,
        "aliases": {},
        "unlocked_skills": {},
        "problems": [],
    }


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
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
        with _PROCESS_LOCK:
            lp = self.lock_path
            lp.parent.mkdir(parents=True, exist_ok=True)
            with open(lp, "a+", encoding="utf-8") as lock_fh:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)

    def _read_unlocked(self) -> dict[str, Any]:
        path = self.store_path
        if not path.exists():
            return _empty_state()
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return _empty_state()
        if not isinstance(raw, dict):
            return _empty_state()
        state = _empty_state()
        state.update(raw)
        if not isinstance(state.get("problems"), list):
            state["problems"] = []
        if not isinstance(state.get("aliases"), dict):
            state["aliases"] = {}
        if not isinstance(state.get("unlocked_skills"), dict):
            state["unlocked_skills"] = {}
        if not isinstance(state.get("next_id"), int) or state["next_id"] < 1:
            state["next_id"] = len(state["problems"]) + 1
        return state

    def load(self) -> dict[str, Any]:
        with self._locked():
            return self._read_unlocked()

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

    def _find_by_root_cause(self, state: dict[str, Any], root_cause: str) -> Optional[dict[str, Any]]:
        norm = normalize_root_cause(root_cause)
        if not norm:
            return None
        for prob in state["problems"]:
            if normalize_root_cause(prob.get("root_cause", "")) == norm:
                return prob
        return None

    def record_attempt(
        self,
        *,
        skill: str,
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
        """Append a new edit attempt under an existing or newly created problem entry."""
        clean_skill = (skill or "").strip()
        if not clean_skill:
            raise ValueError("skill is required")
        clean_what = (what or "").strip()
        if not clean_what:
            raise ValueError("what (edit description and rationale) is required")
        clean_predicted = (predicted or "").strip() or "unspecified"

        with self._locked():
            state = self._read_unlocked()
            prob: Optional[dict[str, Any]] = None
            if problem_id:
                prob = self._find_problem(state, problem_id)
                if prob is None:
                    raise ValueError(f"Unknown problem_id: {problem_id}")
            if prob is None and root_cause:
                prob = self._find_by_root_cause(state, root_cause)
            if prob is None:
                clean_rc = (root_cause or "").strip()
                if not clean_rc:
                    raise ValueError("Either problem_id or root_cause is required")
                pid = f"P{state['next_id']}"
                state["next_id"] += 1
                prob = {
                    "id": pid,
                    "root_cause": clean_rc,
                    "skills": [clean_skill],
                    "opened_at": _now_iso(),
                    "attempts": [],
                }
                state["problems"].append(prob)
            else:
                if clean_skill not in prob.setdefault("skills", []):
                    prob["skills"].append(clean_skill)

            attempts = prob.setdefault("attempts", [])
            attempt = {
                "idx": len(attempts) + 1,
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
                "verified_session_id": None,
                "auto_captured": bool(auto_captured),
            }
            attempts.append(attempt)
            _atomic_write_json(self.store_path, state)
            return {"problem_id": prob["id"], "root_cause": prob["root_cause"], "attempt": attempt}

    def verify_attempt(
        self,
        *,
        problem_id: str,
        attempt_idx: Optional[int] = None,
        observed: str,
        outcome_notes: str = "",
        model: str = "unknown",
        session_id: str = "",
        force: bool = False,
    ) -> dict[str, Any]:
        """Record observed outcome for a specific (or latest pending) attempt."""
        obs = (observed or "").strip().lower()
        if obs not in VALID_OBSERVED or obs == "pending":
            raise ValueError(f"observed must be one of {sorted(VALID_OBSERVED - {'pending'})}, got {observed!r}")

        with self._locked():
            state = self._read_unlocked()
            prob = self._find_problem(state, problem_id)
            if prob is None:
                raise ValueError(f"Unknown problem_id: {problem_id}")
            attempts = prob.get("attempts", [])
            if not attempts:
                raise ValueError(f"Problem {prob['id']} has no attempts")

            target: Optional[dict[str, Any]] = None
            if attempt_idx is not None:
                for att in attempts:
                    if att.get("idx") == attempt_idx:
                        target = att
                        break
                if target is None:
                    raise ValueError(f"Attempt #{attempt_idx} not found on {prob['id']}")
            else:
                for att in reversed(attempts):
                    if att.get("observed") == "pending":
                        target = att
                        break
                if target is None:
                    target = attempts[-1]

            clean_model = (model or "unknown").strip()
            clean_sid = (session_id or "").strip()
            is_manual = clean_model == "manual"

            # Prevent same-session self-certification before the patched skill was actually reused.
            if (
                not force
                and not is_manual
                and obs in SUCCESS_OUTCOMES
                and clean_sid
                and target.get("session_id") == clean_sid
                and not target.get("reused_after_patch")
            ):
                raise ValueError(
                    f"Cannot mark {prob['id']}#{target['idx']} as '{obs}' in the same session "
                    f"before the patched skill has been reused. Wait for a real reuse (or pass force=True / use /sim verify)."
                )

            author_model = (target.get("model") or "unknown").strip()
            same_model = bool(
                not is_manual
                and clean_model != "unknown"
                and author_model != "unknown"
                and clean_model == author_model
            )

            target["observed"] = obs
            target["outcome_notes"] = (outcome_notes or "").strip()
            target["verified_at"] = _now_iso()
            target["verified_model"] = clean_model
            target["verified_session_id"] = clean_sid
            target["same_model_verified"] = same_model

            # A verified success clears any temporary unlock entry for that skill.
            skill = target.get("skill", "")
            if obs in SUCCESS_OUTCOMES and skill in state["unlocked_skills"]:
                state["unlocked_skills"].pop(skill, None)

            _atomic_write_json(self.store_path, state)
            return {"problem_id": prob["id"], "attempt": target}

    def mark_skill_reused(self, skill: str, *, session_id: str = "") -> int:
        """Flag pending attempts for *skill* as exercised after patch."""
        clean_skill = (skill or "").strip()
        if not clean_skill:
            return 0
        marked = 0
        with self._locked():
            state = self._read_unlocked()
            for prob in state["problems"]:
                for att in prob.get("attempts", []):
                    if att.get("skill") == clean_skill and att.get("observed") == "pending":
                        if not att.get("reused_after_patch"):
                            att["reused_after_patch"] = True
                            if session_id:
                                att["reused_session_id"] = session_id
                            marked += 1
            if marked:
                _atomic_write_json(self.store_path, state)
        return marked

    def merge_problems(self, source_id: str, target_id: str) -> dict[str, Any]:
        """Merge *source_id* into *target_id*, preserving all attempts and recording an alias."""
        with self._locked():
            state = self._read_unlocked()
            src = self._find_problem(state, source_id)
            dst = self._find_problem(state, target_id)
            if src is None:
                raise ValueError(f"Unknown source problem_id: {source_id}")
            if dst is None:
                raise ValueError(f"Unknown target problem_id: {target_id}")
            if src["id"] == dst["id"]:
                raise ValueError("source_id and target_id resolve to the same problem")

            combined = list(dst.get("attempts", [])) + list(src.get("attempts", []))
            combined.sort(key=lambda a: str(a.get("ts", "")))
            for new_idx, att in enumerate(combined, start=1):
                att["idx"] = new_idx
            dst["attempts"] = combined
            for sk in src.get("skills", []):
                if sk not in dst.setdefault("skills", []):
                    dst["skills"].append(sk)

            src_canonical = src["id"]
            dst_canonical = dst["id"]
            state["aliases"][src_canonical] = dst_canonical
            # Repoint any existing aliases targeting src_canonical.
            for k, v in list(state["aliases"].items()):
                if v == src_canonical:
                    state["aliases"][k] = dst_canonical
            state["problems"] = [p for p in state["problems"] if p["id"] != src_canonical]
            _atomic_write_json(self.store_path, state)
            return {
                "merged": src_canonical,
                "into": dst_canonical,
                "total_attempts": len(combined),
            }

    def unlock_skill(self, skill: str, *, reason: str = "manual unlock") -> dict[str, Any]:
        """Acknowledge a churn-guard block so the next patch attempt is allowed."""
        clean_skill = (skill or "").strip()
        if not clean_skill:
            raise ValueError("skill is required")
        with self._locked():
            state = self._read_unlocked()
            # Record current attempt count for this skill so guard only trips on NEW failures/pending.
            total_attempts = sum(
                1
                for p in state["problems"]
                for a in p.get("attempts", [])
                if a.get("skill") == clean_skill
            )
            entry = {
                "unlocked_at": _now_iso(),
                "reason": (reason or "manual unlock").strip(),
                "baseline_attempts": total_attempts,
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
    ) -> list[dict[str, Any]]:
        """Return matching problem entries (copies)."""
        state = self.load()
        if problem_id:
            prob = self._find_problem(state, problem_id)
            return [prob] if prob is not None else []

        results: list[dict[str, Any]] = []
        clean_skill = (skill or "").strip()
        for prob in state["problems"]:
            if clean_skill and clean_skill not in prob.get("skills", []):
                continue
            if pending_only:
                pending_attempts = [a for a in prob.get("attempts", []) if a.get("observed") == "pending"]
                if not pending_attempts:
                    continue
                results.append({**prob, "attempts": pending_attempts})
            else:
                results.append(prob)
        return results

    def check_churn_guard(
        self,
        skill: str,
        *,
        max_consecutive_failures: int = 3,
        max_pending_unverified: int = 6,
    ) -> Optional[dict[str, Any]]:
        """Return a block descriptor if *skill* is stuck in a failing or unverified patch loop."""
        clean_skill = (skill or "").strip()
        if not clean_skill:
            return None
        state = self.load()

        skill_attempts: list[tuple[str, str, dict[str, Any]]] = []
        for prob in state["problems"]:
            for att in prob.get("attempts", []):
                if att.get("skill") == clean_skill:
                    skill_attempts.append((prob["id"], prob.get("root_cause", ""), att))
        skill_attempts.sort(key=lambda item: str(item[2].get("ts", "")))

        unlock = state.get("unlocked_skills", {}).get(clean_skill)
        baseline = int(unlock.get("baseline_attempts", 0)) if isinstance(unlock, dict) else 0
        recent = skill_attempts[baseline:]
        if not recent:
            return None

        # 1) Check consecutive failures (missed/regressed) per problem on this skill.
        if max_consecutive_failures > 0:
            by_prob: dict[str, list[tuple[str, dict[str, Any]]]] = {}
            for pid, rc, att in recent:
                by_prob.setdefault(pid, []).append((rc, att))
            for pid, items in by_prob.items():
                streak = 0
                for _rc, att in reversed(items):
                    if att.get("observed") in FAILURE_OUTCOMES:
                        streak += 1
                    elif att.get("observed") in SUCCESS_OUTCOMES:
                        break
                if streak >= max_consecutive_failures:
                    return {
                        "reason": "consecutive_failures",
                        "skill": clean_skill,
                        "problem_id": pid,
                        "root_cause": items[-1][0],
                        "count": streak,
                        "limit": max_consecutive_failures,
                    }

        # 2) Check consecutive unverified pending attempts on this skill.
        if max_pending_unverified > 0:
            pending_streak = 0
            for _pid, _rc, att in reversed(recent):
                if att.get("observed") == "pending":
                    pending_streak += 1
                else:
                    break
            if pending_streak >= max_pending_unverified:
                return {
                    "reason": "unverified_pending_streak",
                    "skill": clean_skill,
                    "count": pending_streak,
                    "limit": max_pending_unverified,
                }

        return None

    def summary(self) -> dict[str, Any]:
        """Aggregate stats for `/sim status` and prompt injection."""
        state = self.load()
        problems = state["problems"]
        total_attempts = 0
        pending = 0
        reused_pending = 0
        fixed = 0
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
                elif obs in SUCCESS_OUTCOMES:
                    fixed += 1
                elif obs in FAILURE_OUTCOMES:
                    failed += 1
                if att.get("model"):
                    models.add(att["model"])
                if att.get("skill"):
                    skills.add(att["skill"])

        return {
            "problems": len(problems),
            "attempts": total_attempts,
            "pending": pending,
            "reused_pending": reused_pending,
            "fixed": fixed,
            "failed": failed,
            "skills": sorted(skills),
            "models": sorted(models),
            "aliases": dict(state.get("aliases", {})),
        }

    def format_prompt_section(
        self,
        *,
        max_consecutive_failures: int = 3,
        max_pending_unverified: int = 6,
    ) -> str:
        """Render a concise SIM guidance + live alert block for the system prompt."""
        stats = self.summary()
        lines = [
            "### Self-Improvement Memory (SIM) for Skills",
            "Before patching or editing any skill via `skill_manage`:",
            "1. Call `sim_memory(action=\"read\", skill=\"<name>\")` to inspect prior root causes, edits, models, and observed outcomes.",
            "2. Call `sim_memory(action=\"record\", skill=\"<name>\", root_cause=\"...\" or problem_id=\"P...\", what=\"...\", predicted=\"...\")` before or right after the edit.",
            "3. When reusing a skill that has a `pending` SIM attempt, close the loop with `sim_memory(action=\"verify\", problem_id=\"P...\", observed=\"fixed|partial|missed|regressed\", outcome_notes=\"...\")`.",
            "4. Never repeat an edit that already failed on the same model without new evidence; reassess inherited fixes when the model changes.",
        ]

        if stats["reused_pending"] > 0:
            pending_probs = self.query(pending_only=True)
            ready = []
            for prob in pending_probs:
                for att in prob["attempts"]:
                    if att.get("reused_after_patch"):
                        ready.append(f"{prob['id']}#{att['idx']} ({att['skill']}, model={att['model']})")
            if ready:
                lines.append("")
                lines.append("**Pending SIM verifications (reused after patch):** " + ", ".join(ready[:8]))

        guarded = []
        for sk in stats["skills"]:
            blk = self.check_churn_guard(
                sk,
                max_consecutive_failures=max_consecutive_failures,
                max_pending_unverified=max_pending_unverified,
            )
            if blk is not None:
                guarded.append(f"{sk} ({blk['reason']}: {blk['count']}/{blk['limit']})")
        if guarded:
            lines.append("**Loop-guarded skills (verify or `/sim unlock` before patching):** " + ", ".join(guarded[:6]))

        return "\n".join(lines)
