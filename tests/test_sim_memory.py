"""Unit and regression tests for the sim-memory Hermes plugin (v0.2.4)."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

PLUGIN_DIR = Path(__file__).resolve().parent.parent


def _load_plugin_pkg():
    pkg_name = "sim_memory_test_pkg_v2"
    if pkg_name in sys.modules:
        return sys.modules[pkg_name], sys.modules[f"{pkg_name}.store"]
    spec_store = importlib.util.spec_from_file_location(f"{pkg_name}.store", PLUGIN_DIR / "store.py")
    mod_store = importlib.util.module_from_spec(spec_store)
    spec_init = importlib.util.spec_from_file_location(
        pkg_name,
        PLUGIN_DIR / "__init__.py",
        submodule_search_locations=[str(PLUGIN_DIR)],
    )
    mod_init = importlib.util.module_from_spec(spec_init)
    sys.modules[pkg_name] = mod_init
    sys.modules[f"{pkg_name}.store"] = mod_store
    spec_store.loader.exec_module(mod_store)
    spec_init.loader.exec_module(mod_init)
    return mod_init, mod_store


plugin, store_mod = _load_plugin_pkg()


class SimMemoryV2Tests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmpdir.name)
        plugin._plugin_cfg.clear()
        plugin._plugin_cfg["base_dir"] = self.tmp_path
        plugin._plugin_cfg["max_consecutive_failures"] = 3
        plugin._plugin_cfg["max_pending_unverified"] = 6
        plugin._get_config_fn = None
        with plugin._state_lock:
            plugin._model_cache.clear()
            plugin._recent_explicit_records.clear()
            plugin._nudged_skill_views.clear()
        self.store = store_mod.SimStore(base_dir=self.tmp_path)

    def tearDown(self) -> None:
        plugin._plugin_cfg.clear()
        self._tmpdir.cleanup()

    def test_pre_api_request_provenance_and_realistic_post_tool_call_kwargs(self) -> None:
        """post_tool_call receives only tools/calls.py kwargs (no model/provider); provenance comes from pre_api_request."""
        plugin._on_pre_api_request(
            session_id="sess-A",
            task_id="task-1",
            model="deepseek-flash",
            provider="deepseek",
        )
        plugin._on_pre_api_request(
            session_id="sess-B",
            task_id="task-2",
            model="qwen-coder",
            provider="qwen-auto",
        )
        # Simulate real tools/calls.py post_tool_call kwargs (no model/provider).
        plugin._on_post_tool_call(
            tool_name="skill_manage",
            args={"operations": [{"action": "patch", "name": "vpn-skill", "old_string": "a", "new_string": "b"}]},
            result='{"success": true}',
            status="ok",
            session_id="sess-A",
            task_id="task-1",
            duration_ms=12,
        )
        entries = self.store.query(skill="vpn-skill")
        att = entries[0]["attempts"][0]
        self.assertEqual(att["model"], "deepseek-flash")
        self.assertEqual(att["provider"], "deepseek")

        # Unknown session never inherits sess-B's model.
        self.assertEqual(plugin._lookup_model("sess-unknown", ""), ("unknown", ""))

    def test_llm_cannot_self_unlock_or_spoof_model_or_force(self) -> None:
        """Tool schema excludes unlock, force, model, and session_id."""
        props = plugin._SIM_TOOL_SCHEMA["parameters"]["properties"]
        self.assertNotIn("unlock", props["action"]["enum"])
        self.assertNotIn("force", props)
        self.assertNotIn("model", props)
        self.assertNotIn("session_id", props)

        res = json.loads(plugin._handle_sim_tool({"action": "unlock", "skill": "x"}))
        self.assertFalse(res["success"])

    def test_same_session_skill_view_does_not_bypass_verify_guard(self) -> None:
        """skill_view in the same session does not mark reused_after_patch; cross-session does."""
        plugin._on_pre_api_request(session_id="sess-1", task_id="t1", model="deepseek-flash", provider="deepseek")
        rec = json.loads(
            plugin._handle_sim_tool(
                {
                    "action": "record",
                    "skill": "hermes-agent",
                    "root_cause": "Stale doc",
                    "what": "Fixed troubleshooting step",
                    "predicted": "No error on restart",
                },
                session_id="sess-1",
                task_id="t1",
            )
        )
        pid = rec["problem_id"]

        # Same-session load (e.g., skill_view 9s later) MUST NOT mark reused.
        plugin._on_skill_lifecycle(action="loaded", skill_name="hermes-agent", session_id="sess-1")
        v_same = json.loads(
            plugin._handle_sim_tool(
                {"action": "verify", "problem_id": pid, "observed": "fixed", "outcome_notes": "looks good"},
                session_id="sess-1",
                task_id="t1",
            )
        )
        self.assertFalse(v_same["success"])

        # Cross-session verify WITHOUT reuse is also rejected.
        plugin._on_pre_api_request(session_id="sess-2", task_id="t2", model="qwen-coder", provider="qwen-auto")
        v_no_reuse = json.loads(
            plugin._handle_sim_tool(
                {"action": "verify", "problem_id": pid, "observed": "fixed"},
                session_id="sess-2",
                task_id="t2",
            )
        )
        self.assertFalse(v_no_reuse["success"])

        # Loading in sess-2 marks reused -> cross-model verify succeeds!
        plugin._on_skill_lifecycle(action="loaded", skill_name="hermes-agent", session_id="sess-2")
        v_ok = json.loads(
            plugin._handle_sim_tool(
                {"action": "verify", "problem_id": pid, "observed": "fixed", "outcome_notes": "ran cleanly"},
                session_id="sess-2",
                task_id="t2",
            )
        )
        self.assertTrue(v_ok["success"])
        self.assertFalse(v_ok["attempt"]["same_model_verified"])
        self.assertEqual(v_ok["attempt"]["verified_model"], "qwen-coder")
        self.assertEqual(v_ok["attempt"]["verified_provider"], "qwen-auto")

    def test_model_aware_crsi_churn_guard_and_sticky_unlock(self) -> None:
        """3 failures on deepseek block deepseek, allow qwen (CRSI), and unrelated fixed does not re-lock."""
        for i in range(3):
            res = self.store.record_attempt(
                skill="deploy-skill",
                problem_id="P1" if i > 0 else None,
                root_cause="SSH timeout" if i == 0 else None,
                what=f"Fix {i + 1}",
                predicted="Connects",
                model="deepseek-flash",
                session_id=f"s-{i}",
            )
            self.store.verify_attempt(
                problem_id=res["problem_id"],
                attempt_idx=res["attempt"]["idx"],
                observed="missed",
                model="deepseek-flash",
                session_id=f"s-{i}",
                manual=True,
            )

        # DeepSeek is blocked on patch AND delete/remove_file.
        plugin._on_pre_api_request(session_id="s-ds", task_id="t1", model="deepseek-flash", provider="deepseek")
        for act in ("patch", "delete", "remove_file"):
            dec = plugin._on_pre_tool_call(
                tool_name="skill_manage",
                args={"action": act, "name": "deploy-skill"},
                session_id="s-ds",
                task_id="t1",
            )
            self.assertIsNotNone(dec, f"Expected block for {act}")
            self.assertEqual(dec["action"], "block")

        # Qwen (different model) is allowed to attempt a CRSI fix!
        plugin._on_pre_api_request(session_id="s-qw", task_id="t2", model="qwen-coder", provider="qwen-auto")
        dec_qwen = plugin._on_pre_tool_call(
            tool_name="skill_manage",
            args={"action": "patch", "name": "deploy-skill"},
            session_id="s-qw",
            task_id="t2",
        )
        self.assertIsNone(dec_qwen)

        # Human /sim unlock clears guard for deepseek, and verifying P2 as fixed does NOT re-lock P1.
        self.store.unlock_skill("deploy-skill", reason="human reset")
        p2 = self.store.record_attempt(
            skill="deploy-skill",
            root_cause="Unrelated formatting bug",
            what="Fixed markdown",
            predicted="Clean lint",
            model="deepseek-flash",
            session_id="s-p2",
        )
        self.store.verify_attempt(problem_id=p2["problem_id"], observed="fixed", manual=True)
        self.assertIsNone(self.store.check_churn_guard("deploy-skill", current_model="deepseek-flash"))

    def test_staged_writes_batch_grouping_and_failed_op_token_cleanup(self) -> None:
        """staged: true is ignored; multi-op batch logs 1 entry per skill; failed call drops dedup token."""
        plugin._on_pre_api_request(session_id="s-b", task_id="t1", model="qwen-coder", provider="qwen-auto")

        # Staged write -> ignored.
        plugin._on_post_tool_call(
            tool_name="skill_manage",
            args={"action": "patch", "name": "staged-skill", "old_string": "a", "new_string": "b"},
            result='{"success": true, "staged": true}',
            status="ok",
            session_id="s-b",
            task_id="t1",
        )
        self.assertEqual(self.store.query(skill="staged-skill"), [])

        # 3-op batch on one skill -> 1 grouped auto-captured attempt.
        plugin._on_post_tool_call(
            tool_name="skill_manage",
            args={
                "operations": [
                    {"action": "patch", "name": "batch-skill", "old_string": "a", "new_string": "b"},
                    {"action": "write_file", "name": "batch-skill", "file_path": "references/a.md"},
                    {"action": "remove_file", "name": "batch-skill", "file_path": "references/old.md"},
                ]
            },
            result='{"success": true}',
            status="ok",
            session_id="s-b",
            task_id="t1",
        )
        batch_entries = self.store.query(skill="batch-skill")
        self.assertEqual(len(batch_entries), 1)
        self.assertEqual(len(batch_entries[0]["attempts"]), 1)

        # Explicit record followed by FAILED skill_manage rolls the record back and drops its token,
        # so the later unrecorded patch IS auto-captured and the failed attempt never lingers.
        plugin._handle_sim_tool(
            {"action": "record", "skill": "retry-skill", "root_cause": "Bug A", "what": "Try 1", "predicted": "Fixed"},
            session_id="s-b",
            task_id="t1",
        )
        plugin._on_post_tool_call(
            tool_name="skill_manage",
            args={"action": "patch", "name": "retry-skill", "old_string": "x", "new_string": "y"},
            result='{"success": false, "error": "old_string not found"}',
            status="ok",
            session_id="s-b",
            task_id="t1",
        )
        self.assertEqual(self.store.query(skill="retry-skill"), [])
        plugin._on_post_tool_call(
            tool_name="skill_manage",
            args={"action": "patch", "name": "retry-skill", "old_string": "real", "new_string": "fixed"},
            result='{"success": true}',
            status="ok",
            session_id="s-b",
            task_id="t1",
        )
        retry_entries = self.store.query(skill="retry-skill")
        total = sum(len(p["attempts"]) for p in retry_entries)
        self.assertEqual(total, 1)
        self.assertTrue(retry_entries[0]["attempts"][0]["auto_captured"])

    def test_corrupt_json_is_quarantined_not_silently_lost(self) -> None:
        self.store.store_path.write_text("{corrupt json!!!", encoding="utf-8")
        self.store.record_attempt(
            skill="recovery-skill",
            root_cause="Fresh start",
            what="Init",
            predicted="Works",
            model="qwen-coder",
        )
        backups = list(self.tmp_path.glob("sim.json.corrupt-*"))
        self.assertEqual(len(backups), 1)
        self.assertEqual(backups[0].read_text(encoding="utf-8"), "{corrupt json!!!")

    def test_merge_preserves_root_causes_and_existing_indices_and_next_id(self) -> None:
        r1 = self.store.record_attempt(
            skill="merge-skill", root_cause="Root A", what="Edit 1", predicted="P", model="m1"
        )
        r2 = self.store.record_attempt(
            skill="merge-skill", root_cause="Root B", what="Edit 2", predicted="P", model="m1"
        )
        self.store.merge_problems(r2["problem_id"], r1["problem_id"])

        # Recording again with "Root B" matches merged P1 instead of opening P3!
        r3 = self.store.record_attempt(
            skill="merge-skill", root_cause="Root B.", what="Edit 3", predicted="P", model="m2"
        )
        self.assertEqual(r3["problem_id"], "P1")

        # Opening a genuinely new problem gets P3 (never collides with alias P2).
        r4 = self.store.record_attempt(
            skill="merge-skill", root_cause="Root C", what="Edit 4", predicted="P", model="m2"
        )
        self.assertEqual(r4["problem_id"], "P3")

    def test_lock_free_load_and_single_load_per_pre_tool_call(self) -> None:
        """load() never acquires _locked(), and pre_tool_call loads state only once per batch."""
        self.store.record_attempt(
            skill="sk-a", root_cause="R", what="W", predicted="P", model="m1", session_id="s1"
        )
        if self.store.lock_path.exists():
            self.store.lock_path.unlink()

        load_calls = 0
        orig_load = store_mod.SimStore.load

        def counting_load(s):
            nonlocal load_calls
            load_calls += 1
            return orig_load(s)

        def fail_locked(_s):
            raise AssertionError("load() must not acquire _locked()")

        orig_locked = store_mod.SimStore._locked
        store_mod.SimStore.load = counting_load
        store_mod.SimStore._locked = fail_locked
        try:
            dec = plugin._on_pre_tool_call(
                tool_name="skill_manage",
                args={
                    "operations": [
                        {"action": "patch", "name": "sk-a"},
                        {"action": "patch", "name": "sk-b"},
                        {"action": "write_file", "name": "sk-c"},
                    ]
                },
                session_id="s1",
                task_id="t1",
            )
            self.assertIsNone(dec)
            self.assertEqual(load_calls, 1)
            self.assertFalse(self.store.lock_path.exists())
        finally:
            store_mod.SimStore.load = orig_load
            store_mod.SimStore._locked = orig_locked

    def test_zombie_rollback_on_blocked_staged_and_multi_op_failed_batch(self) -> None:
        """Explicit records roll back on blocked/staged/failed; failed batch consumes only 1 token per skill."""
        plugin._on_pre_api_request(session_id="s-z", task_id="t1", model="m1", provider="p1")
        self.assertEqual(plugin._RECORD_DEDUP_TTL_SECONDS, 120.0)

        # Blocked write rolls back the explicit record and drops the empty problem.
        plugin._handle_sim_tool(
            {"action": "record", "skill": "blk-skill", "root_cause": "RC", "what": "W", "predicted": "P"},
            session_id="s-z",
            task_id="t1",
        )
        plugin._on_post_tool_call(
            tool_name="skill_manage",
            args={"action": "patch", "name": "blk-skill"},
            result='{"error": "blocked"}',
            status="blocked",
            session_id="s-z",
            task_id="t1",
        )
        self.assertEqual(self.store.query(skill="blk-skill"), [])

        # Staged write rolls back the explicit record too (no zombie pending if user rejects).
        plugin._handle_sim_tool(
            {"action": "record", "skill": "stg-skill", "root_cause": "RC2", "what": "W", "predicted": "P"},
            session_id="s-z",
            task_id="t1",
        )
        plugin._on_post_tool_call(
            tool_name="skill_manage",
            args={"action": "patch", "name": "stg-skill"},
            result='{"success": true, "staged": true, "pending_id": "abcd1234"}',
            status="ok",
            session_id="s-z",
            task_id="t1",
        )
        self.assertEqual(self.store.query(skill="stg-skill"), [])

        # Two explicit records, then ONE failed 3-op batch on the same skill -> only 1 token consumed.
        plugin._handle_sim_tool(
            {"action": "record", "skill": "dup-skill", "root_cause": "RC3", "what": "First", "predicted": "P"},
            session_id="s-z",
            task_id="t1",
        )
        plugin._handle_sim_tool(
            {"action": "record", "skill": "dup-skill", "root_cause": "RC3", "what": "Second", "predicted": "P"},
            session_id="s-z",
            task_id="t1",
        )
        plugin._on_post_tool_call(
            tool_name="skill_manage",
            args={
                "operations": [
                    {"action": "patch", "name": "dup-skill"},
                    {"action": "write_file", "name": "dup-skill"},
                    {"action": "remove_file", "name": "dup-skill"},
                ]
            },
            result='{"success": false, "error": "boom"}',
            status="ok",
            session_id="s-z",
            task_id="t1",
        )
        entries = self.store.query(skill="dup-skill")
        self.assertEqual(len(entries), 1)
        self.assertEqual(len(entries[0]["attempts"]), 1)
        self.assertEqual(entries[0]["attempts"][0]["what"], "Second")

    def test_streak_v2_buckets_paraphrase_backstop_partial_and_cross_model_fix(self) -> None:
        """Per-model buckets, unknown non-wildcard, partial neutral, cross-model fixed reset, per-skill backstop."""
        # 1) 1 failure each on 3 distinct models must NOT sum to 3 when current_model is unknown.
        for idx, mdl in enumerate(("model-a", "model-b", "model-c")):
            r = self.store.record_attempt(
                skill="multi-m",
                problem_id="P1" if idx > 0 else None,
                root_cause="Shared bug" if idx == 0 else None,
                what=f"Try {idx}",
                predicted="P",
                model=mdl,
                session_id=f"s-{idx}",
            )
            self.store.verify_attempt(
                problem_id=r["problem_id"], attempt_idx=r["attempt"]["idx"], observed="missed", manual=True
            )
        self.assertIsNone(self.store.check_churn_guard("multi-m", current_model="unknown"))
        self.assertIsNone(self.store.check_churn_guard("multi-m", current_model=""))

        # 2) Unknown-model failures are their own bucket (do NOT block a known model).
        for idx in range(3):
            r = self.store.record_attempt(
                skill="unk-bucket",
                problem_id="P2" if idx > 0 else None,
                root_cause="Unk bug" if idx == 0 else None,
                what=f"Try {idx}",
                predicted="P",
                model="unknown",
                session_id=f"su-{idx}",
            )
            self.store.verify_attempt(
                problem_id=r["problem_id"], attempt_idx=r["attempt"]["idx"], observed="missed", manual=True
            )
        self.assertIsNone(self.store.check_churn_guard("unk-bucket", current_model="claude-opus"))
        blk_unk = self.store.check_churn_guard("unk-bucket", current_model="unknown")
        self.assertIsNotNone(blk_unk)
        self.assertEqual(blk_unk["model"], "unknown")

        # 3) `partial` is neutral (does NOT reset failure streak), while cross-model `fixed` DOES reset it.
        p_id = None
        for idx, obs in enumerate(("missed", "partial", "missed", "missed")):
            r = self.store.record_attempt(
                skill="partial-skill",
                problem_id=p_id,
                root_cause="Flaky" if p_id is None else None,
                what=f"Edit {idx}",
                predicted="P",
                model="deepseek-flash",
                session_id=f"sp-{idx}",
            )
            p_id = r["problem_id"]
            self.store.verify_attempt(
                problem_id=p_id, attempt_idx=r["attempt"]["idx"], observed=obs, manual=True
            )
        self.assertIsNotNone(self.store.check_churn_guard("partial-skill", current_model="deepseek-flash"))

        # Model B fixes the problem -> Model A's streak resets!
        r_fix = self.store.record_attempt(
            skill="partial-skill", problem_id=p_id, what="Real fix", predicted="P", model="claude-opus", session_id="s-b"
        )
        self.store.verify_attempt(
            problem_id=p_id, attempt_idx=r_fix["attempt"]["idx"], observed="fixed", manual=True
        )
        self.assertIsNone(self.store.check_churn_guard("partial-skill", current_model="deepseek-flash"))

        # 4) Paraphrased root causes (5 distinct problems, 1 miss each) trigger per-skill backstop at N=5.
        for idx in range(5):
            r = self.store.record_attempt(
                skill="para-skill",
                root_cause=f"Paraphrased cause variant {idx}",
                what=f"Edit {idx}",
                predicted="P",
                model="deepseek-flash",
                session_id=f"spar-{idx}",
            )
            self.store.verify_attempt(
                problem_id=r["problem_id"], attempt_idx=r["attempt"]["idx"], observed="missed", manual=True
            )
        blk_para = self.store.check_churn_guard("para-skill", current_model="deepseek-flash")
        self.assertIsNotNone(blk_para)
        self.assertEqual(blk_para["reason"], "skill_consecutive_failures")
        self.assertEqual(blk_para["count"], 5)
        self.assertIsNone(self.store.check_churn_guard("para-skill", current_model="qwen-coder"))

    def test_verify_hardening_no_overwrite_no_author_self_verify_and_notes_required(self) -> None:
        """Non-manual verify rejects already-verified attempts and empty notes; author session may verify only with independent reuse."""
        plugin._on_pre_api_request(session_id="s-author", task_id="t1", model="deepseek-flash", provider="deepseek")
        rec = json.loads(
            plugin._handle_sim_tool(
                {"action": "record", "skill": "hard-skill", "root_cause": "Bug", "what": "W", "predicted": "P"},
                session_id="s-author",
                task_id="t1",
            )
        )
        pid = rec["problem_id"]

        # Another session reuses the skill.
        plugin._on_pre_api_request(session_id="s-reuser", task_id="t2", model="qwen-coder", provider="qwen")
        plugin._on_skill_lifecycle(action="loaded", skill_name="hard-skill", session_id="s-reuser")

        # Reuser without outcome_notes is rejected for fixed.
        v_no_notes = json.loads(
            plugin._handle_sim_tool(
                {"action": "verify", "problem_id": pid, "observed": "fixed", "outcome_notes": "   "},
                session_id="s-reuser",
                task_id="t2",
            )
        )
        self.assertFalse(v_no_notes["success"])

        # Reuser marks missed (allowed), then tries to overwrite missed -> fixed via explicit attempt_idx -> REJECTED.
        v_miss = json.loads(
            plugin._handle_sim_tool(
                {"action": "verify", "problem_id": pid, "observed": "missed"},
                session_id="s-reuser",
                task_id="t2",
            )
        )
        self.assertTrue(v_miss["success"])
        v_overwrite = json.loads(
            plugin._handle_sim_tool(
                {"action": "verify", "problem_id": pid, "attempt_idx": 1, "observed": "fixed", "outcome_notes": "nope"},
                session_id="s-reuser",
                task_id="t2",
            )
        )
        self.assertFalse(v_overwrite["success"])

        # Human /sim verify CAN still override.
        out = plugin._handle_slash(f"verify {pid} 1 fixed human override")
        self.assertIn("-> fixed", out)

        # Fresh attempt: an author session WITH independent reuse evidence (reused_session_id !=
        # author) may verify — a background-review fork shares the parent's session_id, so session
        # identity alone cannot block it. Without reuse the same call is rejected.
        rec2 = json.loads(
            plugin._handle_sim_tool(
                {"action": "record", "skill": "hard-skill", "root_cause": "Bug 2", "what": "W2", "predicted": "P2"},
                session_id="s-author",
                task_id="t1",
            )
        )
        pid2 = rec2["problem_id"]
        v_no_reuse = json.loads(
            plugin._handle_sim_tool(
                {"action": "verify", "problem_id": pid2, "observed": "fixed", "outcome_notes": "self"},
                session_id="s-author",
                task_id="t1",
            )
        )
        self.assertFalse(v_no_reuse["success"])
        plugin._on_skill_lifecycle(action="loaded", skill_name="hard-skill", session_id="s-reuser")
        v_author = json.loads(
            plugin._handle_sim_tool(
                {"action": "verify", "problem_id": pid2, "observed": "fixed", "outcome_notes": "reused in s-reuser"},
                session_id="s-author",
                task_id="t1",
            )
        )
        self.assertTrue(v_author["success"])

        # Same-session reuse flag (reused_session_id == author) is still rejected even if flag is set.
        rec3 = json.loads(
            plugin._handle_sim_tool(
                {"action": "record", "skill": "hard-skill", "root_cause": "Bug 3", "what": "W3", "predicted": "P3"},
                session_id="s-author",
                task_id="t1",
            )
        )
        pid3 = rec3["problem_id"]
        raw_state = json.loads(self.store.store_path.read_text(encoding="utf-8"))
        for p in raw_state["problems"]:
            if p["id"] == pid3:
                p["attempts"][0]["reused_after_patch"] = True
                p["attempts"][0]["reused_session_id"] = "s-author"
        self.store.store_path.write_text(json.dumps(raw_state), encoding="utf-8")
        v_same_reuse = json.loads(
            plugin._handle_sim_tool(
                {"action": "verify", "problem_id": pid3, "observed": "fixed", "outcome_notes": "fake reuse"},
                session_id="s-author",
                task_id="t1",
            )
        )
        self.assertFalse(v_same_reuse["success"])

    def test_lifecycle_empty_sid_task_id_fallback_and_curator_ignored(self) -> None:
        """Empty identity fails closed, curator platform is ignored, task_id fallback works."""
        r = self.store.record_attempt(
            skill="life-skill", root_cause="Bug", what="W", predicted="P", model="m1", session_id="s-author"
        )
        pid = r["problem_id"]

        # Empty session_id AND task_id -> fails closed.
        plugin._on_skill_lifecycle(action="loaded", skill_name="life-skill", session_id="", task_id="")
        self.assertFalse(self.store.query(problem_id=pid)[0]["attempts"][0]["reused_after_patch"])

        # Curator session load -> ignored.
        plugin._on_pre_api_request(
            session_id="s-curator", task_id="t-cur", model="m2", provider="p2", platform="curator"
        )
        plugin._on_skill_lifecycle(action="loaded", skill_name="life-skill", session_id="s-curator", task_id="t-cur")
        self.assertFalse(self.store.query(problem_id=pid)[0]["attempts"][0]["reused_after_patch"])

        # /<skill> or cron load passes task_id without session_id -> counts as cross-session reuse.
        plugin._on_skill_lifecycle(action="loaded", skill_name="life-skill", session_id="", task_id="s-cron-2")
        att = self.store.query(problem_id=pid)[0]["attempts"][0]
        self.assertTrue(att["reused_after_patch"])
        self.assertEqual(att["reused_session_id"], "s-cron-2")

    def test_merge_human_only_create_guarded_and_session_scoped_autocapture(self) -> None:
        """LLM cannot call merge; `create` is guarded; auto-capture splits by session; delete in schema."""
        props = plugin._SIM_TOOL_SCHEMA["parameters"]["properties"]
        self.assertNotIn("merge", props["action"]["enum"])
        self.assertIn("delete", props["edit_action"]["description"])

        res_merge = json.loads(plugin._handle_sim_tool({"action": "merge", "source_id": "P2", "target_id": "P1"}))
        self.assertFalse(res_merge["success"])
        self.assertIn("/sim merge", res_merge["error"])

        # Auto-capture in two different sessions -> two distinct synthetic problems.
        for sid in ("sess-1", "sess-2"):
            plugin._on_post_tool_call(
                tool_name="skill_manage",
                args={"action": "patch", "name": "auto-sk", "old_string": "a", "new_string": "b"},
                result='{"success": true}',
                status="ok",
                session_id=sid,
                task_id="t",
            )
        auto_probs = self.store.query(skill="auto-sk")
        self.assertEqual(len(auto_probs), 2)
        self.assertNotEqual(auto_probs[0]["root_cause"], auto_probs[1]["root_cause"])

        # `create` is guarded on a blocked skill, allowed on a fresh skill.
        for i in range(6):
            self.store.record_attempt(
                skill="pending-sk", root_cause=f"R{i}", what="W", predicted="P", model="m1", session_id=f"sp-{i}"
            )
        plugin._on_pre_api_request(session_id="s-check", task_id="t1", model="m1", provider="p1")
        dec_create = plugin._on_pre_tool_call(
            tool_name="skill_manage",
            args={"action": "create", "name": "pending-sk"},
            session_id="s-check",
            task_id="t1",
        )
        self.assertIsNotNone(dec_create)
        self.assertEqual(dec_create["action"], "block")
        self.assertIn("unverified pending", dec_create["message"])

        dec_fresh = plugin._on_pre_tool_call(
            tool_name="skill_manage",
            args={"action": "create", "name": "brand-new-skill"},
            session_id="s-check",
            task_id="t1",
        )
        self.assertIsNone(dec_fresh)

    def test_slash_commands_and_status_model_display(self) -> None:
        """/sim status shows guarded model; /sim list, pending, show, merge, unlock all work."""
        r1 = self.store.record_attempt(
            skill="slash-sk", root_cause="Root 1", what="W1", predicted="P1", model="deepseek-flash", session_id="s1"
        )
        for i in range(3):
            if i > 0:
                r1 = self.store.record_attempt(
                    skill="slash-sk", problem_id="P1", what=f"W{i + 1}", predicted="P", model="deepseek-flash", session_id=f"s{i}"
                )
            self.store.verify_attempt(
                problem_id="P1", attempt_idx=r1["attempt"]["idx"], observed="missed", manual=True
            )
        r2 = self.store.record_attempt(
            skill="slash-sk", root_cause="Root 2", what="Pending W", predicted="P2", model="qwen-coder", session_id="s9"
        )

        status_out = plugin._handle_slash("status")
        self.assertIn("slash-sk: consecutive_failures (3/3, model=deepseek-flash)", status_out)
        self.assertIn("P1", plugin._handle_slash("list slash-sk"))
        self.assertIn("P2#1", plugin._handle_slash("pending"))
        self.assertIn("Root 1", plugin._handle_slash("show P1"))
        merge_out = plugin._handle_slash(f"merge {r2['problem_id']} P1")
        self.assertIn("Merged P2 -> P1", merge_out)
        unlock_out = plugin._handle_slash("unlock slash-sk")
        self.assertIn("Unlocked loop guard", unlock_out)
        self.assertNotIn("Loop-guarded:", plugin._handle_slash("status"))

    def test_label_style_problem_id_skill_inference_and_duplicate_record(self) -> None:
        """Agents inventing ids like `P-growbar-labels`, omitting `skill`, or double-sending a record."""
        # 1) Unknown label-style id WITH root_cause opens a new problem and reports a warning.
        res = self.store.record_attempt(
            skill="html-data-report",
            problem_id="P-growbar-labels",
            root_cause="Value label overlaps the bar",
            what="Move value out of the track",
            predicted="No overlap",
            model="deepseek-flash",
            session_id="s-a",
        )
        self.assertEqual(res["problem_id"], "P1")
        self.assertIn("P-growbar-labels", res["warning"])
        self.assertIn("opened new problem P1", res["warning"])

        # 2) Existing id without `skill` infers the skill from the problem.
        res2 = self.store.record_attempt(
            problem_id="P1",
            root_cause="Value label overlaps the bar",
            what="Second tweak",
            predicted="Still fine",
            model="deepseek-flash",
            session_id="s-a",
        )
        self.assertEqual(res2["attempt"]["skill"], "html-data-report")

        # 3) Unknown id WITHOUT root_cause errors with the real ids listed.
        with self.assertRaises(ValueError) as ctx:
            self.store.record_attempt(
                skill="html-data-report",
                problem_id="P-nope",
                what="W",
                predicted="P",
            )
        self.assertIn("Known ids: P1", str(ctx.exception))

        # 4) The identical pending record re-sent in the same session is not double-counted.
        before = sum(len(p["attempts"]) for p in self.store.query(skill="html-data-report"))
        dup = self.store.record_attempt(
            skill="html-data-report",
            problem_id="P1",
            root_cause="Value label overlaps the bar",
            what="Second tweak",
            predicted="Still fine",
            model="deepseek-flash",
            session_id="s-a",
        )
        self.assertTrue(dup.get("duplicate"))
        after = sum(len(p["attempts"]) for p in self.store.query(skill="html-data-report"))
        self.assertEqual(before, after)

        # 5) The explicit-record token is keyed to the inferred skill, so post_tool_call consumes it.
        plugin._recent_explicit_records.clear()
        out = json.loads(
            plugin._handle_sim_tool(
                {
                    "action": "record",
                    "problem_id": "P1",
                    "what": "Third tweak",
                    "predicted": "Fine",
                },
                session_id="s-b",
                model="deepseek-flash",
            )
        )
        self.assertTrue(out["success"])
        plugin._on_post_tool_call(
            tool_name="skill_manage",
            args={"action": "patch", "name": "html-data-report", "old_string": "a", "new_string": "b"},
            result='{"success": true}',
            status="ok",
            session_id="s-b",
        )
        self.assertEqual(len(self.store.query(skill="html-data-report")[0]["attempts"]), 3)

    def test_duplicate_record_does_not_queue_second_token(self) -> None:
        """A deduplicated record must not enqueue a second explicit-record token."""
        plugin._on_pre_api_request(session_id="s-dup-ok", task_id="t1", model="deepseek-flash", provider="deepseek")
        payload = {
            "action": "record",
            "skill": "dup-tok-skill",
            "root_cause": "Label clipped",
            "what": "Increase padding",
            "predicted": "No clipping",
        }
        first = json.loads(plugin._handle_sim_tool(payload, session_id="s-dup-ok", task_id="t1"))
        second = json.loads(plugin._handle_sim_tool(payload, session_id="s-dup-ok", task_id="t1"))
        self.assertTrue(first["success"])
        self.assertTrue(second["success"])
        self.assertTrue(second.get("duplicate"))
        self.assertEqual(len(plugin._recent_explicit_records[("s-dup-ok", "dup-tok-skill")]), 1)

        # First skill_manage succeeds and consumes the sole token; the next unrecorded patch auto-captures.
        plugin._on_post_tool_call(
            tool_name="skill_manage",
            args={"action": "patch", "name": "dup-tok-skill", "old_string": "a", "new_string": "b"},
            result='{"success": true}',
            status="ok",
            session_id="s-dup-ok",
            task_id="t1",
        )
        self.assertNotIn(("s-dup-ok", "dup-tok-skill"), plugin._recent_explicit_records)
        plugin._on_post_tool_call(
            tool_name="skill_manage",
            args={"action": "patch", "name": "dup-tok-skill", "old_string": "c", "new_string": "d"},
            result='{"success": true}',
            status="ok",
            session_id="s-dup-ok",
            task_id="t1",
        )
        total = sum(len(p["attempts"]) for p in self.store.query(skill="dup-tok-skill"))
        self.assertEqual(total, 2)

        # Same check when the following skill_manage FAILS: rolls back the attempt and leaves no stray token.
        plugin._on_pre_api_request(session_id="s-dup-fail", task_id="t1", model="deepseek-flash", provider="deepseek")
        fail_payload = {
            "action": "record",
            "skill": "dup-fail-skill",
            "root_cause": "Bad selector",
            "what": "Fix selector",
            "predicted": "Matches element",
        }
        plugin._handle_sim_tool(fail_payload, session_id="s-dup-fail", task_id="t1")
        dup_fail = json.loads(plugin._handle_sim_tool(fail_payload, session_id="s-dup-fail", task_id="t1"))
        self.assertTrue(dup_fail.get("duplicate"))
        self.assertEqual(len(plugin._recent_explicit_records[("s-dup-fail", "dup-fail-skill")]), 1)

        plugin._on_post_tool_call(
            tool_name="skill_manage",
            args={"action": "patch", "name": "dup-fail-skill", "old_string": "miss", "new_string": "x"},
            result='{"success": false, "error": "old_string not found"}',
            status="ok",
            session_id="s-dup-fail",
            task_id="t1",
        )
        self.assertEqual(self.store.query(skill="dup-fail-skill"), [])
        self.assertNotIn(("s-dup-fail", "dup-fail-skill"), plugin._recent_explicit_records)

        plugin._on_post_tool_call(
            tool_name="skill_manage",
            args={"action": "patch", "name": "dup-fail-skill", "old_string": "real", "new_string": "fixed"},
            result='{"success": true}',
            status="ok",
            session_id="s-dup-fail",
            task_id="t1",
        )
        entries = self.store.query(skill="dup-fail-skill")
        self.assertEqual(sum(len(p["attempts"]) for p in entries), 1)
        self.assertTrue(entries[0]["attempts"][0]["auto_captured"])

    def test_unknown_problem_id_matched_existing_root_cause_warning_and_merged_dedup(self) -> None:
        """Missing label-style id matching an existing root_cause warns accurately, including on duplicate."""
        r1 = self.store.record_attempt(
            skill="html-data-report",
            root_cause="Axis label clipped",
            what="Add margin",
            predicted="Readable",
            model="m1",
            session_id="s-match",
        )
        self.assertEqual(r1["problem_id"], "P1")

        # Different label-style id with same root_cause (normalized) matches P1 instead of opening P2.
        r2 = self.store.record_attempt(
            skill="html-data-report",
            problem_id="P-axis-clip",
            root_cause="  axis label clipped.  ",
            what="Widen SVG viewBox",
            predicted="No clip",
            model="m1",
            session_id="s-match",
        )
        self.assertEqual(r2["problem_id"], "P1")
        self.assertIn("P-axis-clip", r2["warning"])
        self.assertIn("matched existing problem P1 by root_cause", r2["warning"])
        self.assertNotIn("opened", r2["warning"])
        self.assertEqual(len(self.store.query(skill="html-data-report")), 1)

        # Re-sending the same call returns duplicate=True and preserves the accurate warning.
        r2_dup = self.store.record_attempt(
            skill="html-data-report",
            problem_id="P-axis-clip",
            root_cause="  axis label clipped.  ",
            what="Widen SVG viewBox",
            predicted="No clip",
            model="m1",
            session_id="s-match",
        )
        self.assertTrue(r2_dup.get("duplicate"))
        self.assertIn("matched existing problem P1 by root_cause", r2_dup["warning"])

        # Merged root cause also deduplicates cleanly.
        r3 = self.store.record_attempt(
            skill="html-data-report",
            root_cause="Overflow hides bar value",
            what="Move label outside",
            predicted="Visible",
            model="m1",
            session_id="s-merge",
        )
        self.store.merge_problems(r3["problem_id"], "P1")
        m1 = self.store.record_attempt(
            skill="html-data-report",
            root_cause="Overflow hides bar value",
            what="Double check placement",
            predicted="Visible",
            model="m1",
            session_id="s-m2",
        )
        m2 = self.store.record_attempt(
            skill="html-data-report",
            root_cause="Overflow hides bar value",
            what="Double check placement",
            predicted="Visible",
            model="m1",
            session_id="s-m2",
        )
        self.assertFalse(m1.get("duplicate", False))
        self.assertTrue(m2.get("duplicate"))

    def test_multi_skill_problem_requires_explicit_skill_and_schema_hint(self) -> None:
        """Multi-skill problems refuse to guess skills[0]; schema clarifies P<n> IDs."""
        desc = plugin._SIM_TOOL_SCHEMA["parameters"]["properties"]["problem_id"]["description"]
        self.assertIn("P<n>", desc)
        self.assertIn("action='read'", desc)

        self.store.record_attempt(
            skill="html-data-report",
            root_cause="Shared layout bug",
            what="Initial fix",
            predicted="Better",
            model="m1",
            session_id="s-1",
        )
        self.store.record_attempt(
            skill="ofm-connectors",
            problem_id="P1",
            what="Second skill fix",
            predicted="Better",
            model="m1",
            session_id="s-2",
        )
        with self.assertRaises(ValueError) as ctx:
            self.store.record_attempt(
                problem_id="P1",
                what="Ambiguous edit",
                predicted="?",
                model="m1",
                session_id="s-3",
            )
        msg = str(ctx.exception)
        self.assertIn("multi-skill", msg)
        self.assertIn("html-data-report", msg)
        self.assertIn("ofm-connectors", msg)

        explicit = self.store.record_attempt(
            skill="ofm-connectors",
            problem_id="P1",
            what="Explicit edit",
            predicted="Works",
            model="m1",
            session_id="s-3",
        )
        self.assertEqual(explicit["attempt"]["skill"], "ofm-connectors")

    def test_no_false_dedup_for_autocapture_empty_session_or_distinct_root_cause(self) -> None:
        """auto_captured=True, empty session_id, and distinct root_cause are never falsely deduped."""
        # 1) auto_captured=True is never deduped against an earlier explicit OR auto-captured attempt.
        self.store.record_attempt(
            skill="sk-auto",
            root_cause="RC",
            what="Same edit",
            predicted="P",
            model="m1",
            session_id="s-1",
            auto_captured=False,
        )
        a1 = self.store.record_attempt(
            skill="sk-auto",
            root_cause="RC",
            what="Same edit",
            predicted="P",
            model="m1",
            session_id="s-1",
            auto_captured=True,
        )
        a2 = self.store.record_attempt(
            skill="sk-auto",
            root_cause="RC",
            what="Same edit",
            predicted="P",
            model="m1",
            session_id="s-1",
            auto_captured=True,
        )
        self.assertFalse(a1.get("duplicate", False))
        self.assertFalse(a2.get("duplicate", False))
        self.assertEqual(len(self.store.query(skill="sk-auto")[0]["attempts"]), 3)

        # 2) Empty session_id is never deduped.
        e1 = self.store.record_attempt(
            skill="sk-empty",
            root_cause="RC",
            what="Same edit",
            predicted="P",
            model="m1",
            session_id="",
        )
        e2 = self.store.record_attempt(
            skill="sk-empty",
            root_cause="RC",
            what="Same edit",
            predicted="P",
            model="m1",
            session_id="",
        )
        self.assertFalse(e1.get("duplicate", False))
        self.assertFalse(e2.get("duplicate", False))
        self.assertEqual(len(self.store.query(skill="sk-empty")[0]["attempts"]), 2)

        # 3) Explicit problem_id with a distinct root_cause is not falsely deduped.
        d1 = self.store.record_attempt(
            skill="sk-rc",
            root_cause="Cause alpha",
            what="Tighten rule",
            predicted="P",
            model="m1",
            session_id="s-rc",
        )
        d2 = self.store.record_attempt(
            skill="sk-rc",
            problem_id=d1["problem_id"],
            root_cause="Cause beta",
            what="Tighten rule",
            predicted="P",
            model="m1",
            session_id="s-rc",
        )
        self.assertFalse(d2.get("duplicate", False))
        self.assertEqual(len(self.store.query(skill="sk-rc")[0]["attempts"]), 2)

        # 4) verify_attempt unknown problem_id hints real format and scopes Known ids to skill when given.
        with self.assertRaises(ValueError) as ctx:
            self.store.verify_attempt(
                problem_id="P-missing",
                observed="missed",
                skill="sk-rc",
                manual=True,
            )
        self.assertIn("Ids look like P1, P2, ...", str(ctx.exception))
        self.assertIn(f"Known ids: {d1['problem_id']}.", str(ctx.exception))

    def test_transform_tool_result_nudges_json_and_plain_after_lifecycle_reuse(self) -> None:
        """skill_view injects [SIM] nudge into JSON content (preserving valid JSON) and plain text."""
        rec = self.store.record_attempt(
            skill="html-data-report",
            root_cause="Legend overlaps chart",
            what="Reserve bottom padding",
            predicted="Legend renders cleanly below bars",
            model="m1",
            session_id="sess-author",
        )
        pid = rec["problem_id"]

        # Same-session skill_view: on_skill_lifecycle does not mark reuse -> transform returns None
        # and does not consume the per-session dedup slot.
        plugin._on_skill_lifecycle(action="loaded", skill_name="html-data-report", session_id="sess-author", task_id="t1")
        raw_json = json.dumps(
            {
                "success": True,
                "name": "html-data-report",
                "content": "# Skill body — unicode check ✓",
                "linked_files": {"references": ["references/layout.md"]},
            },
            ensure_ascii=False,
        )
        self.assertIsNone(
            plugin._on_transform_tool_result(
                tool_name="skill_view",
                args={"name": "category/html-data-report"},
                result=raw_json,
                status="ok",
                session_id="sess-author",
                task_id="t1",
            )
        )

        # Cross-session skill_view: bump_use -> on_skill_lifecycle("loaded") runs BEFORE transform_tool_result.
        plugin._on_skill_lifecycle(action="loaded", skill_name="html-data-report", session_id="sess-user", task_id="t2")
        transformed = plugin._on_transform_tool_result(
            tool_name="skill_view",
            args={"name": "category/html-data-report"},
            result=raw_json,
            status="ok",
            session_id="sess-user",
            task_id="t2",
        )
        self.assertIsInstance(transformed, str)
        parsed = json.loads(transformed)
        self.assertTrue(parsed["success"])
        self.assertEqual(parsed["name"], "html-data-report")
        self.assertEqual(parsed["linked_files"], {"references": ["references/layout.md"]})
        self.assertIn("# Skill body — unicode check ✓", parsed["content"])
        self.assertIn("[SIM] Skill 'html-data-report' has 1 reused pending patch(es)", parsed["content"])
        self.assertIn(f"{pid}#1: Legend renders cleanly below bars", parsed["content"])

        # Second skill_view for same (session, skill) is deduped -> returns None.
        self.assertIsNone(
            plugin._on_transform_tool_result(
                tool_name="skill_view",
                args={"name": "html-data-report"},
                result=raw_json,
                status="ok",
                session_id="sess-user",
                task_id="t2",
            )
        )

        # Another skill in the same session still gets its own nudge.
        rec2 = self.store.record_attempt(
            skill="other-skill",
            root_cause="Missing flag",
            what="Add --json",
            predicted="Outputs valid JSON",
            model="m1",
            session_id="sess-author",
        )
        plugin._on_skill_lifecycle(action="loaded", skill_name="other-skill", session_id="sess-user", task_id="t2")
        other_out = plugin._on_transform_tool_result(
            tool_name="skill_view",
            args={"name": "other-skill"},
            result=json.dumps({"success": True, "name": "other-skill", "content": "# Other"}),
            status="ok",
            session_id="sess-user",
            task_id="t2",
        )
        self.assertIsInstance(other_out, str)
        self.assertIn(f"{rec2['problem_id']}#1: Outputs valid JSON", json.loads(other_out)["content"])

        # on_session_finalize clears the dedup cache so a fresh open of that session can nudge again (plain text path).
        plugin._on_session_finalize(session_id="sess-user")
        plain = plugin._on_transform_tool_result(
            tool_name="skill_view",
            args={"name": "category/html-data-report"},
            result="# Plain text skill content",
            status="ok",
            session_id="sess-user",
            task_id="t2",
        )
        self.assertIsInstance(plain, str)
        self.assertTrue(plain.startswith("# Plain text skill content\n\n[SIM]"))
        self.assertIn(f"{pid}#1: Legend renders cleanly below bars", plain)

    def test_transform_tool_result_filters_non_targets_and_dedup_stubs(self) -> None:
        """No nudge on non-skill_view, file_path sub-reads, dedup stubs, curator, errors, empty sid, or unverified reuse."""
        self.store.record_attempt(
            skill="ofm-connectors",
            root_cause="Timeout too short",
            what="Raise timeout",
            predicted="No spurious timeout",
            model="m1",
            session_id="sess-author",
        )
        plugin._on_skill_lifecycle(action="loaded", skill_name="ofm-connectors", session_id="sess-reuse", task_id="t1")
        ok_json = json.dumps({"success": True, "name": "ofm-connectors", "content": "# Body"})

        # Non-skill_view tool
        self.assertIsNone(
            plugin._on_transform_tool_result(
                tool_name="read_file", args={"name": "ofm-connectors"}, result=ok_json, session_id="sess-1"
            )
        )
        # file_path sub-read (does not burn dedup slot for sess-1)
        self.assertIsNone(
            plugin._on_transform_tool_result(
                tool_name="skill_view",
                args={"name": "ofm-connectors", "file_path": "references/api.md"},
                result=ok_json,
                session_id="sess-1",
            )
        )
        # Linked-file response payload carrying "file"
        linked_json = json.dumps(
            {"success": True, "name": "ofm-connectors", "file": "references/api.md", "content": "# Ref"}
        )
        self.assertIsNone(
            plugin._on_transform_tool_result(
                tool_name="skill_view", args={"name": "ofm-connectors"}, result=linked_json, session_id="sess-1"
            )
        )
        # Repeat-view dedup stub from tools/skills_tool_dedup.py (does not burn dedup slot)
        dedup_stub = json.dumps(
            {
                "success": True,
                "status": "unchanged",
                "name": "ofm-connectors",
                "file": "SKILL.md",
                "dedup": True,
                "content_returned": False,
                "message": "Skill content unchanged since it was loaded earlier",
            }
        )
        self.assertIsNone(
            plugin._on_transform_tool_result(
                tool_name="skill_view", args={"name": "ofm-connectors"}, result=dedup_stub, session_id="sess-1"
            )
        )
        # Curator platform (both explicit session_id and task_id-only fallback)
        plugin._on_pre_api_request(session_id="sess-cur", task_id="tc", model="m1", platform="curator")
        self.assertIsNone(
            plugin._on_transform_tool_result(
                tool_name="skill_view",
                args={"name": "ofm-connectors"},
                result=ok_json,
                session_id="sess-cur",
                task_id="tc",
            )
        )
        plugin._on_pre_api_request(session_id="", task_id="tc-only", model="m1", platform="curator")
        self.assertIsNone(
            plugin._on_transform_tool_result(
                tool_name="skill_view",
                args={"name": "ofm-connectors"},
                result=ok_json,
                session_id="",
                task_id="tc-only",
            )
        )
        # Error JSON results, malformed JSON, error status, and error_type
        for bad_res in (
            json.dumps({"success": False, "error": "Skill not found"}),
            json.dumps({"error": "Blocked by policy"}),
            '{"success": true, "content": "truncated',
            "",
            "   ",
        ):
            self.assertIsNone(
                plugin._on_transform_tool_result(
                    tool_name="skill_view", args={"name": "ofm-connectors"}, result=bad_res, session_id="sess-1"
                )
            )
        self.assertIsNone(
            plugin._on_transform_tool_result(
                tool_name="skill_view", args={"name": "ofm-connectors"}, result=ok_json, status="error", session_id="sess-1"
            )
        )
        self.assertIsNone(
            plugin._on_transform_tool_result(
                tool_name="skill_view",
                args={"name": "ofm-connectors"},
                result=ok_json,
                error_type="tool_error",
                session_id="sess-1",
            )
        )
        # Empty session_id and task_id
        self.assertIsNone(
            plugin._on_transform_tool_result(
                tool_name="skill_view", args={"name": "ofm-connectors"}, result=ok_json, session_id="", task_id=""
            )
        )
        # Skill with no reused_pending attempts
        self.assertIsNone(
            plugin._on_transform_tool_result(
                tool_name="skill_view",
                args={"name": "clean-skill"},
                result=json.dumps({"success": True, "name": "clean-skill", "content": "# Clean"}),
                session_id="sess-1",
            )
        )
        # None of the filtered calls above consumed sess-1's dedup slot -> real main view now nudges!
        real_out = plugin._on_transform_tool_result(
            tool_name="skill_view",
            args={"name": "ofm-connectors", "file_path": None},
            result=ok_json,
            status="ok",
            session_id="sess-1",
        )
        self.assertIsInstance(real_out, str)
        self.assertIn("[SIM]", json.loads(real_out)["content"])

        # Legacy/forged state with reused_after_patch=True but missing or same-author reused_session_id is ignored.
        state = self.store.load()
        state["problems"].append(
            {
                "id": "P99",
                "root_cause": "Forged",
                "skills": ["forged-skill"],
                "attempts": [
                    {
                        "idx": 1,
                        "ts": "2027-01-01T00:00:00+00:00",
                        "skill": "forged-skill",
                        "session_id": "s-same",
                        "reused_after_patch": True,
                        "reused_session_id": "s-same",
                        "observed": "pending",
                        "predicted": "Should not appear",
                    },
                    {
                        "idx": 2,
                        "ts": "2027-01-01T00:00:01+00:00",
                        "skill": "forged-skill",
                        "session_id": "s-same",
                        "reused_after_patch": True,
                        "reused_session_id": "",
                        "observed": "pending",
                        "predicted": "Should not appear either",
                    },
                ],
            }
        )
        store_mod._atomic_write_json(self.store.store_path, state)
        self.assertIsNone(
            plugin._on_transform_tool_result(
                tool_name="skill_view",
                args={"name": "forged-skill"},
                result=json.dumps({"success": True, "name": "forged-skill", "content": "# Forged"}),
                session_id="sess-2",
            )
        )

    def test_transform_tool_result_caps_at_five_truncates_and_fails_open(self) -> None:
        """At most 5 most recent reused_pending items are shown (capped at 120 chars), task_id fallback & fail-open work."""
        long_pred = "X" * 200
        for i in range(1, 8):
            self.store.record_attempt(
                skill="busy-skill",
                root_cause=f"Cause {i}",
                what=f"Fix {i}",
                predicted=f"Pred-{i}\n  " + long_pred,
                model="m1",
                session_id=f"sess-author-{i}",
            )
        plugin._on_skill_lifecycle(action="loaded", skill_name="busy-skill", session_id="", task_id="task-verifier")

        raw = json.dumps({"success": True, "name": "busy-skill", "content": "# Busy"})
        out = plugin._on_transform_tool_result(
            tool_name="skill_view",
            args={"name": "busy-skill"},
            result=raw,
            status="ok",
            session_id="",
            task_id="task-verifier",
        )
        self.assertIsInstance(out, str)
        content = json.loads(out)["content"]
        self.assertIn("7 reused pending patch(es) ready for verification (showing 5 most recent)", content)
        self.assertNotIn("P1#1:", content)
        self.assertNotIn("P2#1:", content)
        for i in range(3, 8):
            self.assertIn(f"P{i}#1: Pred-{i} ", content)
        bullet_lines = [ln for ln in content.splitlines() if ln.strip().startswith("- P")]
        self.assertEqual(len(bullet_lines), 5)
        for ln in bullet_lines:
            pred_part = ln.split(": ", 1)[1]
            self.assertLessEqual(len(pred_part), 120)
            self.assertTrue(pred_part.endswith("..."))

        # Fail-open if store.load() raises an unexpected exception.
        orig_get_store = plugin._get_store
        try:
            def _boom():
                raise OSError("simulated disk error")

            plugin._get_store = _boom
            self.assertIsNone(
                plugin._on_transform_tool_result(
                    tool_name="skill_view",
                    args={"name": "busy-skill"},
                    result=raw,
                    status="ok",
                    session_id="sess-fresh",
                )
            )
        finally:
            plugin._get_store = orig_get_store

        # register(ctx) wires transform_tool_result alongside all existing hooks.
        hooks: dict[str, object] = {}

        class _DummyCtx:
            def register_tool(self, **_kw):
                pass

            def register_command(self, *_a, **_kw):
                pass

            def register_system_prompt_section(self, *_a, **_kw):
                pass

            def register_hook(self, name, cb):
                hooks[name] = cb

        plugin.register(_DummyCtx())
        self.assertIs(hooks.get("transform_tool_result"), plugin._on_transform_tool_result)


if __name__ == "__main__":
    unittest.main()
