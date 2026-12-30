"""Unit and regression tests for the sim-memory Hermes plugin (v0.2.1)."""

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
        """Non-manual verify rejects already-verified attempts, author self-verify, and empty notes."""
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

        # Author session STILL cannot self-verify as fixed even though reused_after_patch=True.
        v_author = json.loads(
            plugin._handle_sim_tool(
                {"action": "verify", "problem_id": pid, "observed": "fixed", "outcome_notes": "trust me"},
                session_id="s-author",
                task_id="t1",
            )
        )
        self.assertFalse(v_author["success"])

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


if __name__ == "__main__":
    unittest.main()
