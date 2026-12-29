"""Unit and regression tests for the sim-memory Hermes plugin (v0.2.0)."""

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

        # Explicit record followed by FAILED skill_manage drops token -> later unrecorded patch IS captured.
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
        self.assertEqual(total, 2)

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


if __name__ == "__main__":
    unittest.main()
