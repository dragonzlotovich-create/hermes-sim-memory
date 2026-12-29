"""Unit and integration tests for the sim-memory Hermes plugin."""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

PLUGIN_DIR = Path(__file__).resolve().parent.parent


def _load_plugin_pkg():
    pkg_name = "sim_memory_test_pkg"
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


class SimMemoryTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmpdir.name)
        plugin._plugin_cfg.clear()
        plugin._plugin_cfg["base_dir"] = self.tmp_path
        plugin._plugin_cfg["max_consecutive_failures"] = 3
        plugin._plugin_cfg["max_pending_unverified"] = 6
        with plugin._state_lock:
            plugin._session_models.clear()
            plugin._thread_models.clear()
            plugin._recent_explicit_records.clear()
        self.store = store_mod.SimStore(base_dir=self.tmp_path)

    def tearDown(self) -> None:
        plugin._plugin_cfg.clear()
        self._tmpdir.cleanup()

    def test_deterministic_root_cause_merge_and_aliases(self) -> None:
        r1 = self.store.record_attempt(
            skill="cisco-anyconnect-vpn",
            root_cause="Route table not ready after connect",
            what="Wait 2s before curl check",
            predicted="curl succeeds on first try",
            model="claude-opus-5.5",
        )
        r2 = self.store.record_attempt(
            skill="cisco-anyconnect-vpn",
            root_cause="  route   table NOT ready after connect ",
            what="Poll ip route instead of sleep",
            predicted="No race on slow VPN handshake",
            model="gemini-3.8-flash",
        )
        self.assertEqual(r1["problem_id"], "P1")
        self.assertEqual(r2["problem_id"], "P1")
        self.assertEqual(r2["attempt"]["idx"], 2)

        r3 = self.store.record_attempt(
            skill="cisco-anyconnect-vpn",
            root_cause="VPN DNS missing after tunnel up",
            what="Check resolvectl status",
            predicted="DNS resolves corporate hosts",
            model="gemini-3.8-flash",
        )
        self.assertEqual(r3["problem_id"], "P2")

        merged = self.store.merge_problems("P2", "P1")
        self.assertEqual(merged, {"merged": "P2", "into": "P1", "total_attempts": 3})

        found = self.store.query(problem_id="P2")
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0]["id"], "P1")
        self.assertEqual(len(found[0]["attempts"]), 3)

    def test_churn_guard_consecutive_failures_and_unlock(self) -> None:
        for i in range(3):
            res = self.store.record_attempt(
                skill="vps-fleet-monitoring",
                problem_id="P1" if i > 0 else None,
                root_cause="SSH timeout on worker host" if i == 0 else None,
                what=f"Fix attempt {i + 1}",
                predicted="SSH connects cleanly",
                model="claude-opus-5.5",
            )
            self.store.verify_attempt(
                problem_id=res["problem_id"],
                attempt_idx=res["attempt"]["idx"],
                observed="missed" if i < 2 else "regressed",
                outcome_notes="Still timed out",
                model="claude-opus-5.5",
            )

        blk = self.store.check_churn_guard("vps-fleet-monitoring", max_consecutive_failures=3)
        self.assertIsNotNone(blk)
        self.assertEqual(blk["reason"], "consecutive_failures")
        self.assertEqual(blk["count"], 3)

        patch_decision = plugin._on_pre_tool_call(
            tool_name="skill_manage",
            args={"operations": [{"action": "patch", "name": "networking/vps-fleet-monitoring"}]},
            session_id="s1",
        )
        self.assertIsNotNone(patch_decision)
        self.assertEqual(patch_decision["action"], "block")
        self.assertIn("P1", patch_decision["message"])

        create_decision = plugin._on_pre_tool_call(
            tool_name="skill_manage",
            args={"operations": [{"action": "create", "name": "vps-fleet-monitoring"}]},
            session_id="s1",
        )
        self.assertIsNone(create_decision)

        self.store.unlock_skill("vps-fleet-monitoring", reason="switching strategy")
        self.assertIsNone(self.store.check_churn_guard("vps-fleet-monitoring", max_consecutive_failures=3))
        self.assertIsNone(
            plugin._on_pre_tool_call(
                tool_name="skill_manage",
                args={"operations": [{"action": "patch", "name": "vps-fleet-monitoring"}]},
                session_id="s1",
            )
        )

    def test_post_tool_call_auto_capture_and_dedup(self) -> None:
        plugin._on_pre_llm_call(session_id="sess-42", model="gemini-3.8-flash", provider="google")

        plugin._on_post_tool_call(
            tool_name="skill_manage",
            args={
                "operations": [
                    {
                        "action": "patch",
                        "name": "software-development/test-driven-development",
                        "old_string": "pytest -q",
                        "new_string": "pytest -q --tb=short",
                    }
                ]
            },
            result='{"success": true}',
            status="ok",
            session_id="sess-42",
        )
        entries = self.store.query(skill="test-driven-development")
        self.assertEqual(len(entries), 1)
        att = entries[0]["attempts"][0]
        self.assertTrue(att["auto_captured"])
        self.assertEqual(att["model"], "gemini-3.8-flash")
        self.assertEqual(att["observed"], "pending")

        out = json.loads(
            plugin._handle_sim_tool(
                {
                    "action": "record",
                    "skill": "hermes-worker-routes",
                    "root_cause": "Wrong worker fallback",
                    "what": "Pin worker route",
                    "predicted": "No silent fallback",
                },
                session_id="sess-42",
            )
        )
        self.assertTrue(out["success"])
        plugin._on_post_tool_call(
            tool_name="skill_manage",
            args={"action": "patch", "name": "hermes-worker-routes", "old_string": "a", "new_string": "b"},
            result='{"success": true}',
            session_id="sess-42",
        )
        entries_w = self.store.query(skill="hermes-worker-routes")
        self.assertEqual(len(entries_w), 1)
        self.assertEqual(len(entries_w[0]["attempts"]), 1)
        self.assertFalse(entries_w[0]["attempts"][0]["auto_captured"])

    def test_skill_lifecycle_marks_reused_and_slash_commands(self) -> None:
        self.store.record_attempt(
            skill="hermes-worker-routes",
            root_cause="Stale route table",
            what="Updated route list",
            predicted="Correct worker selected",
            model="gpt-6.1-terra",
        )
        plugin._on_skill_lifecycle(
            action="loaded",
            skill_name="hermes-worker-routes",
            reuse_after_patch=True,
            session_id="sess-99",
        )
        pending_text = plugin._handle_slash("pending")
        self.assertIn("REUSED — READY TO VERIFY", pending_text)
        self.assertIn("P1#1", pending_text)

        verify_text = plugin._handle_slash("verify P1 1 fixed worked cleanly on terra")
        self.assertIn("Verified P1#1 -> fixed", verify_text)

        status_text = plugin._handle_slash("status")
        self.assertIn("fixed=1", status_text)
        self.assertIn("pending=0", status_text)

    def test_unverified_pending_streak_blocks_blind_patches(self) -> None:
        for i in range(6):
            self.store.record_attempt(
                skill="noisy-skill",
                root_cause=f"Auto patch {i}",
                what=f"Tweak {i}",
                predicted="Maybe better",
                model="claude-opus-5.5",
                auto_captured=True,
            )
        blk = self.store.check_churn_guard("noisy-skill", max_pending_unverified=6)
        self.assertIsNotNone(blk)
        self.assertEqual(blk["reason"], "unverified_pending_streak")
        decision = plugin._on_pre_tool_call(
            tool_name="skill_manage",
            args={"action": "patch", "name": "noisy-skill"},
        )
        self.assertIsNotNone(decision)
        self.assertEqual(decision["action"], "block")

    def test_no_cross_session_model_leakage(self) -> None:
        import threading

        plugin._on_pre_llm_call(session_id="sess-deepseek", model="deepseek-flash", provider="deepseek")
        seen = {}

        def _other_thread():
            seen["val"] = plugin._lookup_session_model("sess-unknown")

        t = threading.Thread(target=_other_thread)
        t.start()
        t.join()
        self.assertEqual(seen["val"], ("unknown", ""))

    def test_consume_on_use_dedup_does_not_swallow_second_patch(self) -> None:
        plugin._on_pre_llm_call(session_id="sess-55", model="qwen-coder", provider="qwen-auto")
        out = json.loads(
            plugin._handle_sim_tool(
                {
                    "action": "record",
                    "skill": "multi-patch-skill",
                    "root_cause": "First bug",
                    "what": "Fix first bug",
                    "predicted": "First bug gone",
                },
                session_id="sess-55",
            )
        )
        self.assertTrue(out["success"])

        # First patch consumes the explicit record token (no duplicate).
        plugin._on_post_tool_call(
            tool_name="skill_manage",
            args={"action": "patch", "name": "multi-patch-skill", "old_string": "a", "new_string": "b"},
            result='{"success": true}',
            session_id="sess-55",
        )
        # Second patch without a new record MUST be auto-captured.
        plugin._on_post_tool_call(
            tool_name="skill_manage",
            args={"action": "patch", "name": "multi-patch-skill", "old_string": "c", "new_string": "d"},
            result='{"success": true}',
            session_id="sess-55",
        )
        entries = self.store.query(skill="multi-patch-skill")
        total_attempts = sum(len(p["attempts"]) for p in entries)
        self.assertEqual(total_attempts, 2)

    def test_same_session_self_verify_blocked_until_reused(self) -> None:
        res = self.store.record_attempt(
            skill="self-verify-skill",
            root_cause="Flaky step",
            what="Added retry",
            predicted="No more flake",
            model="deepseek-flash",
            session_id="sess-same",
        )
        # Same session without reuse -> rejected.
        with self.assertRaises(ValueError):
            self.store.verify_attempt(
                problem_id=res["problem_id"],
                observed="fixed",
                model="deepseek-flash",
                session_id="sess-same",
            )
        # Cross-session verification by a different model succeeds and flags same_model_verified=False.
        verified = self.store.verify_attempt(
            problem_id=res["problem_id"],
            observed="fixed",
            outcome_notes="Verified on qwen",
            model="qwen-coder",
            session_id="sess-next",
        )
        self.assertEqual(verified["attempt"]["observed"], "fixed")
        self.assertFalse(verified["attempt"]["same_model_verified"])


if __name__ == "__main__":
    unittest.main()
