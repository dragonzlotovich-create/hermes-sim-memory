# hermes-sim-memory

**Self-Improvement Memory (SIM)** plugin for [Hermes Agent](https://github.com/NousResearch/hermes-agent), inspired by [*Self-Improvement Memory Enables Continual Recursive Self-Improvement* (arXiv:2611.18856)](https://arxiv.org/abs/2611.18856).

Hermes's built-in background reviewer and curator patch skills automatically, but without structured memory of **why** an edit was made, **which model** made it, or **whether it actually worked**. `sim-memory` adds that closed loop.

## What It Does

- **Structured SIM Store (`~/.hermes/plugin-data/sim-memory/sim.json`)**: Groups skill edits by recurring `root_cause`, recording `what`, touched `files`, `model`/`provider` provenance (via `pre_api_request`), pre-evaluation `predicted` fixes, and post-reuse `observed` outcomes (`pending` | `fixed` | `partial` | `missed` | `regressed`) with `same_model_verified` tracking. Corrupt JSON is quarantined to `.corrupt-<timestamp>` instead of silently wiped.
- **`sim_memory` Tool** (`skills` toolset): Lets the agent `read`, `record`, `verify`, and check `status`. Destructive/override actions (`unlock`, `merge`, `force`, rewriting already-verified attempts, and `model` spoofing) are intentionally excluded from the LLM tool.
- **`/sim` Slash Command** (human controls):
  - `/sim status` — aggregate counts, models seen, and loop-guarded skills
  - `/sim list [skill]` — list problems (optionally filtered by skill)
  - `/sim pending` — show attempts awaiting outcome verification
  - `/sim show <P-id>` — full attempt history for a problem (shows `[same-model-verify]` when verified by the same model)
  - `/sim verify <P-id> <idx> <fixed|partial|missed|regressed> [notes]` — manual human verification
  - `/sim merge <source-id> <target-id>` — merge duplicate problems while preserving attempt IDs and merged root causes
  - `/sim unlock <skill>` — human-only loop-guard unlock
- **Model-Aware Anti-Loop Guard (`pre_tool_call`)**: Lock-free snapshot guard blocking all `skill_manage` mutations (`patch`, `edit`, `write_file`, `create`, `remove_file`, `delete`) when the **current model** hits `>= 3` failed/regressed attempts on the same problem, `>= 5` failed/regressed attempts across a skill (paraphrase backstop), or when a skill hits `>= 6` consecutive unverified `pending` patches. Switching to a different model is allowed to retry (CRSI), and a `fixed` outcome from any model resets the failure streak.
- **Auto-Capture Fallback (`post_tool_call`)**: If a skill is mutated without a prior `sim_memory(action="record")`, logs one `pending` attempt per skill per call scoped to `(skill, session_id)` (grouping multi-op batches). If a preceding explicit `record` is followed by a failed, blocked, or `staged: true` call, the unlanded attempt is rolled back.
- **Cross-Session Reuse Guard (`on_skill_lifecycle`)**: Marks `pending` attempts as `REUSED — READY TO VERIFY` only when the skill is loaded in a **subsequent** non-curator session (failing closed on empty identity, preventing same-session self-certification, and requiring `outcome_notes` evidence for `fixed`/`partial`).
- **Static System Prompt Section (`sim-memory`)**: Cache-friendly reminder of the SIM workflow (mentions `tool_call` for Tool Search deferral).

## Installation

### Option 1: Install via Hermes CLI
```bash
hermes plugins install https://github.com/dragonzlotovich-create/hermes-sim-memory
hermes plugins enable sim-memory --no-allow-tool-override
```

### Option 2: Clone into `~/.hermes/plugins/`
```bash
git clone https://github.com/dragonzlotovich-create/hermes-sim-memory ~/.hermes/plugins/sim-memory
hermes plugins validate ~/.hermes/plugins/sim-memory
hermes plugins enable sim-memory --no-allow-tool-override
```

Start a new Hermes session to load the `sim_memory` tool and system prompt section.

## Recommended: Allow Background Review Forks to Call `sim_memory`

Because Hermes defers plugin tools behind Tool Search, background review forks exclude `sim_memory` from their whitelist unless explicitly granted in `~/.hermes/config.yaml`:

```yaml
auxiliary:
  background_review:
    extra_tools:
      - sim_memory
```

## Optional: Tune Guard Thresholds

In `~/.hermes/config.yaml` (under `settings:` so `ctx.get_config()` resolves it):

```yaml
plugins:
  entries:
    sim-memory:
      settings:
        max_consecutive_failures: 3
        max_skill_consecutive_failures: 5
        max_pending_unverified: 6
```

Set either value to `0` to disable that guard.

## Tests & Validation

```bash
python3 tests/test_sim_memory.py -v
hermes plugins validate .
```

## License

MIT
