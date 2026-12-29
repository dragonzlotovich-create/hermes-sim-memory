# hermes-sim-memory

**Self-Improvement Memory (SIM)** plugin for [Hermes Agent](https://github.com/NousResearch/hermes-agent), inspired by [*Self-Improvement Memory Enables Continual Recursive Self-Improvement* (arXiv:2611.18856)](https://arxiv.org/abs/2611.18856).

Hermes's built-in background reviewer and curator patch skills automatically, but without structured memory of **why** an edit was made, **which model** made it, or **whether it actually worked**. `sim-memory` adds that closed loop.

## What It Does

- **Structured SIM Store (`~/.hermes/plugin-data/sim-memory/sim.json`)**: Groups skill edits by recurring `root_cause`, recording `what`, touched `files`, `model`/`provider` provenance, pre-evaluation `predicted` fixes, and post-reuse `observed` outcomes (`pending` | `fixed` | `partial` | `missed` | `regressed`). Deterministic root-cause merging + alias tracking (`P2 -> P1`).
- **`sim_memory` Tool** (`skills` toolset): Lets the agent (and optionally background review forks) `read`, `record`, `verify`, `merge`, `status`, and `unlock` SIM entries.
- **`/sim` Slash Command**: Inspect and manage SIM directly from CLI / TUI / Desktop:
  - `/sim status` — aggregate counts, models seen, and loop-guarded skills
  - `/sim list [skill]` — list problems (optionally filtered by skill)
  - `/sim pending` — show attempts awaiting outcome verification
  - `/sim show <P-id>` — full attempt history for a problem
  - `/sim verify <P-id> <idx> <fixed|partial|missed|regressed> [notes]`
  - `/sim merge <source-id> <target-id>`
  - `/sim unlock <skill>` — acknowledge and reset a loop-guard block
- **Anti-Loop Guard (`pre_tool_call`)**: Blocks blind `skill_manage` `patch`/`edit`/`write_file` calls when a skill hits `>= 3` consecutive `missed`/`regressed` attempts on the same root cause, or `>= 4` consecutive unverified `pending` patches.
- **Auto-Capture Fallback (`post_tool_call`)**: If a skill is patched without an explicit `sim_memory(action="record")` call, logs a `pending` attempt automatically with the diff summary and active model.
- **Reuse Tracking (`on_skill_lifecycle`)**: Marks `pending` attempts as `REUSED — READY TO VERIFY` when a patched skill is loaded again (`reuse_after_patch=True`).
- **System Prompt Section (`sim-memory`)**: Reminds the agent to consult SIM before patching and surfaces pending verifications and guarded skills.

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

## Optional: Allow Background Review Forks to Call `sim_memory`

By default, background review forks still benefit from the `pre_tool_call` loop guard and `post_tool_call` auto-capture. To let the background reviewer call `sim_memory` directly, add it to `~/.hermes/config.yaml`:

```yaml
auxiliary:
  background_review:
    extra_tools:
      - sim_memory
```

## Optional: Tune Guard Thresholds

In `~/.hermes/config.yaml`:

```yaml
plugins:
  entries:
    sim-memory:
      max_consecutive_failures: 3
      max_pending_unverified: 4
```

Set either value to `0` to disable that guard.

## Tests & Validation

```bash
python3 tests/test_sim_memory.py -v
hermes plugins validate .
```

## License

MIT
