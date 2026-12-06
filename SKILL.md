---
name: rsi-org
description: Evolve multi-stage AI pipelines, agent codebases, prompts, and QA gates via Genotype-vs-Phenotype separation, OS-sandboxed same-input shadow replay, position-swapped double-blind selection, and online reality cohort reconciliation. Use when the user asks to recursively self-improve (RSI), auto-optimize, evolve, or benchmark an agent pipeline, content workflow, prompt/code stage, or linter without mutating historical outputs.
---

# RSI-Org — Genotype Evolution Skill for Agent Pipelines

Use **RSI-Org** to turn any multi-stage script, prompt, or agent repository into a **self-evolving pipeline** with deterministic safety rails.

## Core Invariant: Never Mutate Phenotypes

Always separate the user's repository into two strict sets before running any evolution tick:

1. **Genotype (`genotype_globs`)** — Reusable pipeline source code, prompt templates, schemas, linters, and stage runners (`src/**`, `pipeline/**`, `tools/**`, `prompts/**`, `ops/**`). **Allowed to evolve.**
2. **Phenotype (`phenotype_globs`)** — Historical outputs, generated episodes, artifacts, reports, logs, and user deliverables (`outputs/**`, `episodes/**`, `ep*/**`, `dist/**`). **Strictly read-only; any diff triggers immediate `git reset --hard` rollback.**

---

## Step 1: Verify or Install `rsi-org`

Check if `rsi-org` is installed; if developing from source, run via `uv`:

```bash
# Quick 60-second self-contained verification (zero API keys required):
uv run rsi-org demo
```

Configure **one** LLM provider via environment variables (zero SDK dependencies required):

| Provider | Environment Variables |
|---|---|
| OpenAI / Compatible (vLLM, OpenRouter, DeepSeek) | `OPENAI_API_KEY` (optional: `OPENAI_BASE_URL`, `RSI_ORG_MODEL`) |
| Anthropic Claude | `ANTHROPIC_API_KEY` (optional: `RSI_ORG_MODEL`) |
| Google Gemini API | `GEMINI_API_KEY` (optional: `RSI_ORG_MODEL`) |
| Google Cloud Vertex AI (ADC) | `RSI_ORG_VERTEX_PROJECT=<gcp-project>` (optional: `RSI_ORG_VERTEX_LOCATION`, `RSI_ORG_MODEL`) |
| Custom Local CLI Wrapper | `RSI_ORG_MODEL_CMD="/path/to/wrapper"` (reads `{role, system, user}` JSON on stdin, prints JSON on stdout) |

---

## Step 2: Scaffold RSI Hooks Inside Target Repo (`ops/rsi_hooks/`)

When attaching RSI-Org to a user's project `<REPO>`, create:

1. **At least 5 diverse, anonymized input fixtures** (`ops/fixtures/fx_01.json` .. `fx_05.json`) covering happy paths, edge cases, and negative/hallucination traps.
   - Do **not** name fixtures after obvious magic strings that a candidate patch might hardcode (`ShadowReplayRunner` scans diffs and rejects hardcoded fixture tokens with `LOSS_HARDCODED_FIXTURE`).
2. **Read-only `stage_replay_cmd` script** (`ops/rsi_hooks/replay_node.py`):
   - Executed inside an OS-level read-only sandbox (`sandbox-exec` on macOS, `bwrap` when available on Linux) with `RSI_PIPELINE_ROOT`, `RSI_NODE_ID`, `RSI_FIXTURE_PATH`, and isolated `TMPDIR`.
   - Must write nothing to `<REPO>` and print a single final JSON line to stdout:
     ```json
     {"ok": true, "proxies": {"syntax_ok": 1.0, "precision": 1.0}, "phenotype": {"summary": "..."}}
     ```
3. **Topology map** (`ops/rsi_hooks/pipeline_map.yaml`):
   - You can bootstrap a draft automatically with `rsi-org discover --project-id <ID> --workspace <REPO> --output <REPO>/ops/rsi_hooks/pipeline_map.yaml`, then refine `nodes`, `source_files`, `stage_replay_cmd`, `fast_proxies`, `online_metrics`, and `fixtures`.
4. **Workspace adapter** (`ops/rsi_hooks/adapter.yaml`):
   ```yaml
   project_id: my-pipeline
   workspace_path: /abs/path/to/repo
   genotype_globs:
     - "src/**"
     - "tools/**"
     - "ops/**"
   phenotype_globs:
     - "outputs/**"
     - "episodes/**"
   pipeline_map_path: ops/rsi_hooks/pipeline_map.yaml
   executor:
     dispatch_cmd: python3 ops/rsi_hooks/mutate_node.py
     rollback_cmd: git revert --no-edit
     canary_mode: offline_replay
   ```
   - `dispatch_cmd` receives `RSI_ORDER_ID`, `RSI_TARGET_NODE_ID`, `RSI_ALLOWED_GLOBS`, `RSI_EXCLUDED_GLOBS`, and `RSI_EXPECTED_STATE` in `cwd=<candidate_worktree>`, and edits only the target node's `source_files`.

---

## Step 3: Initialize, Bless Constitution, and Evolve

```bash
# 1. Initialize governance state (~/.rsi-org/projects/<ID>)
rsi-org init-project --project-id <ID> --purpose "<One-sentence ultimate purpose>"

# 2. Allowlist the target repository path in ~/.rsi-org/projects/<ID>/constitution.yaml
#    (add workspace_path under allowed_paths), then bless the SHA-256 kernel seal:
rsi-org bless-constitution --project-id <ID>

# 3. Attach the repository adapter:
rsi-org attach --project-id <ID> --adapter <REPO>/ops/rsi_hooks/adapter.yaml

# 4. Run single-node Genotype Evolution (G_base -> G_cand -> Shadow Replay -> Double-Blind Eval):
rsi-org evolve-node --project-id <ID> --node-id <NODE_ID> --sync-workspace
```

### How Promotion Works (`run_node_evolution_tick`)
- **Single-Node Credit Assignment**: Only `source_files` declared on `<NODE_ID>` (and within `genotype_globs` minus `phenotype_globs`) may change.
- **Hardcoded-Fixture Anti-Cheat**: Diffs containing fixture filenames/stems are rejected (`LOSS_HARDCODED_FIXTURE`).
- **Occam's Razor Anti-Bloat Guard**: Diffs adding `>350` net lines without strict `fast_proxy` improvement are rejected (`LOSS_REGRESSION`).
- **Position-Swapped Double-Blind Selection**: Candidate wins (`PROMOTED`) **only** if an anonymized evaluator selects `G_cand(X)` in both `(A=base, B=cand)` and `(A=cand, B=base)` passes with zero `fast_proxy` regressions.

---

## Step 4: Online Reality Cohort Reconciliation & North-Star Ratchet

When real downstream runs (`outputs` / `episodes`) accumulate online metrics, write `cohort_observations.json` in `~/.rsi-org/projects/<ID>/` and run:

```bash
rsi-org reconcile-cohorts --project-id <ID> --min-samples 3 --sync-workspace
```

- If a promoted genotype `G_k` underperforms `G_{k-1}` in real-world metrics, RSI-Org automatically `git revert`s `G_k` and appends the failure case to `exemplars/reality_discrepancies.json` so future double-blind judges never repeat the same proxy-gaming mistake.
- When the current `north_star_stages` threshold is met across the rolling window, RSI-Org dispatches a human co-evolution confirmation (`rsi-org inbox` / `rsi-org reply`) to ratchet the pipeline to the next stage.
