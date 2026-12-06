# RSI-Org — Purpose-Driven Genotype Evolution for Agent Pipelines

English | [简体中文](./README.zh-CN.md)

**RSI-Org** is a lightweight Python control plane and **Agent Skill** that evolves multi-stage AI pipelines, scripts, prompts, and QA linters—**without ever mutating your historical outputs** or gaming its own proxy metrics.

Most self-improving loops fail in production for three predictable reasons:
1. They patch one-off outputs (*phenotypes*) instead of upgrading reusable pipeline source code (*genotypes*).
2. They overfit or hardcode benchmark fixtures until offline scores hit 100% while real-world quality drops.
3. They bloat codebases with hundreds of defensive lines or silently drift beyond human safety boundaries.

RSI-Org enforces **Genotype-vs-Phenotype isolation**, **OS-sandboxed shadow replay**, **position-swapped double-blind selection**, **Occam anti-bloat guards**, and **online cohort reconciliation** with automatic `git revert` when real-world metrics disagree with offline judges.

---

## 60-Second Quickstart (Zero API Keys Required)

Clone and run the self-contained evolution showcase in under 5 seconds:

```bash
git clone https://github.com/zhengmike/rsi-org.git
cd rsi-org
uv run rsi-org demo
```

`rsi-org demo` scaffolds a sample 2-node release-briefing git repository (`G_0`), runs an isolated candidate mutation (`G_1`), executes read-only OS-sandboxed shadow replay across 5 fixtures, passes position-swapped double-blind evaluation, promotes `G_1`, and prints the exact git diff.

---

## Install as an Agent Skill

RSI-Org ships a root [`SKILL.md`](./SKILL.md) compatible with **Antigravity**, **Claude Code**, **Cursor**, **Codex**, and **WorkBuddy**:

```bash
# Via skills CLI:
npx skills add zhengmike/rsi-org

# Or symlink directly into your agent skills folder:
ln -s /path/to/rsi-org ~/.gemini/config/skills/rsi-org
```

Once installed, ask your coding agent:
> *"Use `rsi-org` to map the stages in this repo, build 5 replay fixtures, and evolve the QA gate node."*

---

## Architecture: How Genotype Selection Works

```mermaid
flowchart TD
    P["purpose.yaml + SHA-256 Constitution"] --> D["DriverAgent: Propose Single-Node WorkOrder"]
    D --> G["SemanticGovernor + Genotype Scope Guard"]
    G -->|"Blocks phenotype_globs & cross-node edits"| W["Candidate Git Worktree (G_cand)"]
    W --> R["OS-Sandboxed Read-Only Shadow Replay (N >= 5 Fixtures)"]
    B["Baseline Worktree (G_base)"] --> R
    R --> A["Anti-Cheat + Fast-Proxy Floor + Occam Anti-Bloat"]
    A --> J["Position-Swapped Double-Blind Judge: (Base,Cand) & (Cand,Base)"]
    J -->|"Unanimous WIN"| M["Promote G_cand -> G_{k+1} & Record Lineage"]
    J -->|"TIE or LOSS"| X["Discard Candidate Worktree"]
    M --> C["Online Cohort Reconciliation (Real Downstream Runs)"]
    C -->|"Online metric < G_k"| V["Auto git revert + Inject Reality Discrepancy Anti-Example"]
    C -->|"Rolling window >= threshold"| S["Propose Stepped North-Star Ratchet to Human"]
```

---

## How RSI-Org Compares

| Capability | Prompt Optimizers (DSPy / TextGrad) | Generic Coding Agents | **RSI-Org** |
|---|---|---|---|
| **What Evolves** | Prompt strings & few-shot weights | Arbitrary files in working tree | **Pipeline source code, prompts & linters (`genotype_globs` only)** |
| **Output Protection** | N/A (in-memory) | Can accidentally overwrite outputs | **Hard `phenotype_globs` firewall + gitignored write trap** |
| **Evaluation Bias** | Numeric metric on val split | Single-pass self-grading | **Position-swapped `(A,B)` + `(B,A)` anonymized double-blind** |
| **Anti-Overfitting** | Held-out split | None | **Fixture-token diff scanner + Occam net-line guard (`+350` cap)** |
| **Sandbox Safety** | Python process | Host shell | **macOS `sandbox-exec` / Linux `bwrap` read-only replay + SHA-256 constitution** |
| **Reality Feedback** | Offline only | Manual | **Cohort lineage tracking + auto `git revert` on online regression** |

---

## Zero-Dependency LLM Configuration

RSI-Org requires **only Python >= 3.12 and `PyYAML`**. Built-in `urllib` / ADC adapters auto-detect your provider from environment variables:

```bash
# Option 1: OpenAI or any OpenAI-compatible API (OpenRouter, DeepSeek, vLLM)
export OPENAI_API_KEY="sk-..."
export RSI_ORG_MODEL="gpt-4o"                  # optional; also supports OPENAI_BASE_URL

# Option 2: Anthropic Claude
export ANTHROPIC_API_KEY="sk-ant-..."
export RSI_ORG_MODEL="claude-sonnet-4-5"       # optional

# Option 3: Google AI Studio (Gemini API)
export GEMINI_API_KEY="AIza..."
export RSI_ORG_MODEL="gemini-2.5-flash"        # optional

# Option 4: Google Cloud Vertex AI (via gcloud Application Default Credentials)
export RSI_ORG_VERTEX_PROJECT="my-gcp-project"
export RSI_ORG_MODEL="gemini-2.5-flash"        # optional; RSI_ORG_VERTEX_LOCATION defaults to global

# Option 5: Custom CLI wrapper (stdin JSON -> stdout JSON)
export RSI_ORG_MODEL_CMD="/path/to/my_llm_cli"
```

If no provider is set, `rsi-org` runs in deterministic **`builtin:idle-safe`** mode without crashing or spending tokens.

---

## Attaching RSI-Org to Your Own Repository

1. **Initialize project governance** (creates `~/.rsi-org/projects/<id>/` with SHA-256 sealed `constitution.yaml`):
   ```bash
   uv run rsi-org init-project --project-id my-pipe --purpose "Zero-hallucination research synthesis"
   ```
2. **Allowlist your repo path** in `~/.rsi-org/projects/my-pipe/constitution.yaml` (`allowed_paths: ["/abs/path/to/repo"]`), then re-seal:
   ```bash
   uv run rsi-org bless-constitution --project-id my-pipe
   ```
3. **Discover pipeline topology** (or define `ops/pipeline_map.yaml` + `ops/adapter.yaml`, see [`SKILL.md`](./SKILL.md)):
   ```bash
   uv run rsi-org discover --project-id my-pipe --workspace /abs/path/to/repo --output /abs/path/to/repo/ops/pipeline_map.yaml
   uv run rsi-org attach --project-id my-pipe --adapter /abs/path/to/repo/ops/adapter.yaml
   ```
4. **Evolve a single pipeline node** and fast-forward your workspace only if it wins double-blind shadow replay:
   ```bash
   uv run rsi-org evolve-node --project-id my-pipe --node-id N1_parser --sync-workspace
   ```
5. **Reconcile real-world cohort metrics** after production runs:
   ```bash
   uv run rsi-org reconcile-cohorts --project-id my-pipe --min-samples 3 --sync-workspace
   ```

---

## CLI Reference

| Command | Purpose |
|---|---|
| `rsi-org demo [--dir PATH] [--live]` | Run self-contained 60s `G_0 -> G_1` genotype evolution showcase |
| `rsi-org init-project --project-id ID --purpose TEXT` | Initialize `~/.rsi-org/projects/<ID>` state, yardstick & SHA-256 constitution |
| `rsi-org bless-constitution --project-id ID` | Recompute SHA-256 seal after human edits to `constitution.yaml` |
| `rsi-org attach --project-id ID --adapter FILE` | Bind target repository `adapter.yaml` (`genotype_globs` / `phenotype_globs`) |
| `rsi-org discover --project-id ID [--workspace DIR]` | Scan AST/imports and generate acyclic `pipeline_map.yaml` |
| `rsi-org evolve-node --project-id ID [--node-id NODE] [--sync-workspace]` | Execute single-node mutation, shadow replay & double-blind promotion |
| `rsi-org reconcile-cohorts --project-id ID [--min-samples N]` | Verify online metrics vs baseline; auto-revert & log discrepancies on drop |
| `rsi-org inbox` / `rsi-org reply ID OPTION` | Inspect and answer human-in-the-loop governance or purpose-ratchet cards |
| `rsi-org pause` / `rsi-org resume` / `rsi-org status` | Circuit-breaker controls and current yardstick inspection |

---

## Running Tests

```bash
uv run pytest -v
```

## License

Released under the [MIT License](./LICENSE).
