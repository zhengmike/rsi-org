# RSI-Org — 面向 Agent 流水线的基因型递归自进化引擎

[English](./README.md) | 简体中文

**RSI-Org** 是一个轻量级 Python 控制面与标准 **Agent Skill**，用来驱动多阶段 AI 流水线（脚本、Prompt 模板、质检门禁、Agent 工具链）自动迭代源码，同时严禁触碰任何历史业务产物。

日常把“自我进化”跑在真实业务仓库里，最容易踩三个坑：
1. **改错对象**：Agent 直接去修补某一期的输出稿件或构建产物（表型 Phenotype），下次跑新输入照样复发，流水线源码（基因型 Genotype）毫无长进。
2. **刷分作弊**：候选补丁把测试样例的文件名硬编码进 `if/else`，或者靠堆砌几百行补丁把离线指标刷满，一上真实场景反而退化。
3. **权限失控**：后台无人值守运行时越界修改配置、超额消耗 Token，或者在评审提示词受位置偏置（Position Bias）影响时误放行劣质改动。

RSI-Org 把这套约束收敛成了确定性的工程护栏：**基因型/表型硬隔离**、**OS 级只读沙盒同源重放**、**A/B 位置对调双盲择优**、**奥卡姆代码膨胀拦截**，以及**线上批次（Cohort）对账自动回滚**。

---

## 60 秒零配置体验（无需任何 API Key）

克隆仓库后一条命令即可跑完一次完整的 `G_0 -> G_1` 基因进化闭环：

```bash
git clone https://github.com/zhengmike/rsi-org.git
cd rsi-org
uv run rsi-org demo
```

`rsi-org demo` 会在临时目录生成一个含 2 个节点的示例流水线仓库（`G_0`），在隔离 Git Worktree 中生成候选变异（`G_1`），用 OS 只读沙盒重放 5 组固定测试集，完成正反两次位置对调双盲评审后晋升 `G_1`，并直接打印源码 `git diff`。

---

## 作为 Agent Skill 安装

仓库根目录自带标准 [`SKILL.md`](./SKILL.md)，支持 **Antigravity**、**Claude Code**、**Cursor**、**Codex**、**WorkBuddy** 直接加载：

```bash
# 通过 skills CLI 安装：
npx skills add zhengmike/rsi-org

# 或软链到本地全局技能目录：
ln -s /path/to/rsi-org ~/.gemini/config/skills/rsi-org
```

装好后直接对你的编程 Agent 说：
> “用 `rsi-org` 梳理当前仓库的流水线拓扑，抽 5 组重放测试集，对质检门禁节点跑一轮基因进化。”

---

## 核心进化闭环

```mermaid
flowchart TD
    P["purpose.yaml + SHA-256 宪法签名"] --> D["DriverAgent: 提出单节点基因变异 WorkOrder"]
    D --> G["SemanticGovernor + 基因型边界守卫"]
    G -->|"拦截表型改动与跨节点修改"| W["候选 Git Worktree (G_cand)"]
    W --> R["OS 只读沙盒同源重放 (N >= 5 组固定输入)"]
    B["基线 Worktree (G_base)"] --> R
    R --> A["防硬编码作弊 + 快代理指标底线 + 奥卡姆防膨胀"]
    A --> J["位置对调双盲评审: 先评 (Base,Cand) 再评 (Cand,Base)"]
    J -->|"两次一致判胜"| M["晋升 G_cand -> G_{k+1} 并登记血统账本"]
    J -->|"平局或落败"| X["丢弃候选分支"]
    M --> C["线上真实批次对账 (Cohort Reconciliation)"]
    C -->|"真实指标跌破上一代"| V["自动 git revert + 写入现实背离反例库"]
    C -->|"滑动窗口达标"| S["向人类发起北极星阶段升维确认"]
```

---

## 与常见方案的边界对比

| 维度 | Prompt 优化框架 (DSPy / TextGrad) | 通用编程 Agent 直接改库 | **RSI-Org** |
|---|---|---|---|
| **进化对象** | 内存中的 Prompt 字符串与示例权重 | 工作区任意文件 | **仅限流水线源码、模板与质检器（`genotype_globs`）** |
| **历史产物保护** | 无本地产物概念 | 容易顺手改掉历史输出目录 | **`phenotype_globs` 硬防火墙（含 gitignore 未跟踪写入拦截）** |
| **评审偏置控制** | 验证集单向打分 | 单次自评（极易受先后顺序干扰） | **路径脱敏 + `(A,B)` / `(B,A)` 位置对调双盲一致判胜** |
| **防刷分与防膨胀** | 依赖验证集划分 | 无 | **Diff 扫描测试集特征词 + 零指标增益时净增行上限（`+350` 行）** |
| **执行沙盒** | 普通 Python 进程 | 宿主机直接读写 | **macOS `sandbox-exec` / Linux `bwrap` 只读重放 + SHA-256 宪法校验** |
| **线上反馈闭环** | 仅离线评估 | 靠人工复盘 | **基因代际血统追踪 + 线上指标证伪自动 `git revert` 并沉淀修尺反例** |

---

## 零第三方 SDK 的模型配置

RSI-Org 仅依赖 **Python >= 3.12** 与 **`PyYAML`**，内置零依赖 HTTP / ADC 模型适配器，按环境变量自动识别：

```bash
# 方式 1：OpenAI 或任意兼容接口（OpenRouter、DeepSeek、vLLM）
export OPENAI_API_KEY="sk-..."
export RSI_ORG_MODEL="gpt-4o"                  # 可选；同时支持 OPENAI_BASE_URL

# 方式 2：Anthropic Claude
export ANTHROPIC_API_KEY="sk-ant-..."
export RSI_ORG_MODEL="claude-sonnet-4-5"       # 可选

# 方式 3：Google AI Studio (Gemini API)
export GEMINI_API_KEY="AIza..."
export RSI_ORG_MODEL="gemini-2.5-flash"        # 可选

# 方式 4：Google Cloud Vertex AI（复用本地 gcloud ADC 登录态）
export RSI_ORG_VERTEX_PROJECT="my-gcp-project"
export RSI_ORG_MODEL="gemini-2.5-flash"        # 可选；RSI_ORG_VERTEX_LOCATION 默认 global

# 方式 5：自定义命令行包装脚本（stdin 读 JSON，stdout 打 JSON）
export RSI_ORG_MODEL_CMD="/path/to/my_llm_cli"
```

未配置任何环境变量时，`rsi-org` 自动回退至离线安全的 **`builtin:idle-safe`** 模式，不会报错也不会消耗额度。

---

## 接入自有业务流水线（5 步上手）

1. **初始化治理目录**（在 `~/.rsi-org/projects/<id>/` 生成带 SHA-256 签名的 `constitution.yaml`）：
   ```bash
   uv run rsi-org init-project --project-id my-pipe --purpose "零事实幻觉的深度研究流水线"
   ```
2. **授权业务仓库路径**：在 `~/.rsi-org/projects/my-pipe/constitution.yaml` 的 `allowed_paths` 中填入仓库绝对路径后重新签名：
   ```bash
   uv run rsi-org bless-constitution --project-id my-pipe
   ```
3. **自动扫描拓扑并挂载适配器**（`adapter.yaml` 与 `replay_node.py` 写法详见 [`SKILL.md`](./SKILL.md)）：
   ```bash
   uv run rsi-org discover --project-id my-pipe --workspace /abs/path/to/repo --output /abs/path/to/repo/ops/pipeline_map.yaml
   uv run rsi-org attach --project-id my-pipe --adapter /abs/path/to/repo/ops/adapter.yaml
   ```
4. **对指定节点执行单点基因进化**（仅在双盲重放获胜时同步更新业务主分支）：
   ```bash
   uv run rsi-org evolve-node --project-id my-pipe --node-id N1_parser --sync-workspace
   ```
5. **用真实线上数据对账基因批次**：
   ```bash
   uv run rsi-org reconcile-cohorts --project-id my-pipe --min-samples 3 --sync-workspace
   ```

---

## 常用 CLI 命令速查

| 命令 | 作用 |
|---|---|
| `rsi-org demo [--dir PATH] [--live]` | 运行 60 秒自包含 `G_0 -> G_1` 基因进化演示 |
| `rsi-org init-project --project-id ID --purpose TEXT` | 初始化项目账本、标尺目录与 SHA-256 宪法文件 |
| `rsi-org bless-constitution --project-id ID` | 人工修改 `constitution.yaml` 后重算内核签名 |
| `rsi-org attach --project-id ID --adapter FILE` | 挂载目标仓库 `adapter.yaml`（声明基因型/表型目录白名单） |
| `rsi-org discover --project-id ID [--workspace DIR]` | 扫描仓库 AST 依赖并生成有向无环 `pipeline_map.yaml` |
| `rsi-org evolve-node --project-id ID [--node-id NODE] [--sync-workspace]` | 执行单节点基因变异、只读沙盒重放与双盲晋升 |
| `rsi-org reconcile-cohorts --project-id ID [--min-samples N]` | 对比线上批次真实指标，退化时自动回滚并沉淀修尺反例 |
| `rsi-org inbox` / `rsi-org reply ID OPTION` | 查看并批复治理审批卡或北极星升维提案 |
| `rsi-org pause` / `rsi-org resume` / `rsi-org status` | 项目熔断暂停、恢复与当前状态查看 |

---

## 运行测试套件

```bash
uv run pytest -v
```

## 开源协议

基于 [MIT License](./LICENSE) 开源发布。
