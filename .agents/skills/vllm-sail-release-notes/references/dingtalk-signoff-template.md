# vLLM SAIL <TAG> 发版 Sign-off 核对清单（钉钉协同模板）

> **协同方式**：将本清单复制到发版钉钉文档，并在内部发版群 `@` 对应负责人逐项勾选确认。
> **截止与裁剪规则（默认 24 小时）**：
> - 未签字的 **Verified 模型声明** → 自动降级为 `Experimental / Code Integrated` 或移除。
> - 缺少测试条件或未签字的 **性能数字** → 自动移出正式稿（仅保留定性优化描述）。
> - 发现冲突的限制/版本口径 → 以负责人确认结论为准，并在需要时同步修正仓库文档。

---

## 1. 发版与工程基础（`@发版/工程负责人`）

- [ ] **构建矩阵与 SDK 口径一致**：核对 `release-manifest.json`（OS / Python / Torch / 构建 SDK）与正文中推荐运行时 SAIL SDK 版本是否一致；若构建 SDK 与推荐运行 SDK 不同，确认对外说明口径。
- [ ] **配套算子库版本表**：确认 `sailify`、`deep_gemm`、`deep_select`、`flash_attn` / `flash_attn_3`、`flash_mla`、`msa_for_sail`、`pla` 版本号与仓库链接准确。
- [ ] **安装命令可用性**：确认双 wheel `pip install --no-deps` 命令及 PTG 源（如适用）在标准容器内可直接执行。
- [ ] **对外脱敏终检**：确认正文无内部机器名、私有路径、内网 IP 或未公开模型内部代号。

## 2. Zhenwu M890 模型支持核对（`@M890 CI / 模型负责人`）

- [ ] **Nightly 已覆盖模型**：确认对应 `<TAG>` commit 的 Nightly 实机精度（GSM8K / `model_sanity`）结果，列出可标为 **Verified** 的模型与并行/量化配置。
- [ ] **新增/改动模型分级**：逐个确认本版本新增或重点改造模型归入 **Verified** 还是 **Experimental / Code Integrated**（禁止将仅通过 dummy `fast_sanity` 或静态 recipe 目录的模型标为 Verified）。

## 3. Zhenwu 810E 模型支持核对（`@810E 验收负责人`）

> *Zhenwu 810E 无自动化 GitHub CI，以下结果需由内部实测手动提供并签字。*

- [ ] **确认 `<TAG>` 810E 实测通过清单**（直接填写下表，或附上 `ppu_sanity.py` 结果汇总）：

| 模型 | 量化 / 精度 | 卡数与并行方式 | 关键特性（MTP/DSpark/Prefix 等） | 验收项（起服 / 生成 / 精度） | 结论（Verified / Experimental） |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `<示例>` | `W8A8 INT8` | `TP8` | `DSpark 7, Rust frontend` | `起服 + 生成 + GSM8K` | `Verified` |

## 4. 性能数据与测试条件核对（`@性能验收负责人`）

- [ ] **确认本版本是否发布定量性能表**：若发布，请补全并签字以下全部条件（缺任一项则降级为定性说明）：
  1. **软件栈基线**：`<TAG>` 与 `<PREV_TAG>` 的 SAIL SDK、SAIL PyTorch、关键算子库版本（若含 SDK 升级，需明示）。
  2. **负载参数**：输入/输出长度、并发数 / batch size、数据集或合成负载、warmup。
  3. **逐模型关键开关**：是否开启 MTP / DSpark / MegaMoE / Prefix Caching / 非默认环境变量。
  4. **硬件与拓扑**：准确标明 `Zhenwu M890` 或 `Zhenwu 810E`、总卡数及 TP/DP/EP/CP/PP 拓扑。

### 手工提供 810E & 性能数据的最简输入格式（可选，供 `--manual-inputs` 使用）

发版前如已整理好内部测试结果，可直接按以下最简 Markdown 存成文件传给 `collect_release_context.py --manual-inputs <file>`：

```markdown
## 810E Verified Models (<TAG>)
- DeepSeek-V4.1-Flash | W8A8 INT8 + MXFP8 Engram | 8x Zhenwu 810E (TP8) | DSpark 7, 512K | Sanity + GSM8K passed
- GLM-5.3-Flash | W4A8 MoE / W8A8 Dense | 8x Zhenwu 810E (TP8) | kpool paged INT8 | Sanity passed

## Performance (<TAG> vs <PREV_TAG>)
- Stack: vLLM SAIL <TAG> (SAIL SDK X, SAIL PyTorch Y) vs <PREV_TAG> (SAIL SDK X', SAIL PyTorch Y')
- Decode (4K/1.5K, concurrency=C, prefix_cache=off):
  - Model | Zhenwu M890 | MXFP4/FP8, DP16/EP16 | MegaMoE + DSpark 7 | +XX.X%
- Prefill (64K/1, concurrency=C, prefix_cache=off):
  - Model | Zhenwu M890 | MXFP4/FP8, TP8/CP8 | default | +XX.X%
```

## 5. 配置变更、冲突项与已知限制核对（`@相关特性 Owner`）

- [ ] **自动检出的冲突项**：`<由 AI 根据证据包列出，例如文档与最新 backport 冲突、manifest 与公告版本冲突>`
- [ ] **Breaking / 默认行为变更复核**：确认草稿「Breaking Changes & Upgrade Actions」表中每条默认变更的旧→新行为和回退参数准确无误。
- [ ] **Known Issues 复核**：确认无遗漏的高影响限制，且已修复的旧限制已移除。
