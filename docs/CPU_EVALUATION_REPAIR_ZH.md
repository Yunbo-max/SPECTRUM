# MBPP+ 修正与逐样本 CPU 诊断

日期：2026-12-10。基于主线 `0b1b827c94ff958c7d71120e29df9477e77c0b66`。

本次落实三个顺序明确的工作：修正 MBPP+ 的通过规则，统计正确／错误输出的长度与 token 效率，再汇总有依据的失败类别。已有 7B 汇总表、运行目录和历史结果保持原样；修正结果写入新目录。

## 1. MBPP+ 的修正

旧 `scripts/eval_mbppplus_existing.py` 用 `plus_status == "pass"` 单独决定正确性，还按 `(task_id, solution)` 建字典回填，可能把同一道题生成的相同代码合并。现在使用已有的官方结果导入器，并要求：

```text
correct = (base_status == "pass") AND (plus_status == "pass")
```

每条样本保留 `(task_id, sample_id)`。导入前固定任务集合和每题样本数；缺任务、缺样本、未知状态、源码／顺序不符、重复身份均报错。原始导出 manifest 可以验证样本身份；没有 manifest 时，逐条核对代码，并明确记录“假定保留了原始题内导出顺序”。相同代码本身不能证明样本顺序。

原始 MBPP500 与官方 MBPP+ 任务集合必须分别声明。官方全集中的空白填充样本只有在全集、空代码和失败状态都经过核对后才会被排除；它们不进入指标分母。历史 224 题交集也不能标成完整 378 题评测。

同时输出同次 EvalPlus 的基础测试结果和基础＋额外测试结果。保留率定义为：

\[
\mathrm{Survival}=\frac{N_{\mathrm{base}\cap\mathrm{extra}}}{N_{\mathrm{base}}}.
\]

分子、分母来自同一份判定；基础通过数为零时输出 `null`。不能用另一套 MBPP 测试的通过率充当分母。

### A. 有原始记录与官方判定：离线重算

```bash
python scripts/eval_mbppplus_existing.py \
  --records /path/to/evaluation.jsonl \
  --eval-results /path/to/mbppplus_samples_eval_results.json \
  --manifest /path/to/original_selected_samples.manifest.jsonl \
  --task-ids /path/to/evaluated_task_ids.json \
  --official-task-ids /path/to/official_mbppplus_task_ids.json \
  --expected-samples 64 \
  --correct-budget 16 \
  --outdir /path/to/recomputed_mbppplus_new
```

manifest 必须是原评估使用的、排除空白填充样本的导出 manifest。原来没有保存时，省略 `--manifest`，报告会保留身份验证的限制。两个任务清单接受 JSON 字符串列表或 `{"task_ids": [...]}`；`--task-ids` 用于发现整道题完全缺失，`--official-task-ids` 用于检查官方任务范围及已知填充。

此模式只读取文件，不加载模型、不执行候选代码，也不要求安装 EvalPlus。JSON 格式兼容性与原评估器的实际版本分开记录；仅凭 JSON 形状不能证明运行时版本。

输出：

- `mbppplus_verified.jsonl`：逐样本修正后的判定。
- `mbppplus_metrics.json`：基础与额外测试都通过的指标。
- `mbppbase_metrics.json`：同一结果文件的基础测试指标。
- `recovery_summary.json`：输入 SHA256、任务范围、样本身份状态、额外通过但基础失败的数量、同次保留率。

正确样本匹配预算默认从旧脚本的 4 改为 16，与当前 7B 分析对齐；4／8／16／32／64 的结果仍分别保留。该预算影响条件结构覆盖，不改变 Pass@1 的正确性定义。

### B. 仅有旧的双布尔标记：有限修正

```bash
python scripts/eval_mbppplus_existing.py \
  --verified-records /path/to/old_mbppplus_verified.jsonl \
  --task-ids /path/to/evaluated_task_ids.json \
  --expected-samples 64 \
  --outdir /path/to/legacy_flags_repaired_new
```

必须同时有真正的布尔字段 `mbppplus_base_pass` 与 `mbppplus_plus_pass`。字符串、整数和缺失值均拒绝。这一路径可以修正 AND 规则，但不能逆转旧代码已经发生的错误样本联结，所以标记为 `legacy_join_unverified`。旧判定和异常详情存入 `previous_*` 字段；它们不作为当前 MBPP+ 的失败原因。

### C. 只有原始生成记录：重新执行评测

原有命令形式仍可用：`--records ... --outdir ...`，不带 `--eval-results` 时才会运行 EvalPlus。它会创建所选样本的导出 manifest，并把官方任务覆盖所需的空白填充另存。

该路径会执行生成代码，应在已有合格的评测环境中按项目原生评分规范运行。本次只完成离线导入与软件验证，没有启动这一路径的真实基准评测、模型生成或 GPU 作业。

## 2. 正确／错误长度、token 效率与失败分型

```bash
python scripts/analyze_evaluation_records.py \
  --records /path/to/recomputed_mbppplus_new/mbppplus_verified.jsonl \
  --expected-tasks /path/to/evaluated_task_ids.json \
  --expected-samples 64 \
  --max-new-tokens 4096 \
  --outdir /path/to/mbppplus_diagnostics_new
```

原始 MBPP 的 `evaluation.verified.jsonl` 也可以单独分析；需使用它自己的任务全集和运行配置。不要把两种判定的正确／错误分组混在一起。

输出 `evaluation_diagnostics.json` 和 `per_task_diagnostics.csv`，覆盖以下内容。

| 项目 | 定义与缺失处理 |
|---|---|
| 正确、错误、未知、全部的长度 | 样本数、已知 token 数量及覆盖率、总量、均值、中位数、P90、P95；分位数采用线性插值。 |
| 精确 token 来源 | `generation_tokens`；缺失时可用完整 `completion_ids` 的长度。两者同时存在但不一致则报错。保留原生成器的 EOS 计数约定。 |
| 正确输出／百万 token | 正确样本数除以同池**全部生成 token**，再乘一百万；token 或正确性不完整，或总 token 为零时为 `null`。 |
| 正确结构／百万 token | 先在每道题内部按 AST、CFG、源码分别去重，再把各题数量相加，除以同池全部生成 token；缺失正确代码或结构标签时报告覆盖率，不把缺失当零。 |
| 达到长度上限 | 精确 token 数等于配置上限；与记录的 `finish_reason="length"` 分开统计，同时报告超过配置上限的数量。 |
| 失败分型 | 编译错误、运行错误、断言／测试失败、超时、空输出、未分类失败、未知正确性；仅根据当前判定的显式状态或结构化异常。 |
| 分类覆盖率 | 全部样本中的各类比例，以及已知错误样本中能够分类的比例；普通 `failed` 不会被猜成断言失败。 |

AST／CFG 是结构代理指标，不能直接解释成语义算法数量。效率是按生成 token 计量，不能据此声称 GPU 时间或 FLOPs 等额。

这份统计器不从 `status` 推测缺失的 `correct`，不重新 tokenize 历史文本，也不重新执行失败程序。只有官方 pass／fail 状态的旧结果通常只能区分正确、错误和明确记录的超时；更细失败类别需要原来保存的结构化异常。

## 3. 当前 7B 数据状态与查找位置

当前可用的 7B 汇总指标足以支持既有结构覆盖分析，但不能恢复基础／额外测试的逐样本交集、正确／错误长度，或完整 token 分母。本次查找范围和实际验证结果见 [验证记录](../rounds/20261210-cpu-evaluation-repair/VALIDATION.md)。

旧仓库文档记录的运行根目录：

| 对象 | 历史路径 |
|---|---|
| c37 Plain、c38 SSD、c39 Fixed40、c41 Fixed50 | `runs/iclr2027_rebuttal_probed_v8/` |
| Learned 十轮 | `backup/improving-learned/runs/spectrum_7b/spectral_learned_7b_r10_4096/` |
| Learned 的另一相对路径写法 | `improving-learned/runs/spectrum_7b/spectral_learned_7b_r10_4096/` |

这些是历史路径线索，不代表本次已访问或确认服务器上仍有文件。找到日志后应先核对模型、轮次、任务集合、解码配置和样本身份，再运行上述离线命令。

## 4. 软件验证和真实记录核验

测试覆盖 AND 真值表、重复代码样本、manifest 重排序、遗漏判定、任务范围、旧布尔标记、零分母、精确 token 及缺失数据、结构标签、失败分型、文件不覆盖等行为。复现用的合成 fixture 不作为实验结果。

另使用 GitHub 固定提交中恢复的历史 **Qwen2.5-Coder-1.5B-Instruct、378 题 × 1 样本、greedy** 记录验证实际导入流程。这批数据与当前 **7B、64 样本、十轮** 实验不同，不能写入其结果行。来源、计数、测试命令与当前环境的全套测试阻塞情况均在验证记录中保留。

