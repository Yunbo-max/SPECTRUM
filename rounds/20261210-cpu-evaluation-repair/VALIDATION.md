# CPU 修正与原始日志恢复记录

日期：2026-12-10。代码基线：`0b1b827c94ff958c7d71120e29df9477e77c0b66`。

**已完成：MBPP+ 计分修复、离线重算入口、长度／token 效率／失败分型统计器，以及相关软件和真实历史记录验证。当前 7B 原始日志仍未恢复，所以尚未产生修正后的 7B MBPP+ 分数或新的逐样本统计。**

使用方法见 [操作说明](../../docs/CPU_EVALUATION_REPAIR_ZH.md)。机器可读记录见 [VALIDATION.json](VALIDATION.json)，检索的分支与提交范围见 [GITHUB_RECOVERY_SCOPE.json](GITHUB_RECOVERY_SCOPE.json)。

## 1. 实际软件验证

```bash
python -m pytest -q \
  tests/test_mbppplus_recovery.py \
  tests/test_evaluation_diagnostics.py \
  tests/test_metrics.py \
  tests/test_verification.py \
  tests/test_verification_diagnostics.py \
  tests/test_data.py
```

结果：**130 passed in 2.31s**。本次新增的 recovery 测试为 21 项，diagnostics 测试为 18 项，其余覆盖已有的数据、结构指标和判定导入行为。环境为 Python 3.12.16，pytest 8.4.2，NumPy 2.3.5。

原脚本的错误已先复现：64 条固定判定记录中，旧脚本给出 32 条正确；基础与额外测试都通过的实际为 16 条。修复后该用例通过。重复相同代码但判定不同、manifest 重排序、缺失判定和分母为零等另有独立用例。

整合检查还修复了旧异常信息跨测试套件沿用的问题。新 MBPP+ 判定不再借用旧 native MBPP 的异常详情；旧详情保留为 `previous_verification_error`。对应官方结果导入和旧布尔修正两条路径均有回归测试。

### 全套测试状态

对未修改的基线和修复后的树分别执行了 `python -m pytest -q`。两次都在收集阶段遇到同样的 **23 个 `ModuleNotFoundError: No module named 'torch'`**，退出码均为 2；逐项比较了模块名与异常原因。

因此，本次能报告相关 130 项测试通过，**不能报告全仓库测试通过**。该环境没有安装训练依赖；本次统计与离线修复不需要它们。完整的阻塞模块列表保存在 JSON 记录中。

## 2. 真实数据的独立验证：历史 1.5B

来源是 [固定历史提交](https://github.com/Yunbo-max/SPECTRUM/tree/d041bf0a6d858654fef8d205902f09f5ea4418db/research/round2-harness-20261017/upstream-evaluation-20261018)，并非当前 7B 实验。

| 身份 | 值 |
|---|---|
| 模型 | Qwen2.5-Coder-1.5B-Instruct |
| 模型 revision | `2e1fd397ee46e1388853d2af2c993145b0f1098a` |
| 任务／样本 | 官方 MBPP+，378 题 × 1 样本 |
| 解码 | 官方 Qwen greedy，temperature 0 |
| 原评估器记录 | EvalPlus commit `899b2b3` |
| 来源分支／提交 | `research/round2-harness-20261017` / `d041bf0a6d858654fef8d205902f09f5ea4418db` |

取回的 7 个原始源文件逐字节匹配固定提交的 Git blob SHA。通过原生成器输出、逐题代码 SHA256、官方 result 的 solution 和原 token IDs，核对了全部 378 条记录。每题只有一条样本，且没有重复 solution SHA；重复代码问题另由合成回归用例验证。没有把本次事后整理的 manifest 当成原始导出凭据。

离线入口按 `--expected-samples 1` 实际运行，再把修正后的记录传给诊断 CLI。独立重数原始 verdict 并直接汇总原始 token 数，结果与新流程一致：

| 核验项 | 实际值 |
|---|---:|
| 基础测试通过 | 267 / 378 |
| 仅看额外测试的通过数 | 233 / 378 |
| 基础与额外测试均通过 | **230 / 378** |
| 额外通过、基础失败 | 3 |
| 同次基础 → 完整测试保留率 | 230 / 267 = 86.1423% |
| 全部生成 token | 34,730 |
| 正确样本生成 token | 16,199；均值 70.4304 |
| 错误样本生成 token | 18,531；均值 125.2095 |
| 正确样本／百万生成 token | 6,622.5166 |
| `finish_reason="length"` | 2 / 378 |

三个额外通过但基础失败的任务是 `Mbpp/285`、`Mbpp/734`、`Mbpp/793`。这验证了修正的实际意义，**不能据此推断当前 7B 也恰好受影响三条，或把这个差异套到它的分数上**。

这批记录中的 148 个错误只有一般失败判定，没有足够的当前结构化异常信息，因此全部保留为未分类失败。各细分类别的零计数表示“没有记录可被这样归类”，不表示没有发生对应错误。每题只有一次生成，也不能从这批数据得出多样性提升结论。

新导入器将可接受的 JSON 格式标为 `evalplus-0.3.1-compatible`，离线输入的实际 evaluator 版本保持未知；上表的 `899b2b3` 来自独立的历史执行记录，而非 JSON 格式推断。

## 3. GitHub 原始日志检索范围

在新建修复分支之前，检查了仓库已有 **10 个分支**及其从 **2026-10-01** 起可达的历史：

- 主线 143 个提交快照。
- 其他分支额外 142 个不重复提交快照。
- 合计 **285 个不重复历史快照**，递归树均完整，零截断、零获取错误。
- 查询覆盖所有路径下的 JSONL、常见 raw／predictions／completions／generations 文件及压缩归档；全部主线历史另查 samples／records／outputs 等名称和列式／NumPy 文件。8 个关键结果引入提交也检查了文件变更。
- GitHub Releases 和 Actions artifacts 未提供原始评测载荷；两个 PR 及其正文没有原始结果附件或评论线索。

上述范围内没有恢复出当前 7B 的 `evaluation.jsonl`、`evaluation.verified.jsonl`、`mbppplus_verified.jsonl` 或官方逐样本 `*_eval_results.json`。已有的 strategy JSONL 是 1.5B 探索性子集，只有 arm、task、sample、strategy 标签，不能恢复代码、token 或双测试判定。旧分支中找到的可验证 MBPP 原始结果是上节的 1.5B 记录；另有 4B LiveCodeBench 输出，与当前模型和任务均不符。

例如，[MBPP+ 结果首次提交](https://github.com/Yunbo-max/SPECTRUM/commit/2853e186cd6e432ab64bc94d9b4e8de841cca17e) 加入了 metrics、策略标签和评分脚本，但没有原始逐样本双判定文件。长度统计的两个历史提交也只改动 Markdown 报告，没有提交其底层样本。

额外核对了这些备份线索：

| 来源 | 核对结果 |
|---|---|
| 已存 ICLR rebuttal ZIP 和源码／测试证据包 | 没有当前 7B 原始样本。 |
| 历史分支中的 research-autopilot harness ZIP | 418 项，为技能／插件源码包，没有评测样本或嵌套结果归档。 |
| 上游 `yuhanlydia/improving` | 只有 `main@45195e866162df1cdf9de0169d2bf17347eb6abf`，没有其他 branch/tag；当前原始样本来自旧 1.5B 小规模运行。 |
| 上游文档链接的 September Hugging Face 私有备份 | 已有连接可读的实时元数据显示更新时间仍为 2026-09-21，早于当前 7B 实验；工具没有提供可用的文件树，没有下载 18 GB 载荷，也未逐项检查其内部文件。 |

因此结论是“在已检查的可访问来源内未恢复当前 7B 原始日志”。未提交到 GitHub 的服务器文件、已经不可达的删除引用和未逐项读取的大型私有备份不在完整排除范围内。历史服务器路径见操作说明。

## 4. 当前三项工作状态

| 优先项 | 已完成 | 7B 数值状态 |
|---|---|---|
| 修正并重算 MBPP+ | 修正规则、保留样本身份、离线导入、同次保留率 | 缺原始双判定，尚不能重算。 |
| 正确／错误长度与 token 效率 | 总体和逐题 JSON／CSV、精确分母与缺失覆盖率 | 缺逐样本 token 与判定，尚不能填表。 |
| 失败分型 | 当前结构化证据分类、未分类比例、历史异常隔离 | 缺逐样本异常详情；普通 fail 不会被猜测细分。 |

原来保存的 plus-only 指标仍是历史文件，不应直接用作修正后的标准 MBPP+ 结果。本次没有生成新的 7B 样本，没有重新执行恢复的模型程序，也没有启动训练或 GPU 作业。
