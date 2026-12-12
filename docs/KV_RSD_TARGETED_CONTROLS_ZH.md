# KV-RSD：直接 scalar、同父模型对照与 CPU 审计

更新日期：2026-12-12。当前交付是实验代码及 CPU 软件验证；论文和历史实验结果保留当前版本。真实 7B 校准、生成、SFT 与新评估由下面的运行入口在实际主机上执行。

## 这次增加什么

| 功能 | 入口 | 结果 |
|---|---|---|
| 直接拟合每个 K/V 模块的 scalar | `calibration.gain_learning.parameterization: per_module_scalar` | 真正优化 alpha，不先拟合向量再平均 |
| 同一个 7B 父模型的一轮分叉 | `scripts/run_kv_rsd_fork.py` | Native / Reference + Learned / Direct Scalar + Learned |
| 匹配实际 probe KL | 同一脚本的 `matched-plan` | 显式追加较强算子向 identity 缩放的分支 |
| 已有 operator 日志分析 | `scripts/analyze_kv_rsd_audit.py operators` | selected gains、loss、KL、接受状态和实际阶段成本 |
| 已有正确结构对齐与抽样 | 同一脚本的 `census` | 三种结构八格表、任务 bootstrap、预算分解与固定抽样 |
| 按清单取回原始代码 | `scripts/export_kv_rsd_program_audit.py` | 本地盲审代码目录、完整对方正确池、空白标注表 |

原有 `basis_mode: isotropic` 继续表示 vector fit → mean。这次的直接 scalar 是独立参数化，旧方法定义及输出目录不变。

## 1. 直接 scalar 的实现

保持 `methods: [spectral_learned]`，设置：

```yaml
calibration:
  gain_learning:
    parameterization: per_module_scalar
```

对每个选中的 K/V linear output 学习一个 alpha，算子为 `alpha * I`。默认中间层与末层的 K/V 对应四个 scalar，跨 token 和该模块的输出坐标共享。原生模型参数被冻结，alpha 从 1 开始，直接通过参考 completion loss 反向传播。默认 bounds、八步投影更新、回溯、40 fit / 10 guard / 8 native probes、KL 预算和最终折叠检查与 Learned 相同。

Direct Scalar 不计算参考协方差或特征基。每轮写 `scalar_targets.json`，记录实际模块尺寸、dtype、bias、模型身份，以及 `geometry_kind: none_direct_scalar`。它不写一份假协方差文件。Fit references 仍提供监督，guard 只用于最终候选检查。

普通谱增益默认使用 `parameterization: spectral`。两个模式均在生成结束恢复原生权重，再进入同一个普通 SFT。Continual-gain 的固定谱坐标记忆暂不支持 scalar；错误配置会明确拒绝，不会静默采用另一种实现。

## 2. 准备同父模型的 7B 单轮实验

### 输入

- 实际保存的 Qwen2.5-Coder-7B 原生 checkpoint，包括模型权重、配置和 tokenizer。
- 现有 MBPP 291 / 50 / 30 / 500 四份数据；沿用原始划分。
- 仓库的训练环境；依赖见 `pyproject.toml` 的 `train`、`test` 和 `analysis` extras。

历史 Learned 配置使用 `checkpoint_retention: latest`，所以 R9 可能已被 R10 替换。**可以直接从现存 R10 开始一个新的 R10→R11 机制对照，无需补跑 R9。** 若 R9 确实保留，也可用 R9。`--parent-round` 必须填写实际轮次。

在新 checkout 中更新源码；旧运行继续使用其原来的源码版本和目录。新入口不复用历史 Plain R10，因为它不是同一个父模型的普通生成分支。

### 创建计划：CPU，不运行模型

将 checkpoint 参数替换为实际目录：

```bash
python scripts/run_kv_rsd_fork.py plan \
  --parent-checkpoint /absolute/path/to/native/round_10/model \
  --parent-round 10 \
  --data-root data/mbpp \
  --output-root runs/kv_rsd_parent_r10

python scripts/run_kv_rsd_fork.py status \
  --output-root runs/kv_rsd_parent_r10
```

计划固定父权重、数据、源文件、采样与 SFT 配置，并在 `configs/` 下写三个 arm 配置。每个 arm 的运行目录起初为空。创建相同计划时可用 `--reuse-plan`；参数改变应建立新根目录。

三个分支都只做一轮。目录中的 `round_1` 是此次分叉的局部轮次，`fork_plan.json` 记录真实父轮次和子轮次。它不能被当作 direct scalar 的十轮轨迹。

### 运行

单独运行一个分支：

```bash
python scripts/run_kv_rsd_fork.py run \
  --output-root runs/kv_rsd_parent_r10 --arm native --execute

python scripts/run_kv_rsd_fork.py run \
  --output-root runs/kv_rsd_parent_r10 --arm vector --execute

python scripts/run_kv_rsd_fork.py run \
  --output-root runs/kv_rsd_parent_r10 --arm scalar --execute
```

也可以明确串行运行这三臂：

```bash
python scripts/run_kv_rsd_fork.py run \
  --output-root runs/kv_rsd_parent_r10 --all --execute
```

中断后在相同源码、父模型和配置下加 `--resume`。已完成的分支只验证其回执；部分完成的分支继续原进度。并发写入同一个实验组会被进程锁阻止。

首个分支完成的同父模型初始评估，可在核对父权重、源码、任务顺序、decoder、seed、运行环境、原始结果和完整 hash 后供其他分支复用。复用会写 `base/reuse.json`，不复制原分支的耗时为新的实际开销。已有自己的部分 base 输出时，继续该分支原来的生成进度。

现有生成器本来就按任务／批次／轮次／阶段重新设置 seed，且不把方法名放入 seed。新入口保留这个规则，并核对实际 `batch_seed`。Vector 与 Scalar 还必须有相同的 native probe、fit/guard 编码输入与父模型身份。

主协议保持 291×16 条训练生成、全部输出普通 SFT、6144 总训练长度、4096 最大生成长度和 500×64 原生学生评估。真实 token 账目由各分支分别记录。新的 matched-success 指标需使用这几个新分支共同满足资格的任务，不沿用旧 309／328 题。

## 3. 可选的实际 KL 匹配

Vector 与 Scalar 的原始部署记录可用后：

```bash
python scripts/run_kv_rsd_fork.py matched-plan \
  --output-root runs/kv_rsd_parent_r10
```

该命令读取 `selected.probe_kl.mean`，核对共同父模型和输入，将较小实际 KL 作为目标，创建较大 KL 一侧的缩放分支。两边已经在容差内、目标接近数值零、出现 identity fallback 或记录不完整时，不创建一个名义上的匹配实验。

第四臂单独执行，`--all` 只覆盖原三臂：

```bash
python scripts/run_kv_rsd_fork.py run \
  --output-root runs/kv_rsd_parent_r10 --arm matched --execute
```

所有模块共享一个路径系数 `s`：`T(s) = I + s * (T_source - I)`。代码先测有限网格，再细化局部目标交叉区间；不假设 KL 全局单调。匹配容差为 `max(1e-5, 0.02 * target_kl)`。最终候选重新接受实际 folded fit / guard / KL 检查，guard 不用于挑选替代候选。

Matched 分支先验证原始未匹配算子与源分支的 hash 及 selected KL 一致，再进行缩放。来源不符、未找到可接受匹配或最终检查失败时，写完整记录并在生成和 SFT 之前停止该匹配分支。不会扩大容差或把 identity 回退标为成功匹配。

`learned_gains.json` 中顶层 `selected` 和 `modules.*.selected_gains` 始终表示最终部署；完整原始拟合结果在 `unmatched`，匹配过程在 `kl_matching`。`gain_kl_matching.resources.json` 单独记录这一步的耗时。

## 4. 读取已有 operator 日志：CPU

既可以读取历史 Learned run，也可以读取新 fork 的一个 learned arm：

```bash
python scripts/analyze_kv_rsd_audit.py operators \
  --run-dir runs/spectrum_7b/spectral_learned_7b_r10_4096 \
  --rounds 1 2 3 4 5 6 7 8 9 10 \
  --output-dir runs/kv_rsd_cpu/operator_history
```

输出 `operator_audit.json`、`operator_rounds.csv`、`operator_modules.csv` 和 `operator_resources.csv`。工具仅从 `selected` 读取最终 loss、KL 和 gains；candidate 单独保留，缺失值保持缺失。

Gain 统计包含分位数、均值、标准差、距 identity 的 Frobenius 位移及非均匀部分。阶段耗时读取已有 resources；外层 elapsed 已包含 attempts 时不再重复求和。不同轮次、不同层和不同方向均是描述单位，不伪装成独立训练重复。

原始日志在实验机器时，可继续使用：

```bash
python scripts/collect_learned_gains.py \
  --run-dir runs/kv_rsd_parent_r10 \
  --output runs/returns/kv-rsd-parent-r10-receipts.zip
```

收集器现已包含 scalar targets、KL 来源／失败记录、fork plan/status 和 base reuse 回执。仍排除权重、完整程序 JSONL 与精确 token 输入。

## 5. 类别对齐、预算分解和代表性抽样：CPU

对仓库已有 7B R10 完整指标可直接执行：

```bash
python scripts/analyze_kv_rsd_audit.py census \
  --plain-metrics rounds/20261115-complete-results/sevenb_fresh/c37_plain_round_10.metrics.json \
  --learned-metrics rounds/20261115-complete-results/learned_artifacts/learned_7b_round_10.metrics.json \
  --output-dir runs/kv_rsd_cpu/r10_identity
```

工具检查共同协议和完整计数，输出 AST / CFG / Exact 的八格表、逐任务贡献和配对任务 bootstrap。候选预算分解按实际 `n` 与共同 `k` 计算，分成独有 singleton、独有重复类别和共享类别频次变化三部分。

默认保留上次固定的抽样算法、seed 和排序，生成相同的 40 任务／135 类（Learned 70、Plain 65）清单，以及各级入样概率和权重。这里的“独有”仅指另一方当前输出池未观察到。该工具不给指纹分配算法语义。

可用同一接口读取 1.5B 或其他已有方法的完整指标，并通过 `--plain-label` / `--learned-label` 指定显示名称。输入协议必须一致；不能将 512 与 4096、不同任务集或不同抽取规则混成同一对照。

## 6. 按固定清单导出原始代码

原始程序在实验机器上时，把下面两份 verified JSONL 路径替换为实际文件：

```bash
python scripts/export_kv_rsd_program_audit.py \
  --focal-manifest runs/kv_rsd_cpu/r10_identity/focal_class_manifest.csv \
  --plain-metrics rounds/20261115-complete-results/sevenb_fresh/c37_plain_round_10.metrics.json \
  --learned-metrics rounds/20261115-complete-results/learned_artifacts/learned_7b_round_10.metrics.json \
  --plain-jsonl /absolute/path/to/plain/round_10/evaluation.verified.jsonl \
  --learned-jsonl /absolute/path/to/learned/round_10/evaluation.verified.jsonl \
  --tasks-jsonl data/mbpp/eval.jsonl \
  --output-dir runs/private/kv_rsd_program_audit
```

当原始代码与已有 boolean 正确标签在不同文件时，使用 `--plain-labels-jsonl` 和 `--learned-labels-jsonl`；按 task/sample ID 连接。工具不会从任意 status 字符串猜测成功，不执行程序或改变既有标签。

输出包含盲审目标、每个任务完整的对方去重正确池、空白标注 CSV 和单独的私有映射。缺失或哈希不符的目标保持原抽样位置，并在 retrieval report 中列明，不替换成方便展示的例子。程序包只导出到本地，默认忽略 Git 提交。

建议两位审阅者独立填写 A（不同算法策略）、B（同策略下实质实现变化）、C（局部写法或冗余变化）、D（无法确定），另外记录质量 flags 和比较依据。给审阅者完整对方池；只比较最近的一段代码不能证明某策略缺席。汇总时使用固定入样概率和任务聚类，不把 135 类当成相互独立的程序样本，也不由局部标注外推整个池的语义 C64。

## 7. 软件验证与运行记录

本次 CPU 验证覆盖 direct-scalar autograd、有限差分、无协方差路径、原谱方法、fold/restore、最终 KL 复查、非单调路径、输入／来源 hash、断点恢复、base reuse、审计缺失值、资源时间账目以及代码盲审导出。新分析 CLI 也已在仓库真实 7B R10 指标上运行，与既有类别计数、预算分解和冻结抽样完全一致。

具体测试数量和命令见本次 [交付记录](../rounds/20261212-kv-rsd-targeted-controls/README.md)。这些是软件与已有数据分析的验证，真实 7B 新分支的数值结果由后续运行产生。
