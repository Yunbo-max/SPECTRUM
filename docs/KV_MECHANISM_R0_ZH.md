# K/V 机制实验｜历史复用与新 R0 分叉

历史学生 checkpoint 已删除。保留原论文及所有旧结果，不重建 R9/R10。新实验使用公开 Qwen2.5-Coder-1.5B-Instruct 做一次 R0→R1，研究同父模型下的局部效应。旧 R10 与新 R1 不配对，不把局部结果当成十轮的因果解释。

## 复用范围

| 已有材料 | 现在可做 | 边界 |
|---|---|---|
| 7B 两臂各十轮，500 题 × 64 次 | 相邻轮结构交集、新观察、未再观察、碰撞率，已有 Ck 和 matched-success | 只使用已有测试标签，不能判定遗忘 |
| 1.5B R5、7B 长期、扩展测试、旧解码对照 | 保留为背景与既有证据 | 禁止把旧臂并入新对照 |
| 40 题 135 类清单 | 如原始 JSONL 仍在，按[原指南](KV_RSD_TARGETED_CONTROLS_ZH.md)导出并盲审 | 哈希不能还原源程序，缺失项不替换 |
| 历史模型激活、固定答案 likelihood | 无法从指标恢复 | 新测量绑定新父模型和学生 |

复现[历史统计](../rounds/20261214-kv-mechanism/transitions.json)只需 CPU 和 NumPy。每次以题为单位重抽整条配对轨迹，10,000 次。跨轮重现率限两臂 R1–R9 均有正确样本的题。碰撞率为从同题正确池不放回取两次标签相同的概率，使用两臂十轮均至少两个正确样本的固定题群。

```bash
python scripts/kv_transition_audit.py > /tmp/kv-transitions.json
cmp /tmp/kv-transitions.json rounds/20261214-kv-mechanism/transitions.json
```

## 预先固定的预算

| 训练臂 | 操作 | 用途 |
|---|---|---|
| native | 原生成器 | 基准 |
| scalar | 14、27 层 K/V 各一个直接学习的标量 | 测简单缩放 |
| key / value | 分别只学习两个 K 或两个 V 标量 | 比较两个干预通路 |
| vector | 参考方向和学习增益 | 对比非均匀性 |
| random | 随机正交基，重新拟合增益 | 对比基的选择 |
| temperature（可选） | 训练生成 T=1.0，评估仍为 0.8 | 固定输出温度对照，未做 KL 匹配 |

每个 seed 独立从同一 R0 开始。固定 data seed 42，训练及采样 seed 43/44/45，SFT 按原管线使用 seed+1。随机基使用对应 seed。每个学生 291×16 原始输出，40 fit、10 guard、8 probe，512 新 token，1024 prompt，SFT 1536、LoRA r8、一轮，评估 500×32。训练样本数和轮数固定，实际 token 不保证相同。每 seed 父评估复用一次。新 C32 不与旧 C64 混算，无法回答只在 k=64 出现的效应。

| 阶段 | 累计 SFT | 累计主要生成条数 |
|---|---:|---:|
| seed 43 pilot，native + scalar | 2 | 57,312 |
| seed 43 core | 6 | 139,936 |
| 三 seed core | 18 | 419,808 |

条数不含校准 probe。额外温度或 matched 分支每 seed 每臂再加 20,656 条。先测 pilot，按实际时限决定完成的阶段，不据分数挑选 seed、臂或继续条件。只完成 pilot 或单 seed 时按探索性结果报告。每个学生保留合并权重约 3.1 GB（BF16 估计），18 个约 56 GB，另为父权重、生成文件、缓存及临时保存留空间。不要删除受校验的文件。

## 实验机命令

Linux、CUDA BF16、可用的 bubblewrap 和原训练依赖。验证器需要可运行的用户命名空间，预检失败不回退到裸机执行。全程使用同一个干净 checkout。以下命令在仓库根目录执行。已有同版本本地模型或数据可直接指定路径，避免重复下载。

```bash
set -e
python -m pip install -e '.[train,test]'
python -c 'from improving.native_sandbox import qualify_sandbox; print(qualify_sandbox())'
MODEL=models/qwen25-coder-15b-r0
DATA=data/mbpp
if [ ! -d "$MODEL" ]; then
  python -c 'from huggingface_hub import snapshot_download; import sys; snapshot_download("Qwen/Qwen2.5-Coder-1.5B-Instruct",revision="2e1fd397ee46e1388853d2af2c993145b0f1098a",local_dir=sys.argv[1])' "$MODEL"
fi
if [ ! -d "$DATA" ]; then
  python -m improving.cli prepare --dataset mbpp --output-dir "$DATA" --seed 42 --revision 4bb6404fdc6cacfda99d4ac4205087b89d32030c
fi
for S in 43 44 45; do
  python scripts/run_kv_rsd_fork.py plan --parent-checkpoint "$MODEL" --parent-round 0 \
    --mechanism-seed "$S" --data-root "$DATA" --output-root "runs/mech-r0-$S" --reuse-plan >/dev/null
done
R=runs/mech-r0-43
python scripts/kv_mechanism.py pilot "$R" --execute
python scripts/kv_mechanism.py cost "$R"
```

plan 只写配置并绑定模型、数据、代码哈希。架构检查不能替代核实输入确为指定官方版本。cost 分开列出父评估和各学生阶段秒数，剩余时间按已完成最慢学生粗估，未计新 seed 的父评估、文件校验和额外诊断，向量校准可能更慢。以下命令复用完成的臂。--hours 是单次调用的软时限，只在臂之间检查，不能保证正在执行的臂准时结束。未完成则用原命令续跑，SFT 中途停止可能要重做该阶段。

```bash
python scripts/kv_mechanism.py core "$R" --hours 12 --execute
python scripts/kv_mechanism.py report "$R" > "$R/report.json"
python scripts/kv_fixed_probes.py attention "$R" "$R/attention.json"
python scripts/kv_fixed_probes.py track "$R" "$R/likelihood.json"
```

诊断输出用新文件名，不覆盖旧记录。其余两个 seed 在预算允许时继续。

```bash
for S in 44 45; do
  R="runs/mech-r0-$S"
  python scripts/kv_mechanism.py core "$R" --execute
  python scripts/kv_fixed_probes.py track "$R" "$R/likelihood.json"
done
python scripts/kv_mechanism.py report runs/mech-r0-{43,44,45} > runs/mech-r0-report.json
```

不要用 --all 启动 pilot。通用入口 --all 会加跑固定温度，core 则只跑六臂。可选控制如下。仅当两臂均非 identity 且部署 KL 有可匹配差异时才生成 matched 计划。匹配失败保留记录，不纳入匹配结论。matched 只用于 vector 与 joint scalar，单独用原 status 和各臂 evaluation.metrics.json 核查，不计入主报告。

```bash
R=runs/mech-r0-43
python scripts/run_kv_rsd_fork.py run --output-root "$R" --arm temperature --resume --execute
python scripts/run_kv_rsd_fork.py matched-plan --output-root "$R"
python scripts/run_kv_rsd_fork.py run --output-root "$R" --arm matched --resume --execute
```

## 统计与机制判断

- 主终点为 AST C32。四个预定差值为 scalar−native、key−value、vector−scalar、vector−random。按题先跨 seed 平均，再做 10,000 次配对任务 bootstrap。主终点另报 Bonferroni 98.75% 区间，四项合计名义 95%。同时列出每 seed 差值。任务区间不涵盖初始化或训练随机性的总体方差。
- Pass@1、Pass@32 用比例，CFG C32、固定成功数 AST M4 为辅助终点。M4 限所有核心臂及所报 seed 均至少四次成功的同一批题。报告全部 identity 回退、实际 KL、训练 token、可解析率和重复结构。训练集 AST 不代表正确。差异不显著不能证明等效，K/V 各自拟合的强度可能不同。
- attention 从训练侧第 9–40 个 prompt 取末位置，独立于校准 probe。使用 eager attention，比较 K/V 五档交叉（含 identity）、已完成的学习算子和五次 vector 保谱正交旋转。记录逐题 attention 熵、峰值、距离、输出范数、相对残差比例和原始输出 KL。旋转仅做前向，无法直接推断学生效果。该 KL 与求解器的原生续写前缀 KL 分开解释。
- track 只据 R0 正确池划分 singleton 和重复 AST。每 seed 最多 64 道同时具有两类的题，每题各固定一个原始回答，所有学生复用相同 token 和 prompt。记录带原有终止符的整段回答每 token 平均 logp 以及两类相对父模型的变化差。该面板依赖有限采样和初始频率，不估计全局遗忘率，不参与调参。
- 7B 不列入默认重跑。若后续需要跨规模复核，可用[原 7B 入口](KV_RSD_TARGETED_CONTROLS_ZH.md)和官方原生模型，明确传 --parent-round 0，并在新协议副本中使用隔离验证器。只报告为新的 7B R0→R1。
