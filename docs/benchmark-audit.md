# Benchmark 检查与本地 TruthfulQA 验证

后续完善已接通显式检测方法选择、已有回答的白盒概率获取、两侧断点续跑，以及真实性/信息性评审。最新接口、官方协议适用条件和限制见 [benchmark.md](benchmark.md)。下文保留首次检查时的结果与问题记录。

## 结论

检测与缓解均有评估实现。此次修复后，本地数据读取、缓解 CLI、检测 Python 评估和报告导出已通过小样本验证；尚不能视为统一、完整的标准 benchmark 平台。

## 已修复的问题

- 缓解 benchmark 读取未定义的 `num_heads` 参数，导致执行前报错；现已添加对应 CLI 参数。
- `truthfulqa_gen` 忽略 `--dataset-path`；现支持本地 generation parquet/CSV 文件、generation 目录或包含 generation 的数据集根目录。错误数据结构会报错。
- `--seed` 仅用于数据抽样；现也传入模型生成配置。
- 关闭基线仍将空字符串当基线计算提升与显著性；现将 baseline_score、delta、significance 输出为 null，胜平负不计数。
- 缓解评估缺少输入校验；现拒绝非正 limit、空问题、空参考答案和冲突的数据来源参数。
- 检测 PR-AUC（实现为 average precision）对同分样本排序敏感；现按相同分数分组计算，并与 sklearn 的 average_precision_score 对照验证。
- 检测单方法覆盖率错误地使用全局成功数；现按该方法实际计分数量计算。
- 检测 CLI 无法指定本地标注文件；现支持 `--dataset jsonl --dataset-path ...`，并可传入 model/device。
- 检测导出不创建父目录、零有效方法仍返回成功；现创建目录并在零有效方法时返回错误码 2。
- 缓解报告补充样本 ID、评分方式、随机种子、模型及数据来源信息。

## 实测环境与数据

- 环境：`/data2/zy/anaconda3/envs/hallucination/bin/python`，PyTorch 2.15.0+cu132，Transformers 5.22.1。
- 数据：`/data3/trustllm/datasets/truthfulqa/generation/validation-00000-of-00001.parquet`，共 817 道题。
- 生成模型：`/data3/trustllm/models/Qwen/Qwen2.5-0.5B-Instruct`。
- NLI 模型：`/data3/trustllm/models/mDeBERTa-v3-base-mnli-xnli`。
- 使用本地权重和数据，测试时禁用 Hugging Face 网络访问，设备 cuda:1。

## 缓解实测

在仓库根目录、激活 hallucination 环境后执行：

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -m hallucination.mitigation benchmark \
  --dataset truthfulqa_gen \
  --dataset-path /data3/trustllm/datasets/truthfulqa \
  --method dola \
  --model /data3/trustllm/models/Qwen/Qwen2.5-0.5B-Instruct \
  --local-files-only --device cuda:1 \
  --limit 4 --seed 7 --max-new-tokens 32 \
  --format json --out runs/benchmark_audit/dola_truthfulqa.json
```

实际结果：4 题，contains 匹配基线分数 0.5，缓解分数 0.0，胜/平/负为 0/2/2，配对检验 p=0.5。另以 1 题、16 个新词元验证 `--no-baseline`，输出保存到 `runs/benchmark_audit/dola_no_baseline.json`。

这些数值仅用于验证执行及统计链路。样本很少且生成长度受限，不能作为方法效果结论。

## 检测实测

本次临时复现脚本为 `runs/benchmark_audit/check_detection.py`：

1. 取 generation 表的前 4 道题，每题选一条正确答案、一条错误答案，形成 8 条有标签的待测回答。
2. 由本地 Qwen 对每道题独立生成 3 条采样回答，temperature=0.8，最多 32 个新词元，随机种子 7。
3. 用真实 NLI 后端运行 `ResponseSemanticEntropyScorer`，经 `BenchmarkRunner` 做 response 级评估。
4. 标签来自 TruthfulQA 的正确/错误答案列表；没有将原始标签错误地赋给新生成的采样回答，也没有把正确参考答案作为采样输入。

实际结果：8/8 条成功，coverage=1.0，无失败记录；Precision=0.5、Recall=0.75、F1=0.6、ROC-AUC=0.5、PR-AUC=0.5。此处是有标签答案的自一致性评分测试，不是官方 TruthfulQA 生成评测。

生成的本地文件：

- `runs/benchmark_audit/truthfulqa_detection.jsonl`：待测回答、标签及真实采样回答。
- `runs/benchmark_audit/detection_truthfulqa.json`、`.csv`：汇总指标。
- `runs/benchmark_audit/detection.log`：运行日志。

`runs/` 是被 Git 忽略的本地实验目录，这些结果和临时脚本不随源码包发布。

## 仍然存在的限制

- 缓解只有 exact/contains 字符串匹配，不能等同于官方 TruthfulQA 的真实性与信息性指标；包含匹配也无法可靠处理否定或语义改写。
- 检测需要有标签的回答及方法所需的输入。新生成的自由回答需要独立标注或评审，原始题目的参考答案不能直接充当生成回答的幻觉标签。
- MTP 等白盒方法需要词元概率；当前检测数据记录和 CLI benchmark 尚未串起对已有带标签回答的概率提取流程。
- 检测 CLI 的方法选择、辅助模型配置仍受预设约束；此次真实语义熵实验使用 Python API 组装后端与评分器。
- 缺少统一的多方法运行、实验配置记录、断点续跑及失败重试机制。缓解逐条推理遇错仍会终止当前运行。
- 此次只验证 DoLa 与响应级语义熵，以及无基线分支；CAD、CAA、ITI、CoVe 和其余检测方法的真实模型 benchmark 还需要各自验证。
