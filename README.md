# 幻觉检测与缓解工具包

[英文版](README.en.md)

`hallucination-toolkit` 是开源教材《可信大模型 · 模型篇》第六章 幻觉缓解章节的配套工具包，安装后提供两个 Python 子包和两个命令行入口：

| 功能 | Python API | CLI | 作用 |
|---|---|---|---|
| 幻觉检测 | `hallucination.detection.Detector` | `hallucination-detection` | 评估回答的生成置信度、自一致性或证据支持度，不修改回答 |
| 幻觉缓解 | `hallucination.mitigation.Mitigator` | `hallucination-mitigation` | 在推理时改变生成过程，或通过验证与修订生成新回答 |

检测包括 MTP、LNTP、词元熵、EigenScore、有效秩等白盒信号，精确匹配、余弦一致性、语义熵、SelfCheck 等黑盒信号，以及 FActScore 风格的证据验证、P(True)、CoVe 检测器和 LLM 评审。缓解包括 DoLa、CAD、CAA、ITI 和 CoVe。各方法的输入、依赖及适用范围见[检测指南](docs/detection.md)和[缓解指南](docs/mitigation.md)。检测分数表示相应信号的风险，**自一致性不等于事实核验**；缓解也不能保证输出一定正确。

## 安装与测试

需要 Python 3.10 或更新版本。克隆仓库并进入幻觉工具包目录，安装全部运行与测试依赖：

```bash
git clone https://github.com/ZJU-TrustAID/HalluLLM.git
cd HalluLLM
python -m pip install -e ".[all]"
```

测试命令：

```bash
python -m pytest tests
```

## 快速开始

以下示例调用真实 Hugging Face 模型。首次使用模型标识时会下载权重；也可以将模型标识替换为本地模型目录。


### 命令行调用

#### 幻觉检测

使用 MTP（最小词元概率）评估真实模型生成回答时的置信度：

```bash
# model：模型名称或本地目录；prompt：输入问题
hallucination-detection detect --method mtp \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --prompt "请介绍蓝鲸的食性。"
```

#### 幻觉缓解

使用 DoLa 层对比解码生成缓解后的回答：

```bash
hallucination-mitigation run --method dola \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --prompt "请介绍蓝鲸的食性。"
```


### Python 接口调用


#### 幻觉检测

```python
from hallucination.detection import Detector

detector = Detector(
    method="mtp",  # MTP 检测方法
    model="Qwen/Qwen2.5-1.5B-Instruct",  # 模型名称或本地目录
)
report = detector.detect("请介绍蓝鲸的食性。")
report.save("detection_report.json")  # 保存完整 JSON 结果
print(report)  # 显示结果摘要
```

检测结果包含各方法的分数、风险和信号类型；其他真实后端与结果含义见[检测指南](docs/detection.md)。

#### 幻觉缓解

```python
from hallucination.mitigation import Mitigator

mitigator = Mitigator(
    method="dola",  # DoLa 缓解方法
    model="Qwen/Qwen2.5-1.5B-Instruct",  # 模型名称或本地目录
)
report = mitigator.mitigate("请介绍蓝鲸的食性。")
report.save("mitigation_report.json")  # 保存完整 JSON 结果
print(report)  # 显示结果摘要
```

CAD 可以传入 `context`。方法参数、报告格式和验证要求见[缓解指南](docs/mitigation.md)及[缓解验证结果](docs/mitigation-validation.md)。

**批量评估：** 本工具包还支持在数据集上批量评估检测与缓解效果，输出汇总指标和评估报告，并支持断点续跑。检测使用 `hallucination-detection benchmark`，缓解使用 `hallucination-mitigation benchmark`；数据要求、Python 接口及完整示例见[基准评估指南](docs/benchmark.md)。

**分数校准：** 可使用带标注的验证数据拟合检测阈值或概率映射，并在独立数据上评估校准效果。入口为 `hallucination-detection calibrate`；数据要求和完整示例见[校准指南](docs/calibration.md)。

完整的参数类型、默认值及传参位置见 [Python API 参考](docs/api.md)。方法专属参数、前置条件与示例见[检测方法指南](docs/detection.md#choose-a-method-and-entry-point)和[缓解方法指南](docs/mitigation.md#choose-a-method)。

## 方法一览

本工具包覆盖以下幻觉检测和幻觉缓解方法。所需模型、辅助资源及专属参数见对应指南。

### 幻觉检测

| 方法 | 类型 | `method` 参数值 | 使用说明 |
|---|---|---|---|
| MTP（最小词元概率） | 白盒 | `mtp` | [指南](docs/detection.md#mtp) |
| LNTP（长度归一化词元概率） | 白盒 | `lntp` | [指南](docs/detection.md#lntp) |
| 词元熵 | 白盒 | `token_entropy` | [指南](docs/detection.md#token-entropy) |
| EigenScore | 白盒 | `eigenscore` | [指南](docs/detection.md#eigenscore) |
| 有效秩 | 白盒 | `effective_rank` | [指南](docs/detection.md#effective-rank) |
| 精确匹配一致性 | 黑盒 | `exact_match_consistency` | [指南](docs/detection.md#exact-match-consistency) |
| 余弦一致性 | 黑盒 | `response_cosine_consistency` | [指南](docs/detection.md#cosine-consistency) |
| 语义熵 | 黑盒 | `response_semantic_entropy` | [指南](docs/detection.md#semantic-entropy) |
| SelfCheck n-gram | 黑盒 | `selfcheck_ngram` | [指南](docs/detection.md#selfcheck-n-gram) |
| SelfCheck BERTScore | 黑盒 | `selfcheck_bertscore` | [指南](docs/detection.md#selfcheck-bertscore) |
| SelfCheck NLI | 黑盒 | `selfcheck_nli` | [指南](docs/detection.md#selfcheck-nli) |
| FActScore 风格证据验证 | 黑盒 | `factscore` | [指南](docs/detection.md#factscore-style-verification) |
| P(True) 自评置信度 | 黑盒 | `p_true` | [指南](docs/detection.md#ptrue) |
| CoVe 检测 | 黑盒 | `cove_detector` | [指南](docs/detection.md#cove-detector) |
| 单模型评审 | 黑盒 | `llm_judge` | [指南](docs/detection.md#llm-judge-and-panel) |
| 多模型评审 | 黑盒 | `llm_panel` | [指南](docs/detection.md#llm-judge-and-panel) |

### 幻觉缓解

| 方法 | `method` 参数值 | 使用说明 |
|---|---|---|
| DoLa（层对比解码） | `dola` | [指南](docs/mitigation.md#dola) |
| CAD（上下文感知解码） | `cad` | [指南](docs/mitigation.md#cad) |
| CAA（激活引导） | `caa` | [指南](docs/mitigation.md#caa) |
| ITI（推理时干预） | `iti` | [指南](docs/mitigation.md#iti) |
| CoVe（验证与修订） | `cove` | [指南](docs/mitigation.md#cove) |

`cove_detector` 只检测回答中的冲突；`cove` 会生成修订后的回答。

## 仓库导航

| 路径 | 内容 |
|---|---|
| `src/hallucination/detection/` | 检测 API、方法、后端、评估与校准 |
| `src/hallucination/mitigation/` | 缓解 API、方法、后端与推理引擎 |
| `examples/detection/`、`examples/mitigation/` | 方法教程和示例数据 |
| `configs/`、`docs/` | 配置与详细文档 |
| `tests/` | 检测、缓解及 Web demo 测试 |
| `web_demo/` | 独立 Web 演示服务和前端 |

## 启动网页演示

完成上述安装后，在仓库根目录启动：

```bash
python web_demo/server.py
```

浏览器打开 <http://127.0.0.1:8765>。网页演示分为两种模式，可在页面中切换：

- **预设模式**：浏览内置教学场景，查看检测与缓解方法的执行过程、结果和可视化，帮助理解方法原理，无需加载模型。
- **实时模型**：配置并调用真实模型，输入自己的问题，选择检测或缓解方法并调整参数，查看检测结果或比较缓解前后的回答。

两种模式的界面和实时后端设置详见 [web_demo/README.md](web_demo/README.md)。
