# 双模式浏览器检查

三个脚本使用真正的 Chromium 点击页面。`preset.browser.cjs` 遍历中英文全部可用预设场景与方法；`live.browser.cjs` 执行本地模型推理、16 种方法、ITI 拟合和停止；`controls.browser.cjs` 验证环境表单、输入保护、运行互锁、版本弹窗。

先启动独立测试服务，避免把测试模型配置写入使用中的服务：

```bash
cd /path/to/HalluLLM
HALLULLM_DEMO_PORT=19876 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  conda run --no-capture-output -n hallullm python web_demo/server.py
```

另一个终端运行（需要 Playwright 和 Chromium，可使用已有安装）：

```bash
export DEMO_URL=http://127.0.0.1:19876
export PLAYWRIGHT_MODULE=/path/to/playwright
export CHROMIUM_EXECUTABLE=/path/to/chromium
export AUDIT_OUTPUT=/tmp/hallullm-audit
export DEVICE=cpu
node tests/web_demo/preset.browser.cjs
node tests/web_demo/controls.browser.cjs
node tests/web_demo/live.browser.cjs
```

`live` 支持 `MODEL_PATH`、`EMBEDDING_PATH`、`NLI_MODEL`、`TRUTHFULQA_PATH`。默认在 `TRUSTLLM_MODELS_ROOT` 指定的目录寻找 SmolLM2-135M-Instruct 和 MiniLM；TruthfulQA 默认从 `TRUSTLLM_DATASETS_ROOT` 解析。测试前准备模型和数据集，或覆盖对应路径。`DEVICE` 默认 cpu。拟合使用 TruthfulQA 前 8 题、official 协议，探针写入 `AUDIT_OUTPUT/iti-probe.json`。

`controls` 使用本机模型列表中的 SmolLM2 条目测试键盘下拉选择。它拦截环境配置写入，并用 UI 状态夹具测试运行互锁；模型校验、模型列表和设备接口仍访问真实服务。一键更新的成功/失败响应是模拟的，不会执行仓库更新。`preset` 也拦截初始化配置写入，避免影响同时进行的实时测试。

脚本把逐项结果 JSON 和截图写入 `AUDIT_OUTPUT`，任一检查失败返回非零退出码。Python 回归测试：

```bash
NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost \
  OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  conda run -n hallullm python -m pytest tests -q -rs
node tests/web_demo/test_env_card.cjs
```

本机 HTTP_PROXY 会把本地 urllib 请求转发到代理，所以测试需要显式设置 NO_PROXY。
