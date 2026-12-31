# dsh-two-ears

DSH（DeepSeek Harness）插件：**多引擎本地离线语音识别 / 字幕生成**。两只耳朵 = 两个引擎：**TinyASR**（38 个多语言语言包）+ **hKomi Transcribe**（日语专用，transcribe.cpp / Vulkan 或 CPU）。长音频自动静音切块、逐块转写、时间轴对齐合并，输出 SRT/TXT。

> 音频与文本全部在本机处理；插件不包含云 API、也不做翻译。

## 安装

在 DSH 的 **插件 → 添加插件** 里填 GitHub 源：

```
github:a776058959/dsh-two-ears
```

（也可以 clone 本仓库后填本地目录，或下载 tarball。）装完重载/重启 DSH。

## 使用

1. **设置 → DSH ASR 语音识别**：选择引擎，下载并启用模型。
   - TinyASR：38 个语言包（每个约 29–38 MB），可搜索、下载、勾选启用（可多选；启用多个时转写要说明语言）。
   - hKomi：5 个日语量化模型（Nano Q8_0 推荐 / Nano Q6_K / Nano Q4_K_M / Pico Q8_0 / Pico Q6_K），单选启用；推理后端可选 自动 / Vulkan GPU / CPU。
   - 模型下载走 hf-mirror.com，失败回退 huggingface.co。
2. **会话里发 `/dshasr`**：给当前会话放行转写工具 `dshasr_transcribe`（可带消息：`/dshasr 帮我转写 D:\videos\clip.mp4`）；`/dshasr off` 关闭。新会话默认未启用。
   - 工具 `dshasr_transcribe` 常驻在每个会话的工具列表里（定义固定不变），`/dshasr` 只切换会话放行状态——**不改工具列表，长会话里开关不会破坏模型提示缓存**。未启用的会话调用会被拒绝。
3. **让模型转写**：把本地音频/视频路径告诉模型，模型调用 `dshasr_transcribe`（参数 `path`、`language?`、`engine?`、`output?`）。
   - ≤300 秒：直接内联返回文本 + 词级时间戳。
   - >300 秒：自动静音分析、切块、逐块转写、时间轴偏移回正、对齐合并，写到同目录 `<文件名>.srt/.txt`（或 `<output>.srt/.txt`），工具只返回摘要（模型需要内容时会读 SRT）。

### 自动流水线（`bin/hkomi/asr_auto.py`）

ffprobe 探时长 → ffmpeg 抽音轨转 16 kHz 单声道 → 流式 100ms RMS 自适应阈值找静音 → 在 `[0.5×max, max]`（默认 max=540s）选最靠后的静音段中点切块（找不到就缩到 `[0.25×max, max]` 找最长静音；仍没有才硬切并在摘要里标出）→ 逐块 ASR → 时间戳加切点偏移 → 句对齐/宽度≤64、行≤32、≤6 秒、单调不重叠 → 写 SRT/TXT。

### 依赖

- Windows x64；ffmpeg（PATH 或 WinGet 链接目录；可用环境变量 `TINYASR_FFMPEG` 指定，ffprobe 同目录）。
- Python 3（含 numpy）：用于 hKomi 桥（`hkomi_cli.py`）与流水线 `asr_auto.py`。**DSH 桌面版自带的运行时即可**（`~/.dsh/dsh-runtimes/*/dependencies/python/python.exe`，插件自动探测）；没有时设 `TINYASR_PYTHON` / `DSH_PYTHON` 指向一个 Python 3（带 numpy）。
- hKomi 运行时（transcribe.cpp DLL + Python 绑定）与 TinyASR CLI 已随插件打包在 `bin/`，无需另装。
- 数据目录：`$DSH_HOME/dshasr/`（旧版 `$DSH_HOME/tinyasr/` 首次加载自动迁移）。

## 结构

- `index.js`：Host 半——`/dshasr` 指令、常驻工具 `dshasr_transcribe`（按会话门控）、设置页 API `/dshasr/api`。
- `core.js`：双引擎状态、模型下载/删除/启用、`transcribe()` 调自动流水线。
- `catalog.js`：引擎与模型目录（引擎可扩展）。
- `client.js`：设置页（引擎切换、模型管理、hKomi 后端选择）。
- `bin/tinyasr-cli.exe`：TinyASR 引擎；`bin/hkomi/`：transcribe.cpp DLL、`pylib/transcribe_cpp`、`hkomi_cli.py`、`asr_auto.py`。
- `docs/DETAIL.md`：详细说明与模型侧使用要点。

## 测试

```
node test/core.test.mjs
```

需要本地有模型与 180 秒样例音频夹具（环境变量 `DSHASR_TEST_DATA`、`DSHASR_TEST_HKOMI`、`DSHASR_TEST_PCM`、`DSHASR_TEST_JOB` 可覆盖路径）；缺少夹具时测试会跳过。

## ASMR 防复读补写（可选，v0.6.0）

设置 → 「DSH ASR 语音识别」→ hKomi 引擎页底部有「ASMR 防复读补写（ONNX W8）」条目：可下载（约 623 MB，走 hf-mirror，失败回退 huggingface.co）、删除，并有补写开关。

- **开关打开（混合流程）**：hKomi 正常段保留词级时间戳；hKomi 发生复读/512-token 截断时，保留已有结果，只把丢失的缺口按静音切点切成 ≤12 秒小段，用 ASMR ONNX 模型（lycs-selling-doors/cohere-transcribe-2.0-nano-ja-galgame-asmr，W8A32）在 CPU 上补写，解码时使用 no_repeat_ngram_size=5 防止复读。
- **开关关闭（纯 hKomi）**：截断缺口由 hKomi 自己按静音切点切成 ≤45 秒小段重转（缺口补转，历史实测最全）。

实现：`bin/hkomi/asmr_hybrid.py`（纯 numpy 特征提取 + onnxruntime 贪心解码 + n-gram 屏蔽）；onnxruntime 运行时随插件放在 `bin/asmr/pylib`（CPU）；ASMR 权重按需下载到 `$DSH_HOME/dshasr/asmr/`，不进仓库。权重许可：GPL-3.0 + 非商用（见源模型仓库）。

## License

MIT（见 `LICENSE`）。内置的 transcribe.cpp 运行时与 TinyASR 语言包/程序遵循其各自许可，见 `bin/hkomi/licenses/` 及各上游项目。
