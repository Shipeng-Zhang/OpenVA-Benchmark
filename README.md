# OpenVA-Benchmark

OpenVA-Dialogue 的全量评测仓库，包含完整 F2F-100 固定输入与 OpenVA 评测代码。

## 内容

```text
scripts/                         OpenVA 回放、评分、显存采集与校验
datasets/flashav2av_f2f_100/       100 cases、552 turns、552 段固定 WAV
```

## 安装与校验

使用 Python 3.10/3.11，系统需要 `ffmpeg` 和 `ffprobe`。

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/validate_bundle.py
```

最后一条命令不加载模型，逐一验证 100 cases / 552 turns 的映射、输入音频格式，以及输入音频的 SHA-256。552 个输入包含 550 段合成语音、1 段静默、1 段非语言声音

模型权重不随仓库分发。按所需指标准备：

| 指标 | 外部依赖 |
|---|---|
| WER / CER | FunASR SenseVoiceSmall；参考为实际生成文本 |
| LSE-C / LSE-D、A/V Sync | `joonson/syncnet_python` 与 `syncnet_v2.model` |
| VBench | VBench 官方工程及其依赖/权重 |
| Face ID | InsightFace antelopev2 |
| Voice ID | `microsoft/wavlm-base-plus-sv` |
| Listener Naturalness | Qwen2-VL-2B-Instruct，本地模型目录 |
| 可选 motion quality | VideoAlign / VideoReward 及其独立运行环境 |

默认外部目录为 `external/`，可用 `OPENVA_BENCHMARK_DATA_ROOT` 指定另一根目录。SyncNet 默认放在 `external/eval_tools/syncnet_python/`，VBench 在 `external/eval_tools/VBench/`，身份模型在 `external/eval_models/identity_motion/`。各脚本的 `--help` 提供路径覆盖选项；VBench 可通过 `--vbench-python` 使用单独环境。

## OpenVA：完整 100 cases / 552 turns

先在外部启动被测服务。

```bash
python scripts/run_f2f_eval_100.py \
  --base ws://127.0.0.1:7860 --output runs/openva100
```

回放固定遍历全部 100 cases 和 552 个输入。

OpenVA 的离线评分统一使用全量入口：

```bash
python scripts/evaluate_openva_full.py \
  --run-dir runs/openva100 --stage media --device cuda:0

python scripts/evaluate_openva_full.py \
  --run-dir runs/openva100 --stage identity --device cuda:0 \
  --avatar-reference /path/to/avatar.png --default-voice /path/to/voice.wav

python scripts/evaluate_openva_full.py \
  --run-dir runs/openva100 --stage avsync --device cuda:0

python scripts/evaluate_openva_full.py \
  --run-dir runs/openva100 --stage latency
```

`media` 计算 WER / LSE / VBench；`identity` 计算 Face ID / Voice ID；
`avsync` 遍历运行中的全部可评分 speaking segments
`latency` 从全部 case 的当前结果重建首次/后续回复及中断延迟统计。
倾听自然度可用 `--stage listener --listener-active /path/to/listener_active_turns.json --judge-model /path/to/Qwen2-VL-2B-Instruct`，处理全量运行导出的所有有效倾听区间。
任何阶段开始前都会生成 `openva_coverage.json`，检查 F2F001–F2F100 的结果记录。

## 数据与验证

全部 100 cases、552 段固定 WAV 及来源清单保留。WAV 由 Git LFS 管理；克隆后执行 `git lfs pull`。运行输出和外部模型不纳入版本控制。

```bash
python scripts/validate_bundle.py
python -m unittest discover -s tests -v
```