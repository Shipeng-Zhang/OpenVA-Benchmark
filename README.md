# OpenVA-Benchmark

OpenVA-Dialogue 的全量评测仓库，包含完整 F2F-100 固定输入与 OpenVA 评测代码。不包含其他系统的 demo、专用脚本、模型权重或服务实现。代码来源见 `PROVENANCE.json`。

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

最后一条命令不加载模型，逐一验证 100 cases / 552 turns 的映射、输入音频格式，以及输入音频的 SHA-256。552 个输入包含 550 段合成语音、1 段静默、1 段非语言声音；它们不等于每项指标的有效样本数。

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

先在外部启动被测服务。回放脚本针对 OpenVA 的 WebSocket/媒体事件协议，不会启动或安装任何模型：

```bash
python scripts/run_f2f_eval_100.py \
  --base ws://127.0.0.1:7860 --output runs/openva100
```

回放固定遍历全部 100 cases 和 552 个输入。`--resume` 只跳过已经完成的 case，最终目标仍是完整 100 cases。可用 `--validate-only` 检查完整输入，不连接服务。其他系统需适配相同协议。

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
`avsync` 遍历完整运行中的全部可评分 speaking segments，默认不再每 case 只抽五段；
`latency` 从全部 case 的当前结果重建首次/后续回复及中断延迟统计。
倾听自然度可用 `--stage listener --listener-active /path/to/listener_active_turns.json --judge-model /path/to/Qwen2-VL-2B-Instruct`，处理全量运行导出的所有有效倾听区间。
任何阶段开始前都会生成 `openva_coverage.json`，检查 F2F001–F2F100 的结果记录。
缺少 case 时直接停止并列出缺失 ID，不把现有部分结果作为全量实验。

## OpenVA：全量显存消融

在外部以对应配置启动 OpenVA 后，对每个变体运行相同的完整输入：

```bash
python scripts/run_f2f_eval_100.py \
  --base ws://127.0.0.1:7860 \
  --output runs/ablation/SG-Base --memory-gpu 0
```

分别为 `SG-Base`、`SG-EMA`、`SG-EMA-CFG`、`SG-Full-Eager`、
`SG-Full-CUDA-Graph` 配置服务并运行上述命令，替换输出目录。
`--memory-gpu` 使用物理 GPU 编号，回放前采三次基线，随后每秒记录设备显存，持续到全部 case 执行结束；不再使用固定 60 秒窗口代替完整实验。
该模式要求新输出目录和完整回复，不接受 `--resume` 或 `--latency-only`。

```bash
python scripts/summarize_fullstack_memory_ablation.py \
  --root runs/ablation --gpu 0
```

## 数据与验证

全部 100 cases、552 段固定 WAV 及来源清单保留。WAV 由 Git LFS 管理；克隆后执行 `git lfs pull`。运行输出和外部模型不纳入版本控制。

```bash
python scripts/validate_bundle.py
python -m unittest discover -s tests -v
```

A/V Sync 共用实现已整理为 `scripts/evaluate_openva_avsync.py`，通过全量入口调用。原始文本来源与授权范围见 `NOTICE.md`。
