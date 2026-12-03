# 固定自然中文音频包 v1

本目录是 FlashAV2AV-F2F-100 自动批跑的默认输入，共 552 个 mono PCM16、16 kHz WAV。音频在构建后被冻结；`manifest.jsonl` 记录每个话轮的文本、路径、时长、合成参数和 SHA-256，`audio_pack.json` 记录数据集与清单哈希。

运行前校验：

```bash
cd OpenVA-Benchmark
python scripts/validate_bundle.py
```

不要用另一时间重新合成的云 TTS 音频与本包结果直接横向比较。要让协作者得到相同输入，请共享 WAV、`manifest.jsonl`、`audio_pack.json` 和本文件的整个目录。本仓库通过 Git LFS 管理 WAV 和 MP4；提交媒体前请安装 Git LFS。

本包包含 550 段自然中文合成语音、1 段 5 秒真静音和 1 段确定性模拟非语言声。耳语、旁人换声、快速连问等 corner case 已按用例协议设置音量、音色或语速。它适合可重复的流水线回归和 ASR/对话评测，但不代替真实房间声学、真人韵律或面对面的主观动作测试。

音频由 `edge-tts==7.2.3` 调用在线服务生成。对团队外分发前，请按所在机构要求确认 Microsoft 服务条款与数据发布边界。
