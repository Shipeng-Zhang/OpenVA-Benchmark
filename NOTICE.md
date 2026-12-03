# 来源与授权范围

- F2F001–020：复用 KdConv 测试文本，原项目 https://github.com/thu-coai/KdConv ，Apache-2.0。
- F2F036–050：复用 CrossWOZ 测试文本，原项目 https://github.com/thu-coai/crosswoz ，Apache-2.0。
- 其余 65 cases 为项目编写的评测协议。逐条来源见 `datasets/flashav2av_f2f_100/cases.jsonl` 的 `source`；原数据说明保留于同目录 `NOTICE.md`。
- 固定输入音频由 edge-tts 7.2.3 生成，包含独立的静默和非语言控制输入。输入清单保留原始合成参数与哈希。
- 评测脚本从 OpenVA-Dialogue / FlashAV2AV 工程提取，来源文件与哈希列于 `PROVENANCE.json`。本次整理未为项目自有代码新增许可证。

本仓库不收录服务密钥、私有环境配置、API 会话日志或模型权重。
