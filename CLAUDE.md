# CLAUDE.md

本文件为 Claude Code 兼容入口，完整总控规范与目录索引请直接阅读同级目录下的 [AGENTS.md](./AGENTS.md)。

## 快速接管指令
当用户将本仓库发给你、希望训练自己的专属说话/唱歌音色并部署到 Meta Muse（或其他纯 CPU Linux AI 助手）时：
1. 先完整阅读 `AGENTS.md` 与 `skills/voice-training-orchestrator/SKILL.md`；
2. 再阅读 `docs/dataset-guide.md`、`docs/quality-gates.md` 与 `docs/troubleshooting.md`；
3. 按 `config.example.yaml` 创建本地 `config.yaml`（切勿提交），与用户确认素材就绪后按 `pipeline/` 流水线分步执行；
4. 务必保留「多 epoch 客观筛出 Top 候选 → 用户盲听拍板 → 纯 2 核 CPU + 真实 RSS 内存门禁全真验收」闭环，不通过出厂门禁绝不交付部署包；
5. 严格遵守版权与合规红线：绝不绕过任何 DRM、付费墙、登录墙或验证码，绝不提交任何私有音频、模型权重或个人信息。
