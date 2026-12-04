# 后续实验与分析索引

**当前选定模型仍为仓库根目录的 `model.py`、`preprocess.py`、`model.pt`：关闭标题查表和未命中偏置。** 它与 `runs/linear_formats_20261204/submission/` 完全一致，本地验证 86.45%、测试 87.21%，Hugging Face 成绩 86.5625%。本目录的诊断和字符候选均不替换它。

| 内容 | 文件 | 说明 |
|---|---|---|
| 成绩差异分析 | [EXPERIMENTS_LEADERBOARD_GAP.md](../../EXPERIMENTS_LEADERBOARD_GAP.md) | 解释约 97% 的旧查表流程与当前不查表分类器的差别 |
| 课程规则核查 | [COURSE_LOOKUP_POLICY_REVIEW.md](../../COURSE_LOOKUP_POLICY_REVIEW.md) | 尚无明确查表许可；自然组间采集重叠的许可不等于查表许可 |
| 线上实际结果 | [huggingface_receipt.json](huggingface_receipt.json) | ABC 的 86.5625% 记录及实际上传文件哈希 |
| 完整机制消融 | [audit_combined/ablation_results.csv](audit_combined/ablation_results.csv) | 八种预先声明的条件，含查表的结果明确标为重叠诊断 |
| 字符特征实验 | [improvement/validation_results.json](improvement/validation_results.json) | 四组新参数及原模型对照；验证集选择后再测选中候选 |
| 字符候选测试 | [improvement/test_results.json](improvement/test_results.json) | 当前模型 634/727；字符候选 629/727，未证明稳定准确率提升 |
| 实验时检查记录 | [verification.json](verification.json) | 正式模型、划分哈希、推理一致性及官方评估检查 |
| 本次同步检查 | [../followup_publication_20261204/verification.json](../followup_publication_20261204/verification.json) | 从待提交文件独立导出并复现，核对正式权重不变 |

`improvement/submission/` 的名字沿用实验脚本输出约定，表示**该次字符实验按验证集选出的候选**，不是小组最终选定模型，也没有线上成绩。保存它是为了复现和查阅。四个中间候选的预测、参数、源码均保留；中间候选权重不纳入 Git，选中的实验候选及之前的正式模型备份权重纳入 Git。

`audit/` 保存第一轮六种条件的原始诊断；`audit_combined/` 是追加两种组合条件后的完整诊断。两轮结果都保留，不覆盖历史记录。查表诊断只在内存中运行，没有导出新的查表提交模型。

原报告和 JSON 中“没有同步 GitHub”等文字描述分析发生时的状态。之后按小组要求把结果同步到现有 `linear-format-matched-best-20261204` 分支；当前发布事件见 [publication.json](../followup_publication_20261204/publication.json)。该同步不重新提交排行榜、不更改其他分支，也不改变查表关闭的选择。
