# 标题查表：课程规定核查

核查日期：2026-12-04。范围：本地 final project PDF、Ed 公告附带的更新版 PDF、课程大纲和政策讲义、Ed 中可访问的相关公告与答复。

## 结论

**现有说明明确允许并要求独立采集额外新闻数据，但未明确说明是否允许用“完整标题 → 来源标签”的精确查表直接预测。也没有找到直接禁止这种具体方法的条款。结论为尚不能确认，不是已确认允许或已确认禁止。**

教授对“各组独立抓取同一新闻网站，数据自然重叠”的许可，谈的是组间数据采集；不能直接扩大解释为允许利用与隐藏评估标题的重叠进行查表，或允许按未命中情况添加来源偏置。

用户本次要求“如果允许，就把新版分类器和查表结合起来”。因为这个条件尚未得到确认，本轮没有新建、拟合、导出或提升组合模型。既有模型、固定数据划分和上一轮诊断结果保留。没有发送 Ed 消息、同步 GitHub 或提交 Hugging Face。

## 核对到的原文与适用范围

| 来源 | 明确内容 | 对精确查表的意义 |
|---|---|---|
| 项目 PDF，第 15 页 §4.1、§4.3 | 使用提供的链接及自行采集的 Fox/NBC 链接建数据集；额外采集是必做项 | 允许额外训练数据，未规定必须或可以采用完整标题查表 |
| 项目 PDF，第 15 页 §4.1.1 | 模型在训练和验证期间不会访问隐藏测试集 | 不应访问隐藏评估数据或标签；未明确处理独立抓取时自然出现的评估重叠 |
| 项目 PDF，第 7 页 §2.3 | “Do not attempt to cheat the leaderboard.”；助教可查看代码 | 是一般性禁止作弊条款，没有定义这种查表是否属于作弊 |
| 项目 PDF，第 16 页 §4.3.1 | 清洗建议包括识别和处理重复标题，以维护数据完整性 | 这部分是建议，原文说明列举操作并非全部强制；不能夸大成全面禁止所有重复标题或一切查表 |
| 项目 PDF，第 10 页 §2.7、第 18 页 FAQ | 明确允许把多个模型和平均逻辑封装在同一模型及权重文件中 | 允许集成，不等于对精确查表方法作出单独许可 |
| Ed #150，2026-10-26 | 要求抓取额外 Fox/NBC 链接；输入应与评估一样仅有标题部分 | 没有具体说明精确查表是否允许 |
| Ed #229，2026-11-24 公告及 11-27 教授回复 | 要求各组独立采集并记录过程；教授确认独立抓取同一新闻网站造成的组间重叠可以接受 | 确认自然组间重叠可接受，未回答训练数据与隐藏评估重叠、查表或未命中偏置 |
| Ed #187，2026-11-05 助教答复 | 只保留最后标题 slug，去掉域名、栏目和含数字的词；说明标签映射 | 规定预测输入，没有批准查表 |
| Ed #240，2026-11-29 助教答复 | 报告应简述所有模型迭代，重点解释最终模型和评估 | 不涉及查表许可；12-04 学生关于微调小模型的跟帖没有看到教师回复 |
| 课程网站大纲、Files 页面和 L00 政策讲义 | 大纲把统一政策指向 L00；Files 的项目栏仍是占位说明；L00 无本项目标题查表条款 | 未发现额外许可或针对该方法的禁令 |

§4.3.1 只是清洗建议，上一次进度更新中“要求处理重复标题”的说法过强；这里按原文纠正。团队旧报告中的“待课程人员确认查表是否允许”是团队自己的待办备注，也不是课程人员的结论。

## 文档版本检查

从 Ed #150 的更新附件重新下载了 PDF，SHA-256 与本地 `final project/CIS_5190___2026_Fall_Written_Homeworks_modified.pdf` 完全相同：

`d2dfe9829bb935a4ac93d29d451f970f34f7d5107279b1ea97e9dfe24f04a26c`

已阅读全部项目要求的提取文本，并视觉核对第 7、15、16 页相关条款。因此当前判断不是基于较旧的 URL 输入版本。原文没有出现对 lookup / memorization / exact-match 方法的具体批准。

## 在线来源

- [项目发布帖 #117](https://edstem.org/us/courses/102727/discussion/8397187)：表示补充澄清和更新会在 Ed 发布。
- [排行榜开启与项目文档更新 #150](https://edstem.org/us/courses/102727/discussion/8443846)
- [#150 附带的更新版 PDF](https://static.us.edusercontent.com/files/dTtESfPDxoefLE5taRndG58d)
- [News Track 输入澄清 #187](https://edstem.org/us/courses/102727/discussion/8484274?answer=19683883)
- [数据采集政策 #229](https://edstem.org/us/courses/102727/discussion/8552182)
- [教授允许独立采集造成组间自然重叠的回复](https://edstem.org/us/courses/102727/discussion/8552182?comment=19838825)
- [最终报告模型选择答复 #240](https://edstem.org/us/courses/102727/discussion/8562406?answer=19848007)
- [课程大纲](https://www.engineering.upenn.edu/~cis5190/fall2026/index.html)
- [课程政策讲义 L00](https://www.engineering.upenn.edu/~cis5190/fall2026/docs_f26/L00.pdf)
- [课程 Files 页面](https://www.engineering.upenn.edu/~cis5190/fall2026/files.html)

在当前账户可访问的课程 Ed 中检索：`lookup` 无结果，`memorization` 无结果，`overlap` 返回数据采集政策及无关 Deep Dive 帖，`cheat` 的结果属于考试说明，`news` 返回 8 条帖子，其中与本问题有关的发布、采集、输入与模型选择说明已阅读。搜索未发现不代表不存在未公开回复、口头澄清或未来更新。

## 给课程人员的待发送问题

以下只是本地草稿，没有代用户发出：

> For Project B, may we use an offline exact-match lookup from normalized headline slugs to Fox/NBC labels, built only from the provided training links and additional links our team independently scraped from the two outlets? For an unambiguous match, it would return the stored label; for an unseen or conflicting headline, it would use our trained classifier. We would not access the hidden evaluation data or labels, or make network requests during inference. We would report deduplicated, grouped holdout results separately from results that benefit from public-crawl overlap. Is this approach allowed for the final leaderboard submission? Separately, would an unmatched-headline class bias estimated from training-data crawl coverage be allowed?

该问题需要区分两件事：精确匹配模块是否允许，以及基于采集覆盖率的未命中偏置是否允许。若只确认前者，后续本地候选应默认偏置为 0，不能自动沿用旧版 +2.43。

## 确认允许后的本地执行方案

1. 保留当前模型和旧版备份，另建实验目录；不改原验证/测试文件。
2. 查表来源仅为已授权的公开训练数据与团队独立采集数据，保存来源记录；冲突标题回退到分类器。
3. 严格未见标题评估先按实际模型输入排除验证/测试重叠；如另做公开采集重叠诊断，单独列出查表覆盖率与命中/未命中准确率，不混作泛化成绩。
4. 使用新版分类器处理未命中标题；偏置默认 0，除非课程人员确认允许且训练集内部验证支持。
5. 检查导出权重、推理一致性及 CPU 时限；所有结果只保留本地。

此前报告中的 96.56% 是上一轮组合机制的离线重叠诊断结果，不是本轮新实验，也不是已获课程许可的证据。
