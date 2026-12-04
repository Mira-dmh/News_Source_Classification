# 额外数据清洗结果（2026-12-04）

本目录是本轮**最终可用版本**。已补采 NBC、复查现有 Fox 数据，并完成去重、标签校验和页面抽查。数据仅保存在本地，未上传 GitHub 或 Hugging Face，也未用于重训模型。

| 来源 | 原始采集行数 | 清洗后额外数据 | 平衡版本 |
|---|---:|---:|---:|
| Fox News | 44,459 | 42,201 | 42,201 |
| NBC News | 46,287 | 44,417 | 42,201 |
| 合计 | 90,746 | 86,618 | 84,402 |

## 采集方式

NBC 来自官方网站的 [sitemap 索引](https://www.nbcnews.com/sitemap/nbcnews/sitemap-index)及 [Select sitemap](https://www.nbcnews.com/sitemap/nbcnews/sitemap-select.xml)。使用原仓库采集器，检查 robots.txt，请求间隔为 2 秒加随机抖动。选择 2023-11 至 2026-02 的文章 sitemap，日期字段筛选范围为 2023-11-01 至 2026-02-28，接近已有 Fox 数据覆盖时期。

本次读取 30 个 sitemap，共 31 次数据采集 HTTP 请求，没有失败的 sitemap。另有初始索引探查与文章抽查请求。时间依据 sitemap 的日期字段，不代表逐页核实的发布日期。原始 NBC 记录在 `../../scraped/nbc_links.csv`，Fox 原文件保持不变。

## 去重与标签规则

1. 只接受 `foxnews.com`、`www.foxnews.com`、`nbcnews.com`、`www.nbcnews.com` 四个精确域名，拒绝伪装域名、URL 用户信息和异常端口。来源标签固定为 FoxNews=0、NBC=1，不根据新闻内容推断。
2. 检查原文件声明的 source、label（若存在）与域名一致；统一 HTTPS/WWW，去掉查询参数和锚点，规范路径。
3. 按规范 URL、NBC 文章 ID、模型实际输入的 token 序列合并重复组。标题输入严格经过课程 URL 缩减、当前 `prepare_data` 和 tokenizer，移除网站、栏目和带数字的词。
4. 若重复组中任何成员与原始 4,800 条或固定 train/val/test 重合，则整个组排除；同一文章改标题也不能通过 NBC ID 检查混入。
5. 相同模型输入若同时对应 Fox 和 NBC，则两类均隔离，避免任意保留先读到的一类。这是输入无法区分来源，不等同于原 URL 标签错误。
6. 排除非文章路径、缺少可验证 ID 的 NBC 特殊页面、少于 3 个输入词的记录，以及页面抽查确认的异常链接。全部删除决定均写入 `audit.csv`，原始数据没有被删改。

| 排除原因（互斥，按检查顺序计数） | 行数 |
|---|---:|
| 与原始数据重合的重复组 | 3,277 |
| 重复模型输入 | 649 |
| 少于 3 个有效输入词 | 169 |
| 相同输入对应两类（9 组） | 21 |
| NBC 特殊页面缺少文章 ID | 8 |
| 页面抽查后隔离 | 3 |
| 非文章路径 | 1 |
| 合计 | 4,128 |

全量原始记录没有发现域名/source 声明不一致或显式标签不一致。最终 86,618 条记录的域名、标签和预处理标签全部一致；规范 URL、NBC ID、模型输入均无重复，与原始三份划分的上述键交集为零。这些是确定性去重检查，不包含语义相似、改写或同事件报道的自动去重。

## 页面抽查及限制

按栏目固定随机种子抽查 27 篇：NBC 每个栏目 1 篇，共 21 篇；Fox 数量最多的 6 个栏目各 1 篇。

- 24 篇的标题、canonical 来源和文章身份通过检查。
- 1 条 NBC 站内组件测试链接实际指向首页，已隔离。
- 2 条 NBC 链接的 canonical 指向 CNBC，保守隔离。它们属于转载/跨站 canonical 的情况，不能仅凭这一点称为错误来源标签。
- 三条记录及相关重复组均不在最终数据中；证据见 `article_page_checks.csv`、`reviewed_exclusions.csv`。

文章访问检查仅覆盖抽样；没有逐一下载全部 86,618 个页面。因此不声称全量链接都仍可访问，也不声称已找出所有转载内容。`article_page_checks.json` 的 source CSV 哈希对应抽查时的首轮候选集，随后才剔除上述三条。

## 文件与使用

- `nbc_extra.csv`：44,417 条 NBC 额外数据。
- `fox_extra.csv`：42,201 条 Fox 额外数据。
- `extra_all.csv`：两类全部清洗结果。
- `extra_balanced.csv`：两类各 42,201 条，随机种子 42；其选中集合与原训练管线 `balance=sample, seed=42` 完全一致。
- `audit.csv`：每条原始记录的保留/排除决定。
- `review_sample.csv`：按来源与栏目生成的离线检查样本；与实际网页访问抽样不是同一组。
- `summary.json`、`verification.json`：统计、文件哈希、全量校验及训练加载器检查。
- `collection_provenance.json`、日志与 `source_snapshot/`：采集来源、参数、缓存哈希、源码快照。

CSV 第一列仍为 `url`，可直接被已有训练管线读取；另附 `label`、`label_id`、`source`、缩减标题、模型输入、文章 ID 和来源追踪字段。模型输入必须使用 `model_text` 或现有 `to_model_inputs`，不能把来源标签、完整 URL 或栏目作为输入特征。

只做数据加载检查，不会训练模型：

```python
from pipeline.data import load_splits, add_extra_training_data

splits = load_splits()
stats = add_extra_training_data(
    splits,
    ["data/curated/extra_20261204_final/fox_extra.csv",
     "data/curated/extra_20261204_final/nbc_extra.csv"],
    balance="sample", seed=42,
)
```

预期 train=87,759、val=716、test=727；这是内存中的拟合输入规模，不代表已经执行训练。验证集和测试集不追加新数据，原 CSV 的哈希保持不变。所有既有模型权重保持原状，本轮数据还不能宣称已提高模型准确率。

## 复现

在仓库根目录、原科学计算环境中执行；输出目录需尚不存在：

```bash
python -m pipeline.scrape --delay 2 links --source nbc \
  --include '(-article\.xml|sitemap-select\.xml)$' \
  --since 2023-11-01 --until 2026-02-28 \
  --max-sitemaps 32 --max-links 60000 --out data/scraped/nbc_links.csv

python -m unittest discover -s tests -p 'test_curate_extra.py' -v

python -m pipeline.curate_extra \
  --out data/curated/extra_reproduce \
  --reviewed-exclusions data/curated/extra_20261204_final/reviewed_exclusions.csv
```

采集器支持断点续采，并使用 sitemap 缓存；网站内容会变化。重现本次清洗应使用哈希匹配的原始 Fox/NBC CSV。5 项数据质量测试与全量校验已通过。
