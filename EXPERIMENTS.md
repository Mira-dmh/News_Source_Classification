# 第一套模型调参记录（2026-12-04）

> 本页保留第一轮实验记录。第二轮扩大搜索的结果见 [EXPERIMENTS_ROUND2.md](EXPERIMENTS_ROUND2.md)；当前根目录模型的配置以 [README.md](README.md) 为准。第一轮三个提交文件完整保存在 `runs/linear_tuning_20261204/submission/`。

最终选择：**C=100，shape_scale=0.25，nb_alpha=0（不启用 NB）**。
根目录 `model.py`、`preprocess.py`、`model.pt` 已更新为这个配置在全部 4,800 条提供数据上的重训结果。原来的 memory 版本保存在 `original_submission/`。

## 比较结果

| 方案 | C | 格式权重 | NB alpha | 五折 OOF 准确率 | 保留测试集准确率 | 测试判对数量 |
|---|---:|---:|---:|---:|---:|---:|
| 原配置 | 30 | 1.0 | 0.0 | 84.02% | 83.91% | 610/727 |
| 调参最佳（保留） | 100 | 0.25 | 0.0 | 84.36% | 84.18% | 612/727 |
| NB 最佳尝试 | 100 | 0.25 | 0.25 | 83.65% | 83.49% | 607/727 |

相对本轮重跑的原配置，最佳模型 OOF 准确率提高约 0.34 个百分点，测试集提高约 0.28 个百分点（多判对 2 条）。这是小幅提升，不能据此声称已得到稳定、显著的泛化改善。选型指标是 accuracy；最佳模型的 OOF log loss 从 0.36610 升至 0.38163，测试 log loss 从 0.36814 升至 0.39018，因此概率质量没有同步改善。

这次 OOF 使用 4,073 条开发数据；之前仓库的 84.08% 使用全部 4,800 条做交叉验证，两者不是相同协议，不能混作一次实验。这里所有候选共享同一组折，比较使用本轮重新训练的基线。

## 实验协议

- 原始 train=3,357、val=716、test=727 三个 CSV 保持不变，SHA-256 保存在 `protocol.json`。
- 合并原始 train+val 得到 4,073 条开发数据，使用 `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)`，按简化标题分组。折编号固定保存于 `development_folds.csv`。
- IDF、完整单词词表、NB 统计量只使用当前折的训练数据。
- 第一步测试 C={3,10,30,100} × shape_scale={0.25,0.5,1.0}，共 12 组。
- 第二步固定第一步最佳 C=100、shape_scale=0.25，测试 NB alpha={0.25,1,4}，共 3 组。没有进一步搜索 NB 与 C 的联合网格；结论限于本次三组 NB 配置。
- 以 pooled OOF accuracy 选型；准确率相同时依次比较 log loss、是否无 NB、较小 C、格式权重离 1 的距离。
- 将最终选择写入 `selection.json` 后，才对原配置、第一步最佳、第二步最佳进行测试集评估；测试结果未用于改选模型。
- 测试模型均用 4,073 条开发数据训练。用于提交的最终模型随后在全部 4,800 条上重训。
- 本轮不加入爬取数据，不启用精确匹配 memory；没有重新提交线上排行榜。这些准确率不能和含 memory 的 96.99% 榜单成绩直接比较。

## 实现方式

`model.py` 新增训练配置 `shape_scale` 和 `nb_alpha`。`pipeline/linear.py` 将格式特征按 shape_scale 缩放，并可在 TF-IDF 归一化后对词 n-gram 施加 NB log-count ratio。NB 使用每文档二值出现计数，正类为 NBC。

两种缩放在训练完成后都折入线性系数。推理时不再次缩放，也不需要 NB 缓冲区、scikit-learn 或 scipy；依旧只依赖 PyTorch 和标准库。默认参数 (1,0) 保留原先的特征定义。

## 复现

在项目根目录运行（本机已建立 `.venv`）：

```bash
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m pipeline.tune_linear --out runs/linear_tuning_reproduce
```

调参脚本会拒绝覆盖已有输出目录。训练环境：Python 3.13.5、torch 2.9.1、numpy 2.1.3、scipy 1.15.3、scikit-learn 1.6.1，CPU 单线程。

只复现最终模型：

```bash
.venv/bin/python -m pipeline.train --name linear_tuned_final --arch linear --C 100 --arch-config '{"shape_scale": 0.25, "nb_alpha": 0.0}' --final --export model.pt
```

`--final` 使用全部数据，其脚本随后在原 val/test 上打印的数值是训练内分数，不应作为泛化结果。独立测试结果应使用下面的开发集训练权重：

```bash
OMP_NUM_THREADS=1 .venv/bin/python eval_project_b.py --model runs/linear_tuning_20261204/evaluation_models/c100_shape0p25_nb0/model.py --preprocess runs/linear_tuning_20261204/evaluation_models/c100_shape0p25_nb0/preprocess.py --weights runs/linear_tuning_20261204/evaluation_models/c100_shape0p25_nb0/model.pt --csv data/splits/test.csv
```

## 文件位置

- `runs/linear_tuning_20261204/candidates.csv`：全部 15 组结果。
- `runs/linear_tuning_20261204/oof/`：每组、每条开发样本的折外预测。
- `runs/linear_tuning_20261204/fold_metrics/`：每折准确率、loss 和两类召回率。
- `runs/linear_tuning_20261204/selection.json`：选型依据及最终配置。
- `runs/linear_tuning_20261204/heldout_test.json`：选型锁定后的测试结果。
- `runs/linear_tuning_20261204/evaluation_models/`：仅用开发集训练、用于测试的模型。
- `runs/linear_tuning_20261204/submission/`：全量重训后的三个提交文件、配置和哈希。
- `runs/linear_tuning_20261204/experiment_source/`：实际执行实验时的源码快照。之后仅改进了导出器对已更新根目录配置的兼容性，并自动保存源码快照；数学实现和选型逻辑未变。
- `original_submission/`：原始 memory 模型、预处理和权重，哈希已核对。
