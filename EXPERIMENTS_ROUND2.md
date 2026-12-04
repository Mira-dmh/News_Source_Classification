# 第一套模型第二轮训练（2026-12-04）

> 本页保留第二轮历史实验。当前本地版本及后续数据适配结果见 [README.md](README.md) 和 [EXPERIMENTS_ADAPTATION.md](EXPERIMENTS_ADAPTATION.md)。本页提到的当时根目录文件已完整备份。

本轮完成 56 组配置、每组固定五折，共 280 次交叉验证拟合。按预先规定的 pooled OOF accuracy 选型，最佳配置为 **C=300、shape_scale=0.125、nb_alpha=0**。根目录三个提交文件是该配置在全部 4,800 条数据上重训后的版本。

相比第一轮，开发集只净增 2 条正确预测，测试集准确率持平，概率质量变差。因此这是本次搜索中的准确率最高配置，**不能认定已获得稳定的泛化提升**。

## 同一划分下的结果

| 配置 | 五折 OOF 准确率 | OOF log loss | 测试准确率 | 测试 log loss |
|---|---:|---:|---:|---:|
| 原配置 C=30，格式权重=1，无 NB | 84.02%（3422/4073） | 0.36610 | 83.91%（610/727） | 0.36814 |
| 第一轮 C=100，格式权重=0.25，无 NB | 84.36%（3436/4073） | 0.38163 | 84.18%（612/727） | 0.39018 |
| **第二轮 C=300，格式权重=0.125，无 NB** | **84.41%（3438/4073）** | 0.42262 | **84.18%（612/727）** | 0.42258 |
| 本轮最佳 NB：C=30，格式权重=0.25，alpha=4 | 83.70%（3409/4073） | 0.37482 | 82.81%（602/727） | 0.37589 |

第二轮相对第一轮 OOF 提高 0.0491 个百分点：纠正 51 条，同时新增 49 条错误。五折中两折改善、三折下降。测试集纠正 7 条，同时新增 7 条错误，总数没有改善。模型选择始终只依据开发集 OOF，未因测试分数改选配置。

NB 与 C 联合调参后，最佳 OOF 为 83.70%，仍低于不加 NB 的 84.41%。结论仅限于下面的网格与当前 NB 实现。

## 实验协议

- 原 train=3,357、val=716、test=727 文件保持不变；train+val 共 4,073 条用于开发。
- 仍用 `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)`，按简化标题分组。同一标题不会跨训练折与验证折。
- 脚本强制核对第一轮的数据文件哈希与折划分哈希。第一轮最佳配置的全部 4,073 个 OOF 分数也已逐条复现，完全相同。
- 不加 NB：C={30,100,300,1000} × 格式权重={0.0625,0.125,0.25,0.5,1}，20 组。
- 加 NB：C={0.3,1,3,10,30,100} × 格式权重={0.125,0.25} × alpha={0.25,1,4}，36 组。
- 每折的 IDF、完整单词词表及 NB 统计量仅由该折训练数据拟合。特征定义与第一轮相同。
- 选型按 OOF accuracy；相同准确率时依次比较 log loss、不加 NB、较小 C、格式权重离 1 的距离。
- 写入 `selection.json` 锁定选择后，才评估四个候选的测试结果。测试模型仅用 4,073 条开发数据训练。
- **727 条测试数据在第一轮已评估过，并非新的独立测试集。** 本轮搜索还反复使用了同一开发集，微小提升可能来自选型波动。
- 最后对选定配置使用全部 4,800 条数据重新拟合，生成提交权重。这些全量权重不能用于报告原测试集的泛化准确率。
- 未加入爬取数据，未启用 exact-match memory，未重新提交 Hugging Face 排行榜。本轮结果不能直接与含 memory 的榜单成绩比较。

## 保留的版本与验证

- 当前提交：根目录 `model.py`、`preprocess.py`、`model.pt`，以及 `runs/linear_tuning_round2_20261204/submission/`。
- 第一轮提交：`runs/linear_tuning_20261204/submission/`，完整保留。
- 最初的 memory 版本：`original_submission/`，完整保留。
- 第二轮完整记录：`runs/linear_tuning_round2_20261204/`，含全部候选结果、逐条 OOF 预测、每折指标、四套开发集训练权重、测试预测、训练日志及执行时源码快照。
- 每次拟合均校验 sklearn 与导出的 PyTorch 分数一致；4 项现有单元检查全部通过。另使用课程 `eval_project_b.py` 复核新配置的开发集训练权重，结果为 612/727。详细核验见该实验目录的 `verification.json`。

## 复现

从仓库根目录运行，环境依赖见 `requirements-tuning.txt`：

```bash
.venv/bin/python -m pipeline.tune_linear \
  --out runs/linear_tuning_round2_reproduce \
  --reference-run runs/linear_tuning_20261204 \
  --C 30 100 300 1000 --shape-scales 0.0625 0.125 0.25 0.5 1 \
  --nb-C 0.3 1 3 10 30 100 --nb-shape-scales 0.125 0.25 \
  --nb-alphas 0.25 1 4

OMP_NUM_THREADS=1 .venv/bin/python eval_project_b.py \
  --model runs/linear_tuning_round2_20261204/evaluation_models/c300_shape0p125_nb0/model.py \
  --preprocess runs/linear_tuning_round2_20261204/evaluation_models/c300_shape0p125_nb0/preprocess.py \
  --weights runs/linear_tuning_round2_20261204/evaluation_models/c300_shape0p125_nb0/model.pt \
  --csv data/splits/test.csv
```

输出目录必须尚不存在。训练继续使用单线程 CPU，未引入新的推理依赖。脚本会生成独立提交目录；如需替换根目录，复制生成目录中的三个提交文件。
