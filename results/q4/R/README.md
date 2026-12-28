# CROWN 方案一复现

**已完成**。ATT 和 CROWN（Hybrid）各跑了种子 0 的 6 轮训练，均按验证 AUC 选中第 6 轮。两者均使用相同的 MIND-small 切分、FP16 AMP、GradScaler、独立逐槽 dropout 和 FP32 评估缓存。运行时将原配置的训练上限和早停耐心值改为 6 和 2。未训练 R-bypass 或其他种子。

| R-test | AUC | MRR | nDCG@5 | nDCG@10 |
|---|---:|---:|---:|---:|
| ATT | 0.667310 | 0.315600 | 0.351943 | 0.414168 |
| Hybrid | 0.671970 | 0.324728 | 0.358332 | 0.420415 |
| Hybrid − ATT | +0.004660 | +0.009128 | +0.006389 | +0.006246 |

论文表 6 的 nDCG@10 增量为 0.0176，本次低 0.011354。按原始读者编号聚类，10,000 次配对重抽样得到本次增量的 95% 区间为 [0.004866, 0.007633]。该区间只反映给定两次拟合时读者抽样的不确定性，无法衡量训练种子之间的波动。

## 结果与校验

- 当前结果见 `plan1_summary.json`、`manifest.json`、`verification.txt`。原先的 `pause.json` 和 `plan1/initial/` 只记录续跑前状态。
- `summary_table_a.csv` 和同名 JSON 给出论文数值、实测结果、差值及区间。`history_length_diagnostic.csv` 按截断前的历史长度分组。短历史组的增量较小，分组观察无法单独识别无掩码填充的因果影响。
- `ATT/seed_0/`、`CROWN/seed_0/` 中的 `predictions.csv.gz` 逐候选保存原始键、分数和排名，候选下标从 0 开始，排名从 1 开始。同分按原展示顺序排名。
- `plan1/readback.json` 记录从两份分数和官方开发集独立恢复 FP32 分数、标签、排名与指标的结果。每个模型均校验 73,152 条展示、2,740,998 个候选，四项指标与作者未舍入结果的最大误差为 0.0。另一个使用 math.fsum 的代数校验有至多 5.56×10⁻¹⁷ 的舍入差异。
- `recovery/plan1_snapshots.jsonl` 是逐次校验回执，`recovery/` 保留每个模型的最新完整状态。两次运行环境中断后，Hybrid 分别从第 3 轮第 12,000 批和第 4 轮第 6,000 批恢复。初始 ATT 从第 1 轮轮末先验证，未重复更新权重。
- `plan1/logs/vm*/` 保留配置、缓存验证回执、硬件和计时。第三台 T4 已主动释放，前两台确认不再活动。前两台的实际关停时刻未知，按已观测时段和各自费率估算本次续跑约 29.53 CU，不含此前完成的 ATT 第 1 轮。

## 本地复核

在项目根目录以含 NumPy 和 scikit-learn 的 Python 运行以下命令。脚本只回读结果并生成统计表，不训练模型。原始开发集须与 `split_manifest.json` 的 SHA-256 一致。

```sh
python3 -B results/q4/R/plan1/code/plan1_verify.py results/q4/R --data data/MINDsmall_dev/behaviors.tsv
python3 -B results/q4/R/plan1/code/plan1_analysis.py results/q4/R --data data/MINDsmall_dev/behaviors.tsv
python3 -B results/q4/R/plan1/code/plan1_report.py
```
