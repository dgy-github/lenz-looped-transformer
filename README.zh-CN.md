# 循环 Transformer 需要楞次定律吗？

[English](README.md) · 简体中文

输入保持不变时，模型能否记住已经算对的答案？如果输入中的一个比特翻转，它又能否修正答案？我们在前缀异或任务上用同一道题的两个分支同时检验这两种能力。

## 最新结果

训练时对超出半径的隐状态施加软惩罚，推理时每步将各位置的隐状态范数限制在 56 以内。在第 512 步改变输入后，模型在长度 12 上的联合成功率中位数为 **99.90%**，长度 24 上为 **92.19%**。长度 24 上，延迟硬约束的中位数略高（92.97%），种子间波动也更大。

[中英双语实验报告](CAP_SCHEDULE.md) · [逐种子计数](cap_schedule_counts.csv) · [冻结预注册（英文）](PREREG_cap_schedule.md)

## 如何测量

每个种子测试 512 条序列。模型先算出原答案，再从同一隐状态分两路继续计算 44 步。一路保留原输入，另一路翻转一个内部比特。联合成功要求原答案正确、未改变输入的分支最终仍然正确，且改变输入的分支最终整题正确、受影响的后缀连续 8 步正确。下表按 10 个种子取中位数。

## 早期实验：只在推理时限制范数

| 改变输入的时刻 | 联合成功率 | 保持率 | 无约束联合成功率 |
|---|---:|---:|---:|
| 128 | 87.8% | 95.1% | 1.1% |
| 256 | 77.5% | 93.5% | 0.0% |
| 512 | 77.1% | 92.3% | 0.0% |

控制器每步都运行，不接收输入将在何时改变的信息。早期实验在长度 24、第 512 步的联合成功率为 67.0%。[连续尺度控制的预注册裁决](CONTINUOUS_ADJUDICATION.md)记录了通过项与部分通过项。

## 研究过程

1. **径向阻尼**在图任务上优于无约束基线，但未超过简单的步长衰减。早期因测试集调参得出的结论已撤回，见[历史版本](archive_v1/)。
2. **旋转与停止**的对照显示，计算结束后冻结状态有助于保留答案，但无法保证在新证据出现时更新答案。
3. **带噪隐状态一致性训练**改善了长度外推。固定时间迁移训练在长序列上的保持能力不足。
4. **随机化证据出现时刻**提升了训练时间范围内的切换率。运行时间继续延长后，响应能力仍会下降。
5. **连续控制累积隐状态**改善了长期切换和保持表现。随后比较了从第一步训练就使用硬约束、延迟引入硬约束以及软惩罚三种训练方式。

实验只覆盖小规模合成任务。模型使用一个权重共享的局部 Transformer 块，隐层维度为 64。现有 Jacobian 和扰动恢复诊断不足以证明形成了收缩吸引子，也不能据此推断大语言模型的表现。

## 资料与复现

[英文论文](PAPER.md) · [理论与早期假设](THEORY.md) · [训练轨迹](cap_schedule_trajectory.csv) · [全部深度对照](CAP_SCHEDULE_RESULTS.md)

在仓库根目录按顺序运行下列命令。大型结果和新模型权重在本地生成，训练脚本每 100 步保存断点。已有结果会被复用，干净复现建议使用新检出的目录。

```bash
pip install -r requirements.txt
python run_rigorous.py                        # v2 graph task
python run_v3.py all --lenz_grid 40,80,160    # v3 prefix-XOR
python run_torque.py && python run_capture_torque.py
python run_jepa_v3.py                         # JEPA fixed-point
python selective_train.py && python selective_diagnostics.py && python selective_report.py
python selective_migration.py                 # Phase B migration (fixed schedule)
python randomized_train.py                    # seed checkpoints reused below
python time_only_train.py && python time_only_eval.py   # randomized-time migration, 10 seeds
python late128.py && python late128_scale.py  # late interventions at T=128
python continuous_scale.py && python continuous_report.py  # scale control + adjudication data
python continuous_train.py                    # always-projected training control
python cap_trajectory.py                      # trajectories for both controls
python cap_schedule.py --smoke
python cap_schedule.py && python cap_schedule_report.py
```
