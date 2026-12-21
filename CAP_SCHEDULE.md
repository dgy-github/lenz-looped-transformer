# When to constrain the hidden state · 何时约束隐状态

[English overview](README.md) · [中文概览](README.zh-CN.md)

## English

**Soft training gave the highest median joint success and lowest seed variation at length 12.**
At length 24, delayed projection led by 0.78 percentage points in median joint success.
Soft training had a smaller standard deviation at both lengths.

We paired ten seeds across four training schedules. All models learned prefix XOR at length
12 with randomized evidence timing. All used the same per-token norm cap of 56 during
inference. At loop 512, each of 512 cases branched into unchanged and one-bit-flipped inputs
for 44 more steps. Joint success required an initially correct answer, a correct unchanged
endpoint, and a correct flipped endpoint with the entire affected suffix correct for the final eight steps.

The delayed arm used no cap for optimizer steps 1–1500, blended linearly into projection over
1501–2250, then projected fully. The soft arm added 0.1 times the mean squared positive
excess of the norm divided by 56 above one, with no training projection.

## 中文

**在训练长度 12 上，软惩罚组的联合成功率中位数最高，种子间波动最小。**
在长度 24 上，延迟硬约束的中位数领先 0.78 个百分点，软惩罚组的标准差仍然较小。

四组使用相同的 10 个种子，均在长度 12 的前缀异或任务上随机化证据出现时刻。推理时每步对每个位置使用相同的范数上限 56。第 512 步后，每个种子的 512 道题分别在原输入和翻转一个比特的输入下再运行 44 步。联合成功要求原题答对、未变化分支最终答对、变化分支最终整题答对且受影响后缀在最后 8 步都正确。

延迟组在前 1500 个优化步不施加约束，第 1501 至 2250 步线性增加投影权重，此后完全投影。软惩罚组训练时不投影，只对范数超限部分施加损失。

$$ L_{soft}=0.1\,\mathrm{mean}\left[\max(0,\lVert h\rVert_2/56-1)^2\right] $$

## Results at T=512 · 第 512 步的结果

| Training schedule 训练方式 | n=12 median 中位数 | SD 标准差 (pp) | n=24 median 中位数 | SD 标准差 (pp) |
|---|---:|---:|---:|---:|
| Hard throughout 全程硬约束 | 2.64% | 36.72 | 0.29% | 35.90 |
| Inference only 仅推理约束 | 77.05% | 29.79 | 66.99% | 32.29 |
| Delayed projection 延迟硬约束 | 95.12% | 17.59 | 92.97% | 27.76 |
| Soft penalty 软惩罚 | 99.90% | 4.31 | 92.19% | 11.64 |

At the primary endpoint (n=12), delayed and soft training won 9/10 and 10/10 paired
comparisons against always-on training projection. Both won 9/10 against inference-only
control. Both met the registered rescue and preference rules. Prior inspection of the
seeds and controls makes this an exploratory comparison. The experiment does not
establish the mechanism or generalization to larger models.

在主指标（n=12）上，延迟组和软惩罚组分别在 9/10、10/10 个配对种子上超过全程硬约束组，两组均在 9/10 个种子上超过仅推理约束组。两组都满足预注册的恢复与优选条件。由于先前已查看过这些种子和历史对照，此次比较属于探索性研究。实验尚不能确定作用机制，也无法证明结果适用于更大模型。

[Protocol 预注册](PREREG_cap_schedule.md) · [Counts 逐种子计数](cap_schedule_counts.csv) · [All horizons 全部时刻](CAP_SCHEDULE_RESULTS.md) · [Reproduction 复现步骤](README.zh-CN.md#资料与复现)
