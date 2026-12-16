# Panda Lift · 视觉模仿学习与动作扩散

在 MuJoCo / robosuite 的 Panda Lift 任务中，对比单步行为克隆（BC）与扩散策略（Diffusion Policy）。两种策略都只使用 **84×84 单目 RGB 和 9 维本体状态**，正常画面下成功率均超过 97%。

[复算结果](#复算结果) · [训练与评测](franka-visual/docs/REPRODUCING.md) · [遮挡消融](franka-visual/docs/OCCLUSION.md) · [CUDA Graph 推理](franka-visual/docs/INFERENCE.md)

## 遮住画面中央，机械臂还能抓起方块吗？

<p align="center">
  <a href="franka-visual/media/occlusion-24.mp4"><img src="franka-visual/media/occlusion-24.gif" width="512" alt="同一次 Panda 抓取回放，左侧为原始相机画面，右侧为扩散策略接收的中央遮挡画面"></a>
  <br>
  <b>左侧为原始画面，右侧为策略实际输入</b> · <a href="franka-visual/media/occlusion-24.mp4">播放 MP4</a>
</p>

上图是增强后的扩散策略在初态 65000 上的一次成功抓取。对同一段观测序列施加相同大小的遮挡后重新训练，在 50 个共享初态上，中央 24×24 遮挡下的成功率从 **4.0% 提升至 64.0%**，正常画面下从 **99.3% 降至 92.0%**。[查看七种条件的配对结果](franka-visual/docs/OCCLUSION.md)

## 同一初态下的成功与失败

| BC · 成功 | Diffusion Policy · 成功 | Diffusion Policy · 失败 |
|:---:|:---:|:---:|
| [![BC 抬升物块](franka-visual/media/bc-success.png)](franka-visual/media/bc-success.mp4) | [![扩散策略抬升物块](franka-visual/media/diffusion_policy-success.png)](franka-visual/media/diffusion_policy-success.mp4) | [![扩散策略未能抬升](franka-visual/media/diffusion_policy-failure.png)](franka-visual/media/diffusion_policy-failure.mp4) |

点击图片查看轨迹。三段均来自任务 50000、训练种子 7。后两段使用同一扩散模型和初态，仅改变采样噪声。[视频索引](franka-visual/evidence/video-index.json)

## 同一批初态，两种控制方式

| 输入 | BC | Diffusion Policy | 成功率差值及配对 95% 区间 |
|---|---:|---:|---:|
| [单目 RGB + 9 维本体状态](franka-visual/RESULTS.md) | 97.67% | 98.78% | +1.11 pp [−0.44, +3.00] |
| [19 维状态，含物体真值](franka-sim/RESULTS.md) | 89.67% | 96.67% | +7.00 pp [+3.00, +11.22] |

每行独立使用 100 个初态。行内共享初态，行间使用不同任务集。每个模型训练 10,000 次更新，用 20 个验证初态选权重。测试时先在训练种子内平均扩散采样结果，再按任务配对计算差值。**视觉条件下，两种方案的差距尚不明确。** 低维条件下，扩散配置领先 7 个百分点。

- **BC** 用当前帧直接回归 7 维动作，每个控制步更新一次。
- **Diffusion Policy** 用两帧历史作为条件，EMA U-Net 经 10 步 DDIM 生成 16 步动作。第一个预测对应上一时刻，取第 2 至第 9 项执行，然后重新观测。
- **成功判定** 沿用 Lift 定义，方块中心高于桌面 4 cm。控制频率为 20 Hz，最长 400 步。

## 用 CUDA Graph 加速重规划

保留 EMA 权重与 DDIM 步数，将视觉编码和去噪循环捕获为 CUDA Graph。在 RTX 3060 Laptop GPU 上，300 对同输入计时的中位延迟从 **56.35 ms 降至 43.93 ms**，降幅 **22.0%**。三份权重在一个开发初态上逐步比对，121 个动作和 124 个仿真状态全部相同。[计时边界与复现命令](franka-visual/docs/INFERENCE.md)

## 复算结果

只需 Python 和 NumPy。命令从仓库内的逐任务成功计数与计时样本重新计算 30 组比较、配对区间和延迟分位数，无需 GPU、模型或原始轨迹。

```bash
cd franka-visual
python -m pip install numpy==1.26.4
python -m lift.results
```

| 想看什么 | 代码与材料 |
|---|---|
| 200 条演示如何生成 9,666 帧 RGB | [状态恢复与对齐](franka-visual/scripts/visual_prepare.py) · [数据清单](franka-visual/evidence/data-preparation.json) |
| 如何训练、选模和评估 | [视觉主流程](franka-visual/scripts/visual_study.py) · [实验配置](franka-visual/configs/VISUAL-STUDY-PLAN.md) · [独立审计](franka-visual/scripts/visual_audit.py) |
| 如何施加扰动和测量收益 | [相机与训练增强](franka-visual/lift/vision.py) · [消融入口](franka-visual/lift/ablation.py) · [统计复算](franka-visual/lift/results.py) |
| 如何加速动作生成 | [规划与动作队列](franka-visual/lift/planner.py) · [配对计时](franka-visual/lift/benchmark.py) · [闭环回归](franka-visual/lift/check_rollout.py) |

策略基于 [robomimic](https://github.com/ARISE-Initiative/robomimic) 的 BC 和 [Diffusion Policy](https://github.com/real-stanford/diffusion_policy) 实现。项目保留了[视觉实验冻结源码](franka-visual/frozen/)、[低维对照](franka-sim/)和早期 [二维机械臂实验](PLANAR.md)。

完整环境中，在仓库根目录执行 `PYTHON=franka-visual/.venv/bin/python ./verify.sh`，分别运行视觉、低维与二维测试。
