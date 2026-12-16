# Panda Lift · 从像素到动作

固定相机提供 84×84 RGB，机器人本体提供末端位置、四元数和夹爪位置，共 9 维。训练数据来自 180 条人类演示，另 20 条留出。通过恢复仿真状态生成全部 9,666 帧，并检查 RGB、动作与本体状态的时间对齐。

| 策略 | 种子 7 / 17 / 27 成功率 | 均值 | 参数 | 三模型训练耗时 |
|---|---|---:|---:|---:|
| BC | 99.00 / 98.00 / 96.00% | 97.67% | 12.33 M | 16.02 分钟 |
| Diffusion Policy | 99.00 / 97.67 / 99.67% | 98.78% | 78.51 M | 64.44 分钟 |

100 个共同初态，BC 300 次、扩散 900 次回放。扩散减 BC 的差值为 +1.11 个百分点，配对 95% 区间为 [−0.44, +3.00]。同一初态下，噪声不同也可能改变结果。对比 [成功轨迹](media/diffusion_policy-success.mp4) 与 [失败轨迹](media/diffusion_policy-failure.mp4)，两者均来自训练种子 7、任务 50000。

## 运行入口

| 目标 | 命令或文档 | 依赖 |
|---|---|---|
| 复算成功率、配对区间与计时 | `python -m lift.results` | NumPy |
| 运行轻量回归 | `python -m pytest -q tests/test_results.py` | NumPy、pytest |
| 生成 RGB、训练、验证选模、最终评测 | [环境与执行顺序](docs/REPRODUCING.md) | Python 3.11、CUDA、EGL、上游环境、演示数据 |
| 复现七种相机条件与遮挡训练 | [独立消融](docs/OCCLUSION.md) | 已完成的视觉基线 |
| 比较原推理与 CUDA Graph | [基准和闭环检查](docs/INFERENCE.md) | 本地视觉权重与开发输入 |

## 阅读代码

1. [visual_prepare.py](scripts/visual_prepare.py) 从 XML 和物理状态恢复相机画面。[visual_study.py](scripts/visual_study.py) 的 `boundary_audit` 检查首、中、尾样本的索引与动作。
2. [visual_study.py](scripts/visual_study.py) 的 `config`、`update` 和 `study` 分别配置策略、执行更新和编排实验。[visual_audit.py](scripts/visual_audit.py) 独立核对选模和最终记录。
3. [vision.py](lift/vision.py) 处理相机扰动与训练掩码。[ablation.py](lift/ablation.py) 在生成测试初态前冻结基线和增强模型。
4. [planner.py](lift/planner.py) 包含两帧编码、DDIM 采样、执行窗口与动作队列。[results.py](lift/results.py) 按任务重采样，保留种子与条件的配对关系。

## 实验记录

[视觉主实验](RESULTS.md) · [实验方案](configs/VISUAL-STUDY-PLAN.md) · [冻结源码](frozen/) · [历史版本差异](docs/DEVELOPMENT.md) · [视频索引](evidence/video-index.json)

原始实验代码保存在 frozen 目录。来源清单中的 published_source_sha256 对应首次[公开归档版本](https://github.com/colorHur/robot-diffusion-policy-lab/tree/a102e9e026371313b12352ac3c088e396aeabbb7/franka-visual)，当前开发版增加了训练变换接口、相机输入筛选和评测矩阵校验。
