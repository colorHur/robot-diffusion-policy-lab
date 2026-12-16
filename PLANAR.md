# 二维机械臂实验说明

以下运行命令仅针对本目录的二维阶段。三维视觉阶段有独立入口和依赖要求，请先阅读[视觉准备与复现说明](franka-visual/docs/REPRODUCING.md)。

二维阶段使用可在 CPU 上运行的双连杆平面机械臂。观测包含机械臂与目标的 32×32 RGB 图像，以及关节角的正弦、余弦。编码器提取两个已知颜色标记的中心，并用一个小型 CNN 编码整幅图像。逆雅可比专家生成演示数据。

两种策略根据最近两次观测预测四个未来关节增量动作：BC 直接预测动作，条件扩散模型使用 DDPM 损失训练、确定性 DDIM 采样，并进行八步去噪。评测每次执行一个或两个预测动作，再观测并重新规划，记录留出任务成功率、最终距离和策略延迟。

### 运行二维阶段

安装 Python、PyTorch、NumPy 和 Pillow 后，在本目录执行：

```bash
python -m robot_lab.run data
python -m robot_lab.run train --model bc
python -m robot_lab.run train --model diffusion
python -m robot_lab.run eval
python -m pytest -q --basetemp .pytest_tmp
```

使用 CUDA 时，在训练与评测命令中添加 `--device cuda`。默认每个模型训练 2000 次更新；短暂冒烟检查请显式指定 `--steps` 和 `--episodes`。默认观测长度为 2、预测长度为 4、动作执行长度为 2。

对比重规划频率时分别运行：

```bash
python -m robot_lab.run eval --action-horizon 1
python -m robot_lab.run eval --action-horizon 2
```

评测输出保存在 `runs/temporal/`。已记录的汇总及逐 episode 结果见 [results/](results/) 和[二维结果说明](RESULTS.md)。

### 二维实验约定与局限

- 训练 episode 使用种子 0–239，验证使用 10000–10039，默认测试使用 20000–20029；不同划分没有轨迹重叠。
- 两种模型使用相同观测和专家动作片段，以及相同视觉编码器设计，策略预测部分不同。
- 目标在图像中可见。专家用目标坐标生成标签，策略输入不含目标坐标。
- 采样不跨 episode 边界。缺失的过去观测重复首帧；缺失的未来动作在两种损失中均被掩码排除。
- 每次执行指定数量的预测动作，随后重新观测和规划。
- 二维环境为运动学模拟，不包含碰撞、障碍物、真实相机或物理接触，适合检查数据、动作序列和闭环评测流程。
- 成功率需要同时说明任务数量，尽可能报告多个训练种子；一次小规模运行只能作为冒烟检查。

序列接口参考 [Diffusion Policy](https://github.com/real-stanford/diffusion_policy) 的观测、预测与执行长度设计。
