# 滑模制导方向误差验证项目

本项目根据 [chat-export_2026-03-13_16-38-55.md](/Users/J/Desktop/paper/codex/chat-export_2026-03-13_16-38-55.md) 整理，实现了一个可直接运行的 Python 仿真，用来验证一种更适合命中目标的思路：

- 不再直接把固定的 `gamma_f`、`psi_f` 当作控制目标
- 改为约束“速度方向”和“期望攻击方向”之间的误差
- 通过“外段塑形 + 末段捕获”兼顾攻击方向约束与目标命中

## 核心思路

给定目标点 `P_t` 和期望末端攻击方向单位向量 `e_a`，先在目标后方沿攻击方向外推一个虚拟目标点：

```text
P_v = P_t + L_v e_a
```

在大部分航程里，飞行器速度方向跟踪由虚拟目标点生成的期望方向：

```text
e_d = (P_v - P) / ||P_v - P||
```

当飞行器进入终端捕获半径后，期望方向切换为真实目标 LOS 方向：

```text
e_d = (P_t - P) / ||P_t - P||
```

这样做的结果是：

- 远距离阶段优先建立期望攻击几何
- 近距离阶段切换为真实目标捕获，避免绕过目标
- 不再直接控制固定 `gamma`、`psi`，而是控制速度方向误差

## 项目文件

- [simulate_guidance.py](/Users/J/Desktop/paper/codex/simulate_guidance.py)：主仿真脚本
- [requirements.txt](/Users/J/Desktop/paper/codex/requirements.txt)：依赖列表
- `E:\paper\codex\outputs`：默认结果输出目录

## 运行方式

先安装依赖：

```bash
pip install -r requirements.txt
```

再运行：

```bash
python simulate_guidance.py
```

可选参数：

```bash
python simulate_guidance.py --output-dir E:\paper\codex\outputs --t-max 120 --dt 0.01 --virtual-target-distance 100 --terminal-capture-radius 1000
```

## 输出内容

脚本会生成：

- `summary.json`：关键指标摘要
- `trajectory_3d.png`：三维轨迹
- `gamma_response.png`：实际与期望方向对应的俯仰角变化
- `psi_response.png`：实际与期望方向对应的航向角变化
- `acceleration_commands.png`：加速度指令
- `sliding_surfaces.png`：滑模面演化
- `distance_to_target.png`：相对距离变化
- `direction_error.png`：速度方向到当前活动期望方向的误差
- `attack_direction_error.png`：速度方向到固定期望攻击方向的误差

## 模型说明

状态量仍为 `(x, y, z, V, gamma, psi)`，采用简化三自由度模型：

```text
x_dot = V cos(gamma) cos(psi)
y_dot = V cos(gamma) sin(psi)
z_dot = V sin(gamma)
gamma_dot = (a_z - g cos(gamma)) / V
psi_dot = a_y / (V cos(gamma))
```

制导律输出依然是纵向和横向法向加速度指令，但误差定义已改成方向误差：

- `gamma_d`、`psi_d` 不再是固定常数
- 它们由当前活动期望方向 `e_d` 在线计算得到
- 实质上约束的是“当前速度方向偏离期望攻击方向多少”

## 当前版本的简化假设

- 速度保持常值
- 自动驾驶仪理想跟踪加速度指令
- 未显式引入气动力、攻角和滚转角内环

因此它更适合作为论文中的方向误差制导验证版本。如果后续要做正式论文级仿真，建议继续扩展：

- 增加升阻力模型和速度变化
- 增加内环控制动态
- 把攻击时间约束并入外层几何制导
- 使用 `solve_ivp` 替代当前 Euler 积分
