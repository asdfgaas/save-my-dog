from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp


@dataclass
class Params:
    # 1. 参数定义区
    g: float = 9.81

    # 初始状态
    x0: float = 0.0
    y0: float = 0.0
    z0: float = 8000.0
    V0: float = 250.0
    psi0_deg: float = 20.0
    gamma0_deg: float = -5.0

    # 目标位置
    xT: float = 20000.0
    yT: float = 5000.0
    zT: float = 0.0

    # 滑模参数
    c_psi: float = 2.0
    c_gamma: float = 2.0
    k_psi: float = 4.0
    k_gamma: float = 4.0
    phi_psi: float = 0.05
    phi_gamma: float = 0.05

    # 控制饱和
    ay_max: float = 30.0
    az_max: float = 30.0

    # 仿真参数
    t0: float = 0.0
    tf: float = 120.0
    dt_plot: float = 0.02
    R_hit: float = 30.0

    # 速度模型
    speed_model: str = "constant"  # "constant" or "drag"
    mass: float = 1000.0
    rho: float = 1.225
    S: float = 0.5
    Cd: float = 0.15

    # 输出路径
    output_dir: str = "outputs"

    # 数值保护
    eps: float = 1e-6

    # 派生量
    psi0: float = field(init=False)
    gamma0: float = field(init=False)

    def __post_init__(self) -> None:
        self.psi0 = math.radians(self.psi0_deg)
        self.gamma0 = math.radians(self.gamma0_deg)


def wrap_angle(angle: float) -> float:
    # 2. 工具函数
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


def sat(x: float) -> float:
    return float(np.clip(x, -1.0, 1.0))


def create_output_dir(preferred_dir: str) -> Path:
    preferred = Path(preferred_dir)
    try:
        preferred.mkdir(parents=True, exist_ok=True)
        return preferred
    except OSError:
        fallback = Path.cwd() / "outputs"
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback


def relative_geometry(state: np.ndarray, params: Params) -> dict[str, float]:
    x, y, z, V, psi, gamma = state

    dx = params.xT - x
    dy = params.yT - y
    dz = params.zT - z

    rho2 = dx * dx + dy * dy
    rho = math.sqrt(max(rho2, params.eps))
    R = math.sqrt(max(rho2 + dz * dz, params.eps))

    lamb = math.atan2(dy, dx)
    theta = math.atan2(dz, rho)

    x_dot = V * math.cos(gamma) * math.cos(psi)
    y_dot = V * math.cos(gamma) * math.sin(psi)
    z_dot = V * math.sin(gamma)

    dx_dot = -x_dot
    dy_dot = -y_dot
    dz_dot = -z_dot

    lamb_dot = (dx * dy_dot - dy * dx_dot) / max(rho2, params.eps)
    rho_dot = (dx * dx_dot + dy * dy_dot) / max(rho, params.eps)
    theta_dot = (rho * dz_dot - dz * rho_dot) / max(R * R, params.eps)
    R_dot = (dx * dx_dot + dy * dy_dot + dz * dz_dot) / max(R, params.eps)

    cos_gamma = math.cos(gamma)
    cos_gamma_safe = np.copysign(
        max(abs(cos_gamma), 1e-3),
        cos_gamma if cos_gamma != 0.0 else 1.0,
    )

    return {
        "dx": dx,
        "dy": dy,
        "dz": dz,
        "rho": rho,
        "R": R,
        "lambda": lamb,
        "theta": theta,
        "lambda_dot": lamb_dot,
        "theta_dot": theta_dot,
        "R_dot": R_dot,
        "x_dot": x_dot,
        "y_dot": y_dot,
        "z_dot": z_dot,
        "cos_gamma_safe": cos_gamma_safe,
    }


def guidance_law(t: float, state: np.ndarray, params: Params, memory: dict) -> dict[str, float]:
    # 3. guidance_law(t, state, params, memory)
    _, _, _, V, psi, gamma = state
    geom = relative_geometry(state, params)

    # 只考虑当前视线角约束，直接让速度方向跟踪 LOS 方向。
    lambda_d = geom["lambda"]
    theta_d = geom["theta"]
    lambda_d_dot = geom["lambda_dot"]
    theta_d_dot = geom["theta_dot"]

    e_psi = wrap_angle(psi - lambda_d)
    e_gamma = wrap_angle(gamma - theta_d)

    # 采用工程化近似形式，避免滑模面中显式包含控制量造成代数环。
    s_psi_approx = params.c_psi * e_psi
    s_gamma_approx = params.c_gamma * e_gamma

    ay_cmd = V * geom["cos_gamma_safe"] * (
        lambda_d_dot
        - params.c_psi * e_psi
        - params.k_psi * sat(s_psi_approx / max(params.phi_psi, params.eps))
    )
    az_cmd = params.g * math.cos(gamma) + V * (
        theta_d_dot
        - params.c_gamma * e_gamma
        - params.k_gamma * sat(s_gamma_approx / max(params.phi_gamma, params.eps))
    )

    a_yc = float(np.clip(ay_cmd, -params.ay_max, params.ay_max))
    a_zc = float(np.clip(az_cmd, -params.az_max, params.az_max))

    psi_dot = a_yc / (V * geom["cos_gamma_safe"])
    gamma_dot = (a_zc - params.g * math.cos(gamma)) / max(V, params.eps)
    e_psi_dot = psi_dot - lambda_d_dot
    e_gamma_dot = gamma_dot - theta_d_dot
    s_psi = e_psi_dot + params.c_psi * e_psi
    s_gamma = e_gamma_dot + params.c_gamma * e_gamma

    return {
        "a_yc": a_yc,
        "a_zc": a_zc,
        "R": geom["R"],
        "R_dot": geom["R_dot"],
        "lambda": geom["lambda"],
        "theta": geom["theta"],
        "lambda_d": lambda_d,
        "theta_d": theta_d,
        "e_psi": e_psi,
        "e_gamma": e_gamma,
        "e_psi_dot": e_psi_dot,
        "e_gamma_dot": e_gamma_dot,
        "s_psi": s_psi,
        "s_gamma": s_gamma,
        "x_dot": geom["x_dot"],
        "y_dot": geom["y_dot"],
        "z_dot": geom["z_dot"],
        "psi_dot": psi_dot,
        "gamma_dot": gamma_dot,
    }


def dynamics(t: float, state: np.ndarray, params: Params, memory: dict) -> np.ndarray:
    # 4. dynamics(t, state, params, memory)
    _, _, _, V, _, gamma = state
    guid = guidance_law(t, state, params, memory)

    if params.speed_model == "drag":
        D = 0.5 * params.rho * V * V * params.S * params.Cd
        V_dot = -D / params.mass - params.g * math.sin(gamma)
    else:
        # 默认先用 V_dot = 0，只验证 LOS 制导几何闭合能力。
        V_dot = 0.0

    return np.array(
        [
            guid["x_dot"],
            guid["y_dot"],
            guid["z_dot"],
            V_dot,
            guid["psi_dot"],
            guid["gamma_dot"],
        ],
        dtype=float,
    )


def hit_event(t: float, state: np.ndarray, params: Params, memory: dict) -> float:
    # 5. 命中终止事件函数
    return relative_geometry(state, params)["R"] - params.R_hit


hit_event.terminal = True
hit_event.direction = -1


def below_target_event(t: float, state: np.ndarray, params: Params, memory: dict) -> float:
    # 若尚未命中且高度已低于目标高度，则终止仿真，避免继续飞到地下。
    return state[2] - params.zT


below_target_event.terminal = True
below_target_event.direction = -1


def main() -> None:
    # 6. 主函数 main()
    params = Params()
    memory: dict = {}

    state0 = np.array(
        [params.x0, params.y0, params.z0, params.V0, params.psi0, params.gamma0],
        dtype=float,
    )
    t_eval = np.arange(params.t0, params.tf + params.dt_plot, params.dt_plot)

    sol = solve_ivp(
        fun=lambda t, x: dynamics(t, x, params, memory),
        t_span=(params.t0, params.tf),
        y0=state0,
        events=(
            lambda t, x: hit_event(t, x, params, memory),
            lambda t, x: below_target_event(t, x, params, memory),
        ),
        t_eval=t_eval,
        dense_output=True,
        rtol=1e-7,
        atol=1e-9,
        max_step=0.05,
    )

    t_hist = sol.t
    x_hist, y_hist, z_hist, V_hist, psi_hist, gamma_hist = sol.y

    hit_time = float(sol.t_events[0][0]) if len(sol.t_events[0]) > 0 else None
    below_target_time = float(sol.t_events[1][0]) if len(sol.t_events[1]) > 0 else None

    stop_time = hit_time if hit_time is not None else below_target_time
    if stop_time is not None and (len(t_hist) == 0 or abs(t_hist[-1] - stop_time) > 1e-9):
        stop_state = sol.sol(stop_time)
        t_hist = np.append(t_hist, stop_time)
        x_hist = np.append(x_hist, stop_state[0])
        y_hist = np.append(y_hist, stop_state[1])
        z_hist = np.append(z_hist, stop_state[2])
        V_hist = np.append(V_hist, stop_state[3])
        psi_hist = np.append(psi_hist, stop_state[4])
        gamma_hist = np.append(gamma_hist, stop_state[5])

    aux = {
        "R": [],
        "lambda": [],
        "theta": [],
        "a_yc": [],
        "a_zc": [],
        "s_psi": [],
        "s_gamma": [],
    }
    for i, t in enumerate(t_hist):
        state_i = np.array(
            [x_hist[i], y_hist[i], z_hist[i], V_hist[i], psi_hist[i], gamma_hist[i]],
            dtype=float,
        )
        guid = guidance_law(t, state_i, params, memory)
        for key in aux:
            aux[key].append(guid[key])

    for key in aux:
        aux[key] = np.asarray(aux[key], dtype=float)

    x_end = x_hist[-1]
    y_end = y_hist[-1]
    z_end = z_hist[-1]
    V_end = V_hist[-1]
    psi_end = psi_hist[-1]
    gamma_end = gamma_hist[-1]
    R_end = aux["R"][-1]

    los_psi_err_deg = math.degrees(wrap_angle(psi_end - aux["lambda"][-1]))
    los_gamma_err_deg = math.degrees(wrap_angle(gamma_end - aux["theta"][-1]))

    output_dir = create_output_dir(params.output_dir)

    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot(x_hist, y_hist, z_hist, linewidth=2.0, label="Trajectory")
    ax.scatter([params.xT], [params.yT], [params.zT], color="red", s=70, label="Target")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_zlabel("z (m)")
    ax.set_title("3D Trajectory")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "trajectory_3d.png", dpi=160)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(t_hist, np.degrees(psi_hist), label=r"$\psi$")
    ax.plot(t_hist, np.degrees(aux["lambda"]), "--", label=r"$\lambda$")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Angle (deg)")
    ax.set_title(r"$\psi$ and $\lambda$")
    ax.grid(True)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "psi_lambda.png", dpi=160)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(t_hist, np.degrees(gamma_hist), label=r"$\gamma$")
    ax.plot(t_hist, np.degrees(aux["theta"]), "--", label=r"$\theta$")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Angle (deg)")
    ax.set_title(r"$\gamma$ and $\theta$")
    ax.grid(True)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "gamma_theta.png", dpi=160)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(t_hist, aux["a_yc"], label=r"$a_{yc}$")
    ax.plot(t_hist, aux["a_zc"], label=r"$a_{zc}$")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Acceleration (m/s$^2$)")
    ax.set_title("Guidance Acceleration Commands")
    ax.grid(True)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "acc_commands.png", dpi=160)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(t_hist, aux["s_psi"], label=r"$s_\psi$")
    ax.plot(t_hist, aux["s_gamma"], label=r"$s_\gamma$")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Sliding Surface")
    ax.set_title("Sliding Surfaces")
    ax.grid(True)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "sliding_surfaces.png", dpi=160)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(t_hist, aux["R"])
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("R (m)")
    ax.set_title("Relative Distance")
    ax.grid(True)
    fig.tight_layout()
    fig.savefig(output_dir / "relative_distance.png", dpi=160)

    plt.show(block=False)
    plt.pause(0.1)
    plt.close("all")

    if hit_time is not None:
        print(f"Hit time: {hit_time:.4f} s")
    elif below_target_time is not None:
        print(f"Stopped at target altitude crossing time: {below_target_time:.4f} s")
    else:
        print(f"Termination time: {t_hist[-1]:.4f} s")

    print(f"Terminal position [x, y, z] = [{x_end:.3f}, {y_end:.3f}, {z_end:.3f}] m")
    print(
        f"Target position   [xT, yT, zT] = "
        f"[{params.xT:.3f}, {params.yT:.3f}, {params.zT:.3f}] m"
    )
    print(f"Terminal speed V = {V_end:.3f} m/s")
    print(f"Terminal distance error R = {R_end:.3f} m")
    print(f"Terminal LOS azimuth error psi - lambda = {los_psi_err_deg:.3f} deg")
    print(f"Terminal LOS elevation error gamma - theta = {los_gamma_err_deg:.3f} deg")
    print(f"Figures saved to: {output_dir}")

    print("\n简要说明：")
    print("1. 当前采用三自由度点质点模型、常速假设、理想加速度跟踪。")
    print("2. 若要提高真实性，可继续加入升阻力模型、自动驾驶仪内环和执行机构滞后。")


if __name__ == "__main__":
    main()
