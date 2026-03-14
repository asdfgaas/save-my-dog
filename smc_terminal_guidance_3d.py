import numpy as np
import matplotlib.pyplot as plt


def sat_func(x):
    """标量饱和函数。"""
    if x > 1.0:
        return 1.0
    if x < -1.0:
        return -1.0
    return x


def sat_vec(x_vec):
    """对三通道分别计算饱和函数。"""
    return np.array([sat_func(xi) for xi in x_vec], dtype=float)


def safe_unit(vec, fallback):
    """安全单位化，避免分母过小。"""
    norm_vec = np.linalg.norm(vec)
    if norm_vec < 1.0e-12:
        return fallback.copy()
    return vec / norm_vec


def velocity_angles(V):
    """由速度矢量计算航向角与弹道倾角。"""
    Vx, Vy, Vz = V
    psi = np.arctan2(Vy, Vx)
    gamma = np.arctan2(Vz, np.hypot(Vx, Vy))
    return psi, gamma


def direction_error_angle(ev, ev_d):
    """速度方向误差角。"""
    cos_theta = np.clip(np.dot(ev, ev_d), -1.0, 1.0)
    return np.arccos(cos_theta)


def compute_terminal_miss_distance(rT, r_final, V_final):
    """按目标点到末端速度前向射线的最短距离定义脱靶量。"""
    V_norm = np.linalg.norm(V_final)
    if V_norm < 1.0e-12:
        return np.linalg.norm(rT - r_final)

    dr = rT - r_final
    ev_final = V_final / V_norm
    lambda_star = np.dot(dr, ev_final)

    if lambda_star >= 0.0:
        return np.linalg.norm(dr - lambda_star * ev_final)
    return np.linalg.norm(dr)


def compute_guidance_quantities(r, V, rT, rv, Rs, Vref, ev_d, Lambda_diag, Vd_prev, dt, is_first_step):
    """计算末制导几何量、参考量与滑模量。"""
    Rvec = rT - r
    R = np.linalg.norm(Rvec)

    if R >= Rs:
        sigma = 0.0
    else:
        sigma = 1.0 - R / Rs
    sigma = np.clip(sigma, 0.0, 1.0)

    r_ref = (1.0 - sigma) * rv + sigma * rT
    eref = safe_unit(r_ref - r, ev_d)
    Vd = Vref * eref

    if is_first_step:
        Vd_dot = np.zeros(3)
    else:
        Vd_dot = (Vd - Vd_prev) / dt

    er = r - rT
    eV = V - Vd
    s = eV + Lambda_diag * er

    V_norm = np.linalg.norm(V)
    ev = safe_unit(V, ev_d) if V_norm > 1.0e-12 else ev_d.copy()
    psi, gamma = velocity_angles(V)
    ang_err = direction_error_angle(ev, ev_d)

    return {
        "Rvec": Rvec,
        "R": R,
        "sigma": sigma,
        "r_ref": r_ref,
        "eref": eref,
        "Vd": Vd,
        "Vd_dot": Vd_dot,
        "er": er,
        "eV": eV,
        "s": s,
        "psi": psi,
        "gamma": gamma,
        "ang_err": ang_err,
    }


def main():
    # =========================
    # 参数设置
    # =========================
    g = 9.81
    gvec = np.array([0.0, 0.0, -g], dtype=float)

    x0 = 0.0
    y0 = 0.0
    z0 = 8000.0

    V0 = 250.0
    psi0 = np.deg2rad(15.0)
    gamma0 = np.deg2rad(-8.0)

    Vx0 = V0 * np.cos(gamma0) * np.cos(psi0)
    Vy0 = V0 * np.cos(gamma0) * np.sin(psi0)
    Vz0 = V0 * np.sin(gamma0)

    rT = np.array([20000.0, 5000.0, 0.0], dtype=float)

    psi_d = np.deg2rad(20.0)
    gamma_d = np.deg2rad(-45.0)
    ev_d = np.array(
        [
            np.cos(gamma_d) * np.cos(psi_d),
            np.cos(gamma_d) * np.sin(psi_d),
            np.sin(gamma_d),
        ],
        dtype=float,
    )

    Ld = 3000.0
    rv = rT - Ld * ev_d
    Rs = 4000.0
    Vref = V0

    Lambda_diag = np.array([0.03, 0.03, 0.03], dtype=float)
    K_diag = np.array([1.8, 1.8, 1.8], dtype=float)
    Eta_diag = np.array([5.0, 5.0, 5.0], dtype=float)
    phi = np.array([15.0, 15.0, 15.0], dtype=float)

    u_max = np.array([20.0, 20.0, 20.0], dtype=float)

    dist_amp = np.array([0.3, 0.3, 0.2], dtype=float)

    dt = 0.01
    tEnd = 200.0
    N = int(np.floor(tEnd / dt)) + 1

    R_hit = 20.0

    # =========================
    # 数据初始化
    # =========================
    t = np.linspace(0.0, tEnd, N)
    X = np.zeros((6, N), dtype=float)
    X[:, 0] = np.array([x0, y0, z0, Vx0, Vy0, Vz0], dtype=float)

    R_hist = np.full(N, np.nan, dtype=float)
    sigma_hist = np.full(N, np.nan, dtype=float)
    psi_hist = np.full(N, np.nan, dtype=float)
    gamma_hist = np.full(N, np.nan, dtype=float)
    ang_err_hist = np.full(N, np.nan, dtype=float)
    er_hist = np.full((3, N), np.nan, dtype=float)
    eV_hist = np.full((3, N), np.nan, dtype=float)
    S = np.full((3, N), np.nan, dtype=float)
    U = np.full((3, N), np.nan, dtype=float)

    hit_index = N - 1
    hit_flag = False
    ground_hit_flag = False
    Vd_prev = np.zeros(3, dtype=float)

    # =========================
    # 主仿真循环
    # =========================
    for k in range(N - 1):
        r = X[:3, k]
        V = X[3:, k]

        quantities = compute_guidance_quantities(
            r=r,
            V=V,
            rT=rT,
            rv=rv,
            Rs=Rs,
            Vref=Vref,
            ev_d=ev_d,
            Lambda_diag=Lambda_diag,
            Vd_prev=Vd_prev,
            dt=dt,
            is_first_step=(k == 0),
        )

        R_hist[k] = quantities["R"]
        sigma_hist[k] = quantities["sigma"]
        psi_hist[k] = quantities["psi"]
        gamma_hist[k] = quantities["gamma"]
        ang_err_hist[k] = quantities["ang_err"]
        er_hist[:, k] = quantities["er"]
        eV_hist[:, k] = quantities["eV"]
        S[:, k] = quantities["s"]

        # 扰动项 d = [dx, dy, dz]^T
        d = np.array(
            [
                dist_amp[0] * np.sin(0.20 * t[k]),
                dist_amp[1] * np.cos(0.15 * t[k]),
                dist_amp[2] * np.sin(0.35 * t[k]),
            ],
            dtype=float,
        )

        sat_s = sat_vec(quantities["s"] / phi)

        # 滑模控制律：u = Vd_dot - Lambda*V - gvec - K*s - Eta*sat(s/phi)
        u = (
            quantities["Vd_dot"]
            - Lambda_diag * V
            - gvec
            - K_diag * quantities["s"]
            - Eta_diag * sat_s
        )

        # 控制限幅
        u = np.clip(u, -u_max, u_max)
        U[:, k] = u

        # 欧拉积分
        r_dot = V
        V_dot = u + gvec + d
        X_next = X[:, k] + np.hstack((r_dot, V_dot)) * dt

        # 命中判据
        if quantities["R"] <= R_hit:
            X[:, k + 1] = X_next
            hit_index = k + 1
            hit_flag = True
            break

        # 地面交点处理
        if X[2, k] > 0.0 and X_next[2] <= 0.0:
            alpha = X[2, k] / (X[2, k] - X_next[2])
            X_ground = X[:, k] + alpha * (X_next - X[:, k])
            X_ground[2] = 0.0
            X[:, k + 1] = X_ground
            ground_hit_flag = True
            hit_index = k + 1
            break

        X[:, k + 1] = X_next
        Vd_prev = quantities["Vd"].copy()

    # 若未提前终止，则默认取末时刻
    if not hit_flag and not ground_hit_flag:
        hit_index = N - 1

    # =========================
    # 末端数据与历史量补齐
    # =========================
    r_final = X[:3, hit_index]
    V_final = X[3:, hit_index]

    final_quantities = compute_guidance_quantities(
        r=r_final,
        V=V_final,
        rT=rT,
        rv=rv,
        Rs=Rs,
        Vref=Vref,
        ev_d=ev_d,
        Lambda_diag=Lambda_diag,
        Vd_prev=Vd_prev,
        dt=dt,
        is_first_step=(hit_index == 0),
    )

    psi_f = final_quantities["psi"]
    gamma_f = final_quantities["gamma"]
    s_final = final_quantities["s"]
    er_final = final_quantities["er"]
    eV_final = final_quantities["eV"]
    R_final = final_quantities["R"]
    sigma_final = final_quantities["sigma"]
    ang_err_f = final_quantities["ang_err"]

    R_hist[hit_index] = R_final
    sigma_hist[hit_index] = sigma_final
    psi_hist[hit_index] = psi_f
    gamma_hist[hit_index] = gamma_f
    ang_err_hist[hit_index] = ang_err_f
    er_hist[:, hit_index] = er_final
    eV_hist[:, hit_index] = eV_final
    S[:, hit_index] = s_final

    if hit_index > 0 and np.any(np.isnan(U[:, hit_index])):
        U[:, hit_index] = U[:, hit_index - 1]

    # 裁剪有效时间长度
    valid_slice = slice(0, hit_index + 1)
    t_plot = t[valid_slice]
    X_plot = X[:, valid_slice]
    R_plot = R_hist[valid_slice]
    sigma_plot = sigma_hist[valid_slice]
    psi_plot = psi_hist[valid_slice]
    gamma_plot = gamma_hist[valid_slice]
    ang_err_plot = ang_err_hist[valid_slice]
    er_plot = er_hist[:, valid_slice]
    eV_plot = eV_hist[:, valid_slice]
    S_plot = S[:, valid_slice]
    U_plot = U[:, valid_slice]

    # =========================
    # 结果输出
    # =========================
    V_final_norm = np.linalg.norm(V_final)
    ev_final = safe_unit(V_final, ev_d)
    theta_err = direction_error_angle(ev_final, ev_d)
    miss_distance = compute_terminal_miss_distance(rT, r_final, V_final)

    print("=" * 72)
    print("三维滑翔飞行器滑模末制导仿真结果")
    print("=" * 72)
    print(f"{'是否命中':<24s}: {'是' if hit_flag else '否'}")
    print(f"{'是否地面截获':<24s}: {'是' if ground_hit_flag else '否'}")
    print(
        f"{'末端位置':<24s}: "
        f"[{r_final[0]:10.3f}, {r_final[1]:10.3f}, {r_final[2]:10.3f}] m"
    )
    print(
        f"{'目标位置':<24s}: "
        f"[{rT[0]:10.3f}, {rT[1]:10.3f}, {rT[2]:10.3f}] m"
    )
    print(f"{'脱靶量':<24s}: {miss_distance:10.3f} m")
    print(f"{'末端速度大小':<24s}: {V_final_norm:10.3f} m/s")
    print(f"{'末端航向角':<24s}: {np.rad2deg(psi_f):10.3f} deg")
    print(f"{'期望航向角':<24s}: {np.rad2deg(psi_d):10.3f} deg")
    print(f"{'末端弹道倾角':<24s}: {np.rad2deg(gamma_f):10.3f} deg")
    print(f"{'期望弹道倾角':<24s}: {np.rad2deg(gamma_d):10.3f} deg")
    print(f"{'末端速度方向误差角':<24s}: {np.rad2deg(theta_err):10.3f} deg")
    print("=" * 72)

    # =========================
    # 绘图
    # =========================
    plt.close("all")

    fig1 = plt.figure(figsize=(10, 8))
    ax1 = fig1.add_subplot(111, projection="3d")
    ax1.plot(X_plot[0], X_plot[1], X_plot[2], linewidth=2.0, label="Flight Trajectory")
    ax1.scatter(rT[0], rT[1], rT[2], c="r", s=80, marker="o", label="Target")
    ax1.scatter(rv[0], rv[1], rv[2], c="g", s=80, marker="^", label="Virtual Target")
    ax1.set_xlabel("x (m)")
    ax1.set_ylabel("y (m)")
    ax1.set_zlabel("z (m)")
    ax1.set_title("3D Flight Trajectory")
    ax1.legend()
    ax1.grid(True)
    fig1.tight_layout()

    fig2, ax2 = plt.subplots(figsize=(9, 5))
    ax2.plot(t_plot, R_plot, linewidth=2.0)
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("R (m)")
    ax2.set_title("Relative Distance vs Time")
    ax2.grid(True)
    fig2.tight_layout()

    fig3, ax3 = plt.subplots(figsize=(9, 5))
    ax3.plot(t_plot, U_plot[0], label="ux")
    ax3.plot(t_plot, U_plot[1], label="uy")
    ax3.plot(t_plot, U_plot[2], label="uz")
    ax3.set_xlabel("Time (s)")
    ax3.set_ylabel("u (m/s^2)")
    ax3.set_title("Control Inputs")
    ax3.legend()
    ax3.grid(True)
    fig3.tight_layout()

    fig4, ax4 = plt.subplots(figsize=(9, 5))
    ax4.plot(t_plot, S_plot[0], label="sx")
    ax4.plot(t_plot, S_plot[1], label="sy")
    ax4.plot(t_plot, S_plot[2], label="sz")
    ax4.set_xlabel("Time (s)")
    ax4.set_ylabel("s")
    ax4.set_title("Sliding Surfaces")
    ax4.legend()
    ax4.grid(True)
    fig4.tight_layout()

    fig5, axes5 = plt.subplots(1, 3, figsize=(15, 4.5))
    axes5[0].plot(er_plot[0], eV_plot[0], linewidth=1.5)
    axes5[0].set_xlabel("erx (m)")
    axes5[0].set_ylabel("eVx (m/s)")
    axes5[0].set_title("Phase Plane: x")
    axes5[0].grid(True)
    axes5[1].plot(er_plot[1], eV_plot[1], linewidth=1.5)
    axes5[1].set_xlabel("ery (m)")
    axes5[1].set_ylabel("eVy (m/s)")
    axes5[1].set_title("Phase Plane: y")
    axes5[1].grid(True)
    axes5[2].plot(er_plot[2], eV_plot[2], linewidth=1.5)
    axes5[2].set_xlabel("erz (m)")
    axes5[2].set_ylabel("eVz (m/s)")
    axes5[2].set_title("Phase Plane: z")
    axes5[2].grid(True)
    fig5.tight_layout()

    fig6, axes6 = plt.subplots(3, 1, figsize=(9, 10), sharex=True)
    labels = ["x", "y", "z"]
    for i in range(3):
        axes6[i].plot(t_plot, eV_plot[i], label=f"eV{labels[i]}")
        axes6[i].plot(t_plot, -Lambda_diag[i] * er_plot[i], "--", label=f"-lambda_{labels[i]} * er{labels[i]}")
        axes6[i].set_ylabel("Value")
        axes6[i].set_title(f"Constraint Relation: {labels[i]}")
        axes6[i].legend()
        axes6[i].grid(True)
    axes6[-1].set_xlabel("Time (s)")
    fig6.tight_layout()

    fig7, ax7 = plt.subplots(figsize=(9, 5))
    ax7.plot(t_plot, sigma_plot, linewidth=2.0)
    ax7.set_xlabel("Time (s)")
    ax7.set_ylabel("sigma")
    ax7.set_title("Switching Weight sigma")
    ax7.grid(True)
    fig7.tight_layout()

    fig8, ax8 = plt.subplots(figsize=(9, 5))
    ax8.plot(t_plot, np.rad2deg(ang_err_plot), linewidth=2.0)
    ax8.set_xlabel("Time (s)")
    ax8.set_ylabel("Angle Error (deg)")
    ax8.set_title("Velocity Direction Error Angle")
    ax8.grid(True)
    fig8.tight_layout()

    fig9, ax9 = plt.subplots(figsize=(9, 5))
    ax9.plot(t_plot, np.rad2deg(psi_plot), label="psi")
    ax9.axhline(np.rad2deg(psi_d), color="r", linestyle="--", label="psi_d")
    ax9.set_xlabel("Time (s)")
    ax9.set_ylabel("Heading Angle (deg)")
    ax9.set_title("Heading Angle Comparison")
    ax9.legend()
    ax9.grid(True)
    fig9.tight_layout()

    fig10, ax10 = plt.subplots(figsize=(9, 5))
    ax10.plot(t_plot, np.rad2deg(gamma_plot), label="gamma")
    ax10.axhline(np.rad2deg(gamma_d), color="r", linestyle="--", label="gamma_d")
    ax10.set_xlabel("Time (s)")
    ax10.set_ylabel("Flight Path Angle (deg)")
    ax10.set_title("Flight Path Angle Comparison")
    ax10.legend()
    ax10.grid(True)
    fig10.tight_layout()

    backend_name = plt.get_backend().lower()
    if "agg" in backend_name:
        print("当前使用非交互式绘图后端，已完成绘图对象生成，未执行 plt.show()。")
    else:
        plt.show()


if __name__ == "__main__":
    main()
