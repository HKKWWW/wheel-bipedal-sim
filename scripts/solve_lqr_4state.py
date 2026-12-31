import numpy as np
from scipy.linalg import solve_discrete_are, expm

# 物理参数 robot_pos.xml
R = 0.06                 # 轮子半径 (m)
mw = 1.2                 # 两轮总质量 (2 * 0.6 kg)
Iw = 0.5 * mw * R**2     # 两轮总转动惯量
Mb = 2.491 + 0.1708      # 机身 + 锁死的两条腿总质量 (kg)
Ib = 0.015               # 机身+腿绕质心的俯仰惯量 (kg·m^2)
g = 9.81
dt = 0.002

# LQR 权重：[q_pitch, q_dpitch, q_x, q_v]
# 调大 q_v（速度阻尼）、适度控制 q_x（位置弹簧），可大幅抑制速度超调与低频震荡
Q = np.diag([500.0, 30.0, 60.0, 120.0])
R_w = np.array([[10.0]])


def solve_k_for_lc(Lc: float) -> np.ndarray:
    """给定质心高度 Lc (m)，求解离散 LQR 单轮反馈增益 K (shape: (4,))"""
    M_mat = np.array([
        [mw + Iw / R**2 + Mb, Mb * Lc],
        [Mb * Lc,             Ib + Mb * Lc**2],
    ])
    M_inv = np.linalg.inv(M_mat)
    a_vec = M_inv @ np.array([0.0, Mb * g * Lc])
    b_vec = M_inv @ np.array([1.0 / R, -1.0])

    # 连续状态空间 x = [theta, dtheta, x, dx]^T
    A = np.array([
        [0.0,      1.0, 0.0, 0.0],
        [a_vec[1], 0.0, 0.0, 0.0],
        [0.0,      0.0, 0.0, 1.0],
        [a_vec[0], 0.0, 0.0, 0.0],
    ])
    B = np.array([[0.0], [b_vec[1]], [0.0], [b_vec[0]]])

    # 零阶保持离散化
    n, m = A.shape[0], B.shape[1]
    M_aug = np.zeros((n + m, n + m))
    M_aug[:n, :n] = A * dt
    M_aug[:n, n:] = B * dt
    expM = expm(M_aug)
    G, H = expM[:n, :n], expM[:n, n:]

    # 求解离散代数黎卡提方程
    P = solve_discrete_are(G, H, Q, R_w)
    K_total = np.linalg.inv(R_w + H.T @ P @ H) @ (H.T @ P @ G)
    return K_total[0] / 2.0


def fit_k_poly(lc_min: float = 0.09, lc_max: float = 0.20, num: int = 25, deg: int = 2) -> np.ndarray:
    """在 [lc_min, lc_max] 采样 num 个腿高分别求解 K，再对 4 个分量做多项式拟合"""
    lc_samples = np.linspace(lc_min, lc_max, num)
    k_samples = np.array([solve_k_for_lc(lc) for lc in lc_samples])  # shape: (num, 4)

    print("采样点 (Lc -> 单轮增益 K):")
    for lc, k in zip(lc_samples[::4], k_samples[::4]):
        print(f"  Lc={lc:.3f}m -> K={np.round(k, 4)}")

    coeffs = np.array([np.polyfit(lc_samples, k_samples[:, i], deg) for i in range(4)])

    k_fit = np.column_stack([np.polyval(coeffs[i], lc_samples) for i in range(4)])
    max_err = np.max(np.abs(k_samples - k_fit))
    print(f"\n拟合区间: [{lc_min:.2f}, {lc_max:.2f}]m, 采样点数: {num}, 阶数: {deg}, 最大拟合误差: {max_err:.6f}")
    return coeffs


if __name__ == "__main__":
    coeffs = fit_k_poly(lc_min=0.09, lc_max=0.20, num=25, deg=2)
    print("\nK(Lc) 二次多项式系数矩阵 (可直接复制到 lqr.py):")
    print("K_POLY_COEFFS = np.array([")
    for row in coeffs:
        print(f"    [{row[0]:+.6f}, {row[1]:+.6f}, {row[2]:+.6f}],")
    print("])")
