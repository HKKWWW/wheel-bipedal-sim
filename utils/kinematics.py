"""对称五连杆腿正/逆运动学（对应 assets/robot_pos.xml）"""
import math

# 几何参数 (m)，来自 assets/robot_pos.xml
HIP_HALF_DIST = 0.04    # 髋关节半间距 d
L_THIGH = 0.075         # 大腿长 l1
L_SHANK = 0.14          # 小腿长 l2
COM_ABOVE_HIP = 0.0033  # 躯干质心相对髋轴线的竖直偏移 (m)

# 安全腿长范围 (m)：避开蹲太低撞限位和拉太直接近奇异点
L_MIN = 0.10
L_MAX = 0.185


def leg_length_to_hip_angle(leg_length: float) -> float:
    """逆运动学：给定目标腿长 L（髋轴线到轮轴的竖直距离，m），
    返回对称菱形站立时的髋关节角度 alpha (rad > 0)。
    """
    L = max(L_MIN, min(L_MAX, float(leg_length)))
    r = math.hypot(HIP_HALF_DIST, L)
    beta = math.atan2(HIP_HALF_DIST, L)

    cos_gamma = (L_THIGH**2 + r**2 - L_SHANK**2) / (2.0 * L_THIGH * r)
    cos_gamma = max(-1.0, min(1.0, cos_gamma))
    gamma = math.acos(cos_gamma)

    return gamma - beta


def hip_angle_to_leg_length(alpha: float) -> float:
    """正运动学：给定对称髋关节角度 alpha (rad)，返回当前腿长 L (m)。"""
    xk = HIP_HALF_DIST + L_THIGH * math.sin(alpha)
    under_sqrt = max(0.0, L_SHANK**2 - xk**2)
    return L_THIGH * math.cos(alpha) + math.sqrt(under_sqrt)


def leg_length_to_com_height(leg_length: float) -> float:
    """由腿长 L 换算轮轴到躯干质心的高度 Lc (m)。"""
    return leg_length + COM_ABOVE_HIP


if __name__ == "__main__":
    for L in [0.10, 0.12, 0.14, 0.16, 0.18]:
        a = leg_length_to_hip_angle(L)
        L_back = hip_angle_to_leg_length(a)
        print(f"L={L:.3f}m -> alpha={a:.4f} rad -> L_back={L_back:.6f}m")
