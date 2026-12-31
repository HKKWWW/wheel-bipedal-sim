# lqr.py
import time
import queue
import threading

import numpy as np
import mujoco
import mujoco.viewer

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils.sensor import Sensor 
from utils import kinematics


WHEEL_RADIUS = 0.06
K_POLY_COEFFS = np.array([  # K 值拟合多项式系数
               [+21.236208, -20.893602, -4.292762],
               [-4.265326, -1.588056, -0.846323],
               [+0.346963, -0.546735, -1.008882],
               [-6.576720, +1.752191, -2.263307]],)
TARGET_L = 0.14  # 目标腿长
TARGET_V = 0.0
TARGET_W = 0.0


class LQR:
    def __init__(self, 
                 data:mujoco.MjData,
                 K:np.ndarray=np.array([-5.659, -0.994, -0.9798, -1.4831]),
                 kp_yaw:float=0.0,
                 kd_yaw:float=0.0,
                 step_time=0.002):
        self.data = data
        self.K = K
        self.kp_yaw = kp_yaw
        self.kd_yaw = kd_yaw
        self.sensor = Sensor(data)
        
        self.state = np.zeros(4)  # 状态向量
        l_pos, r_pos = self.sensor.get_wheel_pos()
        self.x_ref = WHEEL_RADIUS * (l_pos - r_pos) / 2.0
        self.v_ref = 0.0
        self.dt = step_time

        self.w = self.sensor.get_gyro()[2]; self.last_w = 0.0
        
        self._updata_state()

        self.leg_length_msg = queue.Queue(maxsize=5)  # 腿长消息队列
        self.set_leg_length_thread = threading.Thread(target=self._set_leg_length_thread, daemon=True)
        self.set_leg_length_thread.start()

        
    def keep_stand(self, v_ref:float=0.0, w_ref:float=0.0):
        self.v_ref = v_ref
        self._updata_state()
        self._update_K()
        
        u = float(-self.K @ self.state)
        tau = np.clip(u, -2.0, 2.0)    # 限幅到 XML 规定的最大扭矩
        taw_tau = self._calc_yaw_tau(w_ref)
        left_tau = float(np.clip(tau-taw_tau, -2.0, 2.0))
        right_tau = float(np.clip(-tau-taw_tau, -2.0, 2.0))
        self.set_wheel_tau(left_tau, right_tau)  # 设置轮子力矩

    def set_leg_length(self, target_length):
        # 控制髋关节电机角度，腿长 -> 关节电机角度
        alpha = kinematics.leg_length_to_hip_angle(target_length)
        self.leg_length_msg.put(alpha)
        
        
    def _set_leg_length_thread(self):
        cur_alpha = kinematics.leg_length_to_hip_angle(TARGET_L)
        while True:
            alpha = self.leg_length_msg.get()
            delta = alpha - cur_alpha
            while abs(alpha - cur_alpha) >= 0.001:
                cur_alpha += delta * 0.01
                self.data.ctrl[0], self.data.ctrl[1] = +cur_alpha, -cur_alpha
                self.data.ctrl[2], self.data.ctrl[3] = -cur_alpha, +cur_alpha
                time.sleep(0.003)

    def _updata_state(self):
        pitch = self.sensor.get_rpy()[1]
        omega = self.sensor.get_gyro()[1]
        l_pos, r_pos = self.sensor.get_wheel_pos()
        l_vel, r_vel = self.sensor.get_wheel_vel()

        x = WHEEL_RADIUS * (l_pos - r_pos) / 2.0
        v = WHEEL_RADIUS * (l_vel - r_vel) / 2.0

        self.x_ref += self.v_ref * self.dt
        self.x_ref = float(np.clip(self.x_ref, x-0.25, x+0.25))  # 限幅

        # 机身前倾角、前倾角速度、车轮前进位移、车轮前进速度
        self.state = np.array([pitch, omega, x-self.x_ref, v-self.v_ref]) 

    def _calc_yaw_tau(self, w_ref:float):
        self.w = self.sensor.get_gyro()[2]
        yaw_tau = self.kp_yaw * (w_ref - self.w) - self.kd_yaw * (self.w - self.last_w)
        yaw_tau = np.clip(yaw_tau, -0.5, 0.5)  # 限幅
        self.last_w = self.w
        return yaw_tau
        

    def _update_K(self):
        r1, r2, l1, l2 = self.sensor.get_hip_pos()
        alpha = (r1 - r2 - l1 + l2) / 4.0
        
        L = kinematics.hip_angle_to_leg_length(alpha)
        lc = kinematics.leg_length_to_com_height(L)
        lc = float(np.clip(lc, 0.09, 0.20))  # 多项式拟合区间

        self.K = np.array([np.polyval(row, lc) for row in K_POLY_COEFFS])


    def set_wheel_tau(self, left_wheel_tau, right_wheel_tau):
        self.data.ctrl[4:6] = [right_wheel_tau, left_wheel_tau]


def main():
    m = mujoco.MjModel.from_xml_path("./assets/robot_pos.xml")
    d = mujoco.MjData(m)
    K = np.array([[-6.3267, -1.0771, -1.9583, -2.1218]])
    Lqr_controller = LQR(d, K, 0.2, 0.05)

    angle = 1.0
    d.ctrl[0], d.ctrl[1] = +angle, -angle   # 右髋
    d.ctrl[2], d.ctrl[3] = -angle, +angle   # 左髋

    mujoco.mj_forward(m, d)

    def key_callback(keycode):
        global TARGET_L, TARGET_V, TARGET_W

        if keycode == 265:          # ↑ 升高
            TARGET_L = min(0.185, TARGET_L + 0.01)
            Lqr_controller.set_leg_length(TARGET_L)
        elif keycode == 264:        # ↓ 蹲低
            TARGET_L = max(0.10, TARGET_L - 0.01)
            Lqr_controller.set_leg_length(TARGET_L)
        elif keycode == ord('I'):   # 前进加速
            TARGET_V = min(1.0, TARGET_V + 0.2)
        elif keycode == ord('K'):   # 后退减速
            TARGET_V = max(-1.0, TARGET_V - 0.2)
        elif keycode == ord('J'):   # 左转
            TARGET_W = min(2.0, TARGET_W + 0.4)
        elif keycode == ord('L'):   # 右转
            TARGET_W = max(-2.0, TARGET_W - 0.4)
        elif keycode == ord('O'):   # 一键停车
            TARGET_V = 0.0
            TARGET_W = 0.0

        print(f"L={TARGET_L:.3f}m | v={TARGET_V:+.1f}m/s | w={TARGET_W:+.1f}rad/s")

    num = 0
    with mujoco.viewer.launch_passive(m, d, key_callback=key_callback) as viewer:
        viewer.sync()

        while viewer.is_running():
            Lqr_controller.keep_stand(TARGET_V, TARGET_W)

            num += 1
            if num % 50 == 0:
                num = 0
                print(f"机身前倾角: {Lqr_controller.state[0]:.5f} | 前倾角速度: {(Lqr_controller.state[1]):.5f}",
                f"| 车轮前进位移: {(Lqr_controller.state[2]+Lqr_controller.x_ref):.5f} ,"
                f"| 车轮前进速度: {Lqr_controller.state[3]+Lqr_controller.v_ref:.5f}") 
            
            mujoco.mj_step(m, d)
            viewer.sync()

            time.sleep(0.002)


if __name__ == "__main__":
    main()