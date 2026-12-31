import math
import numpy as np
import mujoco


class Sensor:
    """传感器类"""
    def __init__(self, data:mujoco.MjData):
        self.data = data

    def get_rpy(self) -> np.ndarray: 
        """获取车体 IMU 欧拉角"""
        wxyz = self.data.sensor("orientation").data[:]
        return np.array(self._quat_to_euler(*wxyz))
    
    def get_wxyz(self) -> np.ndarray:
        """获取车体 IMU 角度四元素"""
        return np.array(self.data.sensor("orientation").data)
    
    def get_gyro(self) -> np.ndarray:
        """获取车体 IMU 三轴角速度 (gx, gy, gz)，单位 rad/s"""
        return np.array(self.data.sensor("angular_vel").data)

    def get_wheel_pos(self) -> tuple[float, float]:
        """获取左右轮编码器角度 (left_pos, right_pos)，单位 rad"""
        l_pos = float(self.data.sensor("leftwheel_pos").data[0])
        r_pos = float(self.data.sensor("rightwheel_pos").data[0])
        return l_pos, r_pos

    def get_wheel_vel(self) -> tuple[float, float]:
        """获取左右轮角速度 (left_vel, right_vel)，单位 rad/s"""
        l_vel = float(self.data.sensor("leftwheel_vel").data[0])
        r_vel = float(self.data.sensor("rightwheel_vel").data[0])
        return l_vel, r_vel
    
    def get_hip_pos(self):
        """获取左右髋关节电机位置"""
        r1_pos = float(self.data.sensor("right1_pos").data[0])
        r2_pos = float(self.data.sensor("right2_pos").data[0])
        l1_pos = float(self.data.sensor("left1_pos").data[0])
        l2_pos = float(self.data.sensor("left2_pos").data[0])
        return r1_pos, r2_pos, l1_pos, l2_pos
        
    
    # ======== 工具函数 ========
    def _quat_to_euler(self, w, x, y, z):
        """四元数 wxyz 转 欧拉角 RPY, 弧度制"""
        roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
        sinp = max(-1.0, min(1.0, 2.0 * (w * y - z * x)))
        pitch = math.asin(sinp)
        yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
        return roll, pitch, yaw




if __name__ == "__main__":
    pass