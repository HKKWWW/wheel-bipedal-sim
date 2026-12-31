# 测试传感器数据读取
import time
import math
import mujoco
import mujoco.viewer


def quat_to_euler(w, x, y, z):
    """MuJoCo 四元数 (w, x, y, z) 转 ZYX 欧拉角 (roll, pitch, yaw)，单位 rad"""
    roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    sinp = max(-1.0, min(1.0, 2.0 * (w * y - z * x)))
    pitch = math.asin(sinp)
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return roll, pitch, yaw


m = mujoco.MjModel.from_xml_path("assets/robot.xml")
d = mujoco.MjData(m)

# 踩坑提醒：第 0 帧 mj_step 还没跑之前，sensordata 全是 0，先 forward 刷新一次
mujoco.mj_forward(m, d)

with mujoco.viewer.launch_passive(m, d) as viewer:
    last_print = 0.0
    while viewer.is_running():
        step_start = time.time()

        mujoco.mj_step(m, d)
        viewer.sync()

        if d.time - last_print >= 0.2:
            # 1. 读 6 个关节位置 (rad) 和速度 (rad/s)
            r1_pos = d.sensor("right1_pos").data[0]
            r2_pos = d.sensor("right2_pos").data[0]
            rw_vel = d.sensor("rightwheel_vel").data[0]

            l1_pos = d.sensor("left1_pos").data[0]
            l2_pos = d.sensor("left2_pos").data[0]
            lw_vel = d.sensor("leftwheel_vel").data[0]

            # 2. 读 IMU 四元数 → 转欧拉角（转成角度方便肉眼看）
            w, x, y, z = d.sensor("orientation").data
            roll, pitch, yaw = quat_to_euler(w, x, y, z)

            # 3. 读 IMU 三轴角速度 (rad/s) 和线加速度 (m/s^2)
            gx, gy, gz = d.sensor("angular_vel").data
            ax, ay, az = d.sensor("linear_accel").data

            print(
                f"t={d.time:5.1f}s | "
                f"RPY(deg)=({math.degrees(roll):+6.1f}, {math.degrees(pitch):+6.1f}, {math.degrees(yaw):+6.1f}) | "
                f"gyro_y={gy:+5.2f} rad/s | "
                f"右髋=({r1_pos:+.2f}, {r2_pos:+.2f}) 左髋=({l1_pos:+.2f}, {l2_pos:+.2f}) | "
                f"轮速=({rw_vel:+.2f}, {lw_vel:+.2f})"
            )
            last_print = d.time

        remain = m.opt.timestep - (time.time() - step_start)
        if remain > 0:
            time.sleep(remain)