# 测试车体控制
import time
import math
import mujoco
import mujoco.viewer

# 1. 加载模型（静态）和仿真数据（动态）
m = mujoco.MjModel.from_xml_path("./assets/robot_pos.xml")
d = mujoco.MjData(m)

# 另外两个轮子是 m.actuator("right_torque").id 和 m.actuator("left_torque").id
d.ctrl[:] = 0.0
with mujoco.viewer.launch_passive(m, d) as viewer:
    last_print = 0.0
    while viewer.is_running():

        # 4. 物理步进 1 步（dt = 0.002s）并刷新画面
        mujoco.mj_step(m, d)
        viewer.sync()

        time.sleep(0.002)