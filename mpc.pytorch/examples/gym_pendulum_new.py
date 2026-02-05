import logging
import math
import time

import gym
import numpy as np
import torch
import torch.autograd
from gym import logger as gym_log
# 替换 Monitor 为 RecordVideo（Gym 1.26.1 官方推荐）
from gym.wrappers.record_video import RecordVideo
from mpc import mpc

# 设置Gym的日志级别为INFO
gym_log.set_level(gym_log.INFO)
# 设置Python的日志记录器
logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.DEBUG,
                    format='[%(levelname)s %(asctime)s %(pathname)s:%(lineno)d] %(message)s',
                    datefmt='%m-%d %H:%M:%S')

# 定义角度归一化函数（提前定义，避免作用域问题）
def angle_normalize(x):
    return (((x + math.pi) % (2 * math.pi)) - math.pi)

# 定义摆的动力学模型
class PendulumDynamics(torch.nn.Module):
    def forward(self, state, action):
        # 提取状态中的角度和角速度
        th = state[:, 0].view(-1, 1)
        thdot = state[:, 1].view(-1, 1)

        # 定义物理参数
        g = 10  # 重力加速度
        m = 1   # 摆的质量
        l = 1   # 摆的长度
        dt = 0.05  # 时间步长

        # 限制动作的范围
        u = action
        u = torch.clamp(u, -2, 2)

        # 计算新的角速度和角度
        newthdot = thdot + (-3 * g / (2 * l) * torch.sin(th + np.pi) + 3. / (m * l ** 2) * u) * dt
        newth = th + newthdot * dt
        newthdot = torch.clamp(newthdot, -8, 8)  # 限制角速度的范围

        # 更新状态并返回
        state = torch.cat((angle_normalize(newth), newthdot), dim=1)
        return state

if __name__ == "__main__":
    # 定义环境名称
    ENV_NAME = "Pendulum-v1"
    # 定义MPC的时间步长
    TIMESTEPS = 10  # T
    # 定义批量大小
    N_BATCH = 1
    # 定义LQR迭代次数
    LQR_ITER = 5
    # 定义动作的上下界
    ACTION_LOW = -2.0
    ACTION_HIGH = 2.0

    # 设置初始状态为向下摆动
    downward_start = True
    # 创建环境（Gym 1.26.1 标准写法）
    env = gym.make(ENV_NAME, render_mode="rgb_array")  # 显式指定渲染模式，兼容录屏

    # 重置环境后设置初始状态（Gym 1.26.1 需通过unwrapped访问原始环境）
    # obs, _ = env.reset()
    obs = env.reset()
    if downward_start:
        env.unwrapped.state = [np.pi, 1.0]  # 设置初始状态：角度π（向下），角速度1

    # 替换 Monitor 为 RecordVideo（核心修改）
    env = RecordVideo(
        env,
        video_folder='./',  # 视频保存路径
        episode_trigger=lambda x: True,          # 所有episode都录屏
        name_prefix='pendulum_mpc',              # 视频文件前缀
    )

    # 应用录屏包装器后重新重置环境
    env.reset()
    if downward_start:
        env.unwrapped.state = [np.pi, 1.0]

    # 定义状态和动作的维度
    nx = 2  # 状态维度（角度、角速度）
    nu = 1  # 动作维度（扭矩）

    # 初始化动作序列
    u_init = None
    # 是否渲染环境（RecordVideo已包含渲染，这里保持True）
    render = True
    # 总共运行的迭代次数
    run_iter = 500

    # 定义目标权重和目标状态
    goal_weights = torch.tensor((1., 0.1))  # 状态权重（角度权重1，角速度权重0.1）
    goal_state = torch.tensor((0., 0.))     # 目标状态：角度0（直立）、角速度0
    ctrl_penalty = 0.001                    # 控制代价权重（避免动作过大）

    # 构造二次型代价函数的权重矩阵和线性项
    q = torch.cat((
        goal_weights,
        ctrl_penalty * torch.ones(nu)
    ))  # 合并状态和动作的权重
    px = -torch.sqrt(goal_weights) * goal_state
    p = torch.cat((px, torch.zeros(nu)))
    Q = torch.diag(q).repeat(TIMESTEPS, N_BATCH, 1, 1)  # 扩展到时间步和批量
    p = p.repeat(TIMESTEPS, N_BATCH, 1)
    cost = mpc.QuadCost(Q, p)  # 定义二次型代价函数

    # 运行MPC控制器
    total_reward = 0  # 初始化总奖励
    for i in range(run_iter):
        # 获取当前状态（Gym 1.26.1 需从unwrapped获取原始状态）
        state = env.unwrapped.state.copy()
        state = torch.tensor(state, dtype=torch.float32).view(1, -1)  # 显式指定float32，避免类型错误
        command_start = time.perf_counter()  # 记录MPC计算开始时间

        # 创建MPC控制器
        ctrl = mpc.MPC(nx, nu, TIMESTEPS, 
                       u_lower=ACTION_LOW, u_upper=ACTION_HIGH, 
                       lqr_iter=LQR_ITER, exit_unconverged=False, 
                       eps=1e-2, n_batch=N_BATCH, backprop=False, 
                       verbose=0, u_init=u_init,
                       grad_method=mpc.GradMethods.AUTO_DIFF)

        # 计算最优动作序列
        nominal_states, nominal_actions, nominal_objs = ctrl(state, cost, PendulumDynamics())
        action = nominal_actions[0]  # 仅执行第一个动作（MPC滚动时域核心）
        # 更新动作序列初始值（滑动窗口）
        u_init = torch.cat((nominal_actions[1:], torch.zeros(1, N_BATCH, nu)), dim=0)

        # 记录MPC计算耗时
        elapsed = time.perf_counter() - command_start
        
        # 执行动作（适配Gym 1.26.1的step返回值：obs, reward, terminated, truncated, info）
        action_np = action.detach().numpy().flatten()  # 转换为numpy数组并展平，避免维度错误
        s, r, terminated, truncated = env.step(action_np)
        total_reward += r  # 累加奖励

        # 打印调试信息
        logger.debug("Iter %d | action: %.4f | cost: %.4f | time: %.5fs", 
                     i, action.item(), -r, elapsed)
        
        # 渲染环境（RecordVideo会自动捕获渲染帧）
        if render:
            env.render()

        # 若episode结束，重置环境
        if terminated or truncated:
            env.reset()
            if downward_start:
                env.unwrapped.state = [np.pi, 1.0]

    # 输出总奖励
    logger.info("Total reward over %d iterations: %f", run_iter, total_reward)
    
    # 关闭环境，确保视频文件保存完整
    env.close()