import logging
import math
import time

import gym
import numpy as np
import torch
import torch.autograd
from gym import wrappers, logger as gym_log
from gym.wrappers.record_video import RecordVideo
from mpc import mpc

# 设置Gym的日志级别为INFO
gym_log.set_level(gym_log.INFO)
# 设置Python的日志记录器
logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.DEBUG,
                    format='[%(levelname)s %(asctime)s %(pathname)s:%(lineno)d] %(message)s',
                    datefmt='%m-%d %H:%M:%S')

if __name__ == "__main__":
    # 定义环境名称
    # ENV_NAME = "Pendulum-v0"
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

    # 定义角度归一化函数
    def angle_normalize(x):
        return (((x + math.pi) % (2 * math.pi)) - math.pi)

    # 设置初始状态为向下摆动
    downward_start = True
    # 创建环境并绕过默认的时间限制包装器
    env = gym.make(ENV_NAME).env
    env.reset()
    if downward_start:
        env.state = [np.pi, 1]  # 设置初始状态为角度π，角速度1

    # 使用Monitor包装环境以记录视频
    # env = wrappers.Monitor(env, '/tmp/box_ddp_pendulum/', force=True)
    env = RecordVideo(
    env,
    video_folder='./',
    episode_trigger=lambda x: True,  # 所有episode都录屏
    name_prefix='pendulum_mpc')
    env.reset()
    if downward_start:
        env.env.state = [np.pi, 1]

    # 定义状态和动作的维度
    nx = 2  # 状态维度
    nu = 1  # 动作维度

    # 初始化动作序列
    u_init = None
    # 是否渲染环境
    render = True
    # 每隔多少次迭代重新训练
    retrain_after_iter = 50
    # 总共运行的迭代次数
    run_iter = 500

    # 定义目标权重和目标状态
    goal_weights = torch.tensor((1., 0.1))  # 状态权重
    goal_state = torch.tensor((0., 0.))  # 目标状态（角度为0，角速度为0）
    ctrl_penalty = 0.001  # 控制代价权重

    # 构造二次型代价函数的权重矩阵和线性项
    q = torch.cat((
        goal_weights,
        ctrl_penalty * torch.ones(nu)
    ))  # 状态和动作的权重
    px = -torch.sqrt(goal_weights) * goal_state
    p = torch.cat((px, torch.zeros(nu)))
    Q = torch.diag(q).repeat(TIMESTEPS, N_BATCH, 1, 1)  # 时间步长 x 批量大小 x (状态+动作)维度 x (状态+动作)维度
    p = p.repeat(TIMESTEPS, N_BATCH, 1)
    cost = mpc.QuadCost(Q, p)  # 定义二次型代价函数

    # 运行MPC控制器
    total_reward = 0  # 初始化总奖励
    for i in range(run_iter):
        # 获取当前状态
        state = env.state.copy()
        state = torch.tensor(state).view(1, -1)
        command_start = time.perf_counter()  # 记录开始时间

        # 创建MPC控制器
        ctrl = mpc.MPC(nx, nu, TIMESTEPS, u_lower=ACTION_LOW, u_upper=ACTION_HIGH, lqr_iter=LQR_ITER,
                       exit_unconverged=False, eps=1e-2,
                       n_batch=N_BATCH, backprop=False, verbose=0, u_init=u_init,
                       grad_method=mpc.GradMethods.AUTO_DIFF)

        # 根据当前状态、动力学模型和代价函数计算动作
        nominal_states, nominal_actions, nominal_objs = ctrl(state, cost, PendulumDynamics())
        action = nominal_actions[0]  # 选择第一个计划的动作
        u_init = torch.cat((nominal_actions[1:], torch.zeros(1, N_BATCH, nu)), dim=0)  # 更新动作序列

        # 记录计算时间
        elapsed = time.perf_counter() - command_start
        # 执行动作并获取奖励
        s, r, _, _ = env.step(action.detach().numpy())
        total_reward += r  # 累加奖励
        logger.debug("action taken: %.4f cost received: %.4f time taken: %.5fs", action, -r, elapsed)
        if render:
            env.render()  # 渲染环境

    # 输出总奖励
    logger.info("Total reward %f", total_reward)
