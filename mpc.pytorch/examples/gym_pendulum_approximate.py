import logging
import math
import time

import gym
import numpy as np
import torch
import torch.autograd
from gym import logger as gym_log
# 替换 Monitor 为 RecordVideo
from gym.wrappers.record_video import RecordVideo
from mpc import mpc

gym_log.set_level(gym_log.INFO)
logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.DEBUG,
                    format='[%(levelname)s %(asctime)s %(pathname)s:%(lineno)d] %(message)s',
                    datefmt='%m-%d %H:%M:%S')

# 提前定义通用函数，避免作用域问题
def angle_normalize(x):
    return (((x + math.pi) % (2 * math.pi)) - math.pi)

def angular_diff_batch(a, b):
    """Angle difference from b to a (a - b) assumes the angles are not different by more than 2pi"""
    d = a - b
    d[d > math.pi] -= 2 * math.pi
    d[d < -math.pi] += 2 * math.pi
    return d

if __name__ == "__main__":
    ENV_NAME = "Pendulum-v1"
    TIMESTEPS = 10  # T
    # TIMESTEPS = 50  # T
    N_BATCH = 1
    # LQR_ITER = 50
    LQR_ITER = 200
    ACTION_LOW = -2.0
    ACTION_HIGH = 2.0
    d = "cuda"
    dtype = torch.double
    # new hyperparameters for approximate dynamics
    # H_UNITS = 16
    H_UNITS = 32
    # TRAIN_EPOCH = 150
    TRAIN_EPOCH = 2000
    FINE_TUNE_EPOCH = 100
    # BOOT_STRAP_ITER = 100
    BOOT_STRAP_ITER = 40000

    nx = 2
    nu = 1

    # 定义拟合动力学的神经网络
    # network = torch.nn.Sequential(
    #     torch.nn.Linear(nx + nu, H_UNITS),
    #     torch.nn.Tanh(),
    #     torch.nn.Linear(H_UNITS, H_UNITS),
    #     torch.nn.Tanh(),
    #     torch.nn.Linear(H_UNITS, nx)
    # ).double()
    network = torch.nn.Sequential(
    torch.nn.Linear(nx + nu, H_UNITS),
    torch.nn.Tanh(),
    torch.nn.Linear(H_UNITS, H_UNITS),
    torch.nn.Tanh(),
    torch.nn.Linear(H_UNITS, H_UNITS),
    torch.nn.Tanh(),
    torch.nn.Linear(H_UNITS, H_UNITS),
    torch.nn.Tanh(),
    torch.nn.Linear(H_UNITS, nx)
    ).double()
    # network = torch.nn.Sequential(
    # torch.nn.Linear(nx + nu, H_UNITS),
    # torch.nn.ReLU(),
    # torch.nn.Linear(H_UNITS, H_UNITS),
    # torch.nn.ReLU(),
    # torch.nn.Linear(H_UNITS, H_UNITS),
    # torch.nn.ReLU(),
    # torch.nn.Linear(H_UNITS, nx)
    # ).double()

    # 基于神经网络的近似动力学模型
    class PendulumDynamics(torch.nn.Module):
        def forward(self, state, perturbed_action):
            u = torch.clamp(perturbed_action, ACTION_LOW, ACTION_HIGH)
            if state.dim() == 1 or u.dim() == 1:  # 修复：is → ==（Python3 规范）
                state = state.view(1, -1)
                u = u.view(1, -1)
            if u.shape[1] > 1:
                u = u[:, 0].view(-1, 1)
            xu = torch.cat((state, u), dim=1)
            state_residual = network(xu)
            next_state = state + state_residual
            next_state[:, 0] = angle_normalize(next_state[:, 0])
            return next_state

    # 真实动力学模型（用于对比验证）
    def true_dynamics(state, action):
        th = state[:, 0].view(-1, 1)
        thdot = state[:, 1].view(-1, 1)

        g = 10
        m = 1
        l = 1
        dt = 0.05

        u = action
        u = torch.clamp(u, -2, 2)

        newthdot = thdot + (-3 * g / (2 * l) * torch.sin(th + np.pi) + 3. / (m * l ** 2) * u) * dt
        newth = th + newthdot * dt
        newthdot = torch.clamp(newthdot, -8, 8)

        state = torch.cat((angle_normalize(newth), newthdot), dim=1)
        return state

    # 初始化数据集和动力学模型
    dataset = None
    dynamics = PendulumDynamics()
    # 创建真实动力学验证集
    Nv = 1000
    statev = torch.cat(((torch.rand(Nv, 1, dtype=torch.double) - 0.5) * 2 * math.pi,
                        (torch.rand(Nv, 1, dtype=torch.double) - 0.5) * 16), dim=1)
    actionv = (torch.rand(Nv, 1, dtype=torch.double) - 0.5) * (ACTION_HIGH - ACTION_LOW)

    # 动力学模型训练函数
    def train(new_data, bootstrap=False):
        global dataset
        # 角度归一化
        new_data[:, 0] = angle_normalize(new_data[:, 0])
        if not torch.is_tensor(new_data):
            new_data = torch.from_numpy(new_data)
        # 限制动作范围
        new_data[:, -1] = torch.clamp(new_data[:, -1], ACTION_LOW, ACTION_HIGH)
        # 拼接数据集
        if dataset is None:
            dataset = new_data
        else:
            dataset = torch.cat((dataset, new_data), dim=0)

        # 构建训练数据（状态+动作 → 状态残差）
        XU = dataset.detach()
        dtheta = angular_diff_batch(XU[1:, 0], XU[:-1, 0])
        dtheta_dt = XU[1:, 1] - XU[:-1, 1]
        Y = torch.cat((dtheta.view(-1, 1), dtheta_dt.view(-1, 1)), dim=1)  # x' - x residual
        XU = XU[:-1]  # 匹配Y的维度

        # 解冻网络参数
        for param in network.parameters():
            param.requires_grad = True

        # 训练神经网络
        optimizer = torch.optim.Adam(network.parameters())
        if bootstrap:
            for epoch in range(TRAIN_EPOCH):
                optimizer.zero_grad()
                # MSE损失
                Yhat = network(XU)
                loss = (Y - Yhat).norm(2, dim=1) ** 2
                loss.mean().backward()
                optimizer.step()
                logger.debug("ds %d epoch %d loss %f", dataset.shape[0], epoch, loss.mean().item())
        else:
            for epoch in range(FINE_TUNE_EPOCH):
                optimizer.zero_grad()
                # MSE损失
                Yhat = network(XU)
                loss = (Y - Yhat).norm(2, dim=1) ** 2
                loss.mean().backward()
                optimizer.step()
                logger.debug("ds %d epoch %d loss %f", dataset.shape[0], epoch, loss.mean().item())
        # 冻结网络参数
        for param in network.parameters():
            param.requires_grad = False

        # 验证网络与真实动力学的误差
        yt = true_dynamics(statev, actionv)
        yp = dynamics(statev, actionv)
        dtheta = angular_diff_batch(yp[:, 0], yt[:, 0])
        dtheta_dt = yp[:, 1] - yt[:, 1]
        E = torch.cat((dtheta.view(-1, 1), dtheta_dt.view(-1, 1)), dim=1).norm(dim=1)
        logger.info("Error with true dynamics theta %f theta_dt %f norm %f", dtheta.abs().mean(),
                    dtheta_dt.abs().mean(), E.mean())
        logger.debug("Start next collection sequence")

    # MPC控制器参数
    u_init = None
    render = True
    # retrain_after_iter = 50
    retrain_after_iter = 200
    retrain_dynamics = train
    # run_iter = 500
    run_iter = 1000

    # 创建环境（适配Gym 1.26.1）
    downward_start = True
    env = gym.make(ENV_NAME, render_mode="rgb_array")  # 显式指定渲染模式
    # 重置环境并设置初始状态
    obs = env.reset()
    if downward_start:
        env.unwrapped.state = [np.pi, 1.0]  # 通过unwrapped访问原始状态

    # 随机动作预训练（bootstrap）
    if BOOT_STRAP_ITER:
        logger.info("bootstrapping with random action for %d actions", BOOT_STRAP_ITER)
        new_data = np.zeros((BOOT_STRAP_ITER, nx + nu))
        for i in range(BOOT_STRAP_ITER):
            pre_action_state = env.unwrapped.state.copy()  # 修复：从unwrapped获取状态
            action = np.random.uniform(low=ACTION_LOW, high=ACTION_HIGH)
            # 适配step返回值（5元组）
            # _, _, terminated, truncated, _ = env.step([action])
            _, _, terminated, truncated = env.step([action])
            new_data[i, :nx] = pre_action_state
            new_data[i, nx:] = action
            # 若episode结束则重置
            if terminated or truncated:
                env.reset()
                env.unwrapped.state = [np.pi, 1.0]
            print("bootstrapping step %d, action %.4f" % (i, action))

        train(new_data, bootstrap=True)  # 训练动力学模型
        logger.info("bootstrapping finished")

    # 替换Monitor为RecordVideo（核心修改）
    env = RecordVideo(
        env,
        video_folder='./ ',
        episode_trigger=lambda x: True,  # 所有episode录屏
        name_prefix='pendulum_approx_mpc'
    )
    # 重新重置环境（应用录屏包装器后）
    env.reset()
    if downward_start:
        env.unwrapped.state = [np.pi, 1.0]

    # 构建二次型代价函数
    goal_weights = torch.tensor((1., 0.1), dtype=dtype)  # nx
    goal_state = torch.tensor((0., 0.), dtype=dtype)  # nx
    ctrl_penalty = 0.001
    q = torch.cat((
        goal_weights,
        ctrl_penalty * torch.ones(nu, dtype=dtype)
    ))  # nx + nu
    px = -torch.sqrt(goal_weights) * goal_state
    p = torch.cat((px, torch.zeros(nu, dtype=dtype)))
    Q = torch.diag(q).repeat(TIMESTEPS, N_BATCH, 1, 1)  # T x B x nx+nu x nx+nu
    p = p.repeat(TIMESTEPS, N_BATCH, 1)
    cost = mpc.QuadCost(Q, p)  # 代价函数

    # 运行MPC控制器
    collected_dataset = torch.zeros((retrain_after_iter, nx + nu), dtype=dtype)
    total_reward = 0
    for i in range(run_iter):
        # 获取当前状态（适配Gym 1.26.1）
        state = env.unwrapped.state.copy()
        state = torch.tensor(state, dtype=dtype).view(1, -1)
        command_start = time.perf_counter()
        
        # 创建MPC控制器
        ctrl = mpc.MPC(nx, nu, TIMESTEPS, u_lower=ACTION_LOW, u_upper=ACTION_HIGH, lqr_iter=LQR_ITER,
                       exit_unconverged=False, eps=1e-2,
                       n_batch=N_BATCH, backprop=False, verbose=0, u_init=u_init,
                       grad_method=mpc.GradMethods.AUTO_DIFF)

        # 计算最优动作
        nominal_states, nominal_actions, nominal_objs = ctrl(state, cost, dynamics)
        action = nominal_actions[0]  # 执行第一个动作
        u_init = torch.cat((nominal_actions[1:], torch.zeros(1, N_BATCH, nu, dtype=dtype)), dim=0)

        # 记录耗时
        elapsed = time.perf_counter() - command_start
        
        # 执行动作（适配Gym 1.26.1的step返回值）
        action_np = action.detach().numpy().flatten()  # 展平动作避免维度错误
        s, r, terminated, truncated = env.step(action_np)
        total_reward += r
        logger.debug("total step: %d action taken: %.4f cost received: %.4f time taken: %.5fs", i, action, -r, elapsed)
        
        if render:
            env.render()

        # 收集数据并定期重训练动力学模型
        di = i % retrain_after_iter
        if di == 0 and i > 0:
            retrain_dynamics(collected_dataset)
        collected_dataset[di, :nx] = torch.tensor(state).detach().clone()
        collected_dataset[di, nx:] = action

        # 若episode结束则重置环境
        if terminated or truncated:
            env.reset()
            env.unwrapped.state = [np.pi, 1.0]

    # 输出总奖励并关闭环境
    logger.info("Total reward %f", total_reward)
    env.close()