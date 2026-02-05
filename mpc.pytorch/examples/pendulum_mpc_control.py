import logging
import math
import time
import numpy as np
import torch
import gym
from gym.wrappers.record_video import RecordVideo
from mpc import mpc

# 配置日志
logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.DEBUG,
                    format='[%(levelname)s %(asctime)s %(pathname)s:%(lineno)d] %(message)s',
                    datefmt='%m-%d %H:%M:%S')

# 通用函数定义
def angle_normalize(x):
    return (((x + math.pi) % (2 * math.pi)) - math.pi)

def angular_diff_batch(a, b):
    """Angle difference from b to a (a - b) assumes the angles are not different by more than 2pi"""
    d = a - b
    d[d > math.pi] -= 2 * math.pi
    d[d < -math.pi] += 2 * math.pi
    return d

# 超参数配置
ENV_NAME = "Pendulum-v1"
TIMESTEPS = 10  # MPC预测步长
N_BATCH = 1
# LQR_ITER = 200  # LQR迭代次数
LQR_ITER = 400  # LQR迭代次数（与训练脚本一致）
ACTION_LOW = -2.0
ACTION_HIGH = 2.0
dtype = torch.double
nx = 2  # 状态维度
nu = 1  # 动作维度
H_UNITS = 32 # 与训练脚本一致

# 加载路径
MODEL_SAVE_PATH = "./pendulum_dynamics_model.pt"

# MPC控制参数
retrain_after_iter = 200  # 原脚本的重训练间隔（仅保留逻辑，无实际训练）
run_iter = 1000  # MPC运行总步数
render = True
downward_start = True  # 初始状态为向下

# 定义动力学神经网络（与训练脚本一致）
def build_dynamics_network(h_units=32):
    network = torch.nn.Sequential(
        torch.nn.Linear(nx + nu, h_units),
        torch.nn.Tanh(),
        torch.nn.Linear(h_units, h_units),
        torch.nn.Tanh(),
        torch.nn.Linear(h_units, h_units),
        torch.nn.Tanh(),
        torch.nn.Linear(h_units, h_units),
        torch.nn.Tanh(),
        torch.nn.Linear(h_units, nx)
    ).double()
    return network

# 加载动力学模型
class PendulumDynamics(torch.nn.Module):
    def __init__(self, network):
        super().__init__()
        self.network = network

    def forward(self, state, perturbed_action):
        u = torch.clamp(perturbed_action, ACTION_LOW, ACTION_HIGH)
        if state.dim() == 1 or u.dim() == 1:
            state = state.view(1, -1)
            u = u.view(1, -1)
        if u.shape[1] > 1:
            u = u[:, 0].view(-1, 1)
        xu = torch.cat((state, u), dim=1)
        state_residual = self.network(xu)
        next_state = state + state_residual
        next_state[:, 0] = angle_normalize(next_state[:, 0])
        return next_state

# 真实动力学模型（用于验证，手工设计）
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

# 仿真器动力学（用于验证）
def simulator_dynamics(env, state, action):
    env.unwrapped.state = state.detach().numpy().flatten()
    action_np = action.detach().numpy().flatten()
    obs, _, _, _ = env.step(action_np)
    th = np.arctan2(obs[1], obs[0])
    thdot = obs[2]
    next_state = torch.tensor([[th, thdot]], dtype=dtype)
    return next_state

# 加载预训练的动力学模型
def load_dynamics_model():
    # 构建网络结构
    network = build_dynamics_network(H_UNITS)
    # 加载模型参数
    dynamics_model = PendulumDynamics(network)
    dynamics_model.load_state_dict(torch.load(MODEL_SAVE_PATH))
    # 冻结参数
    for param in dynamics_model.parameters():
        param.requires_grad = False
    logger.info("成功加载动力学模型: %s", MODEL_SAVE_PATH)
    return dynamics_model

def main():
    # 加载动力学模型
    dynamics = load_dynamics_model()

    # 创建环境
    env = gym.make(ENV_NAME, render_mode="rgb_array")
    # 录屏包装器
    env = RecordVideo(
        env,
        video_folder='./',
        episode_trigger=lambda x: True,
        name_prefix='pendulum_approx_mpc'
    )
    # 重置环境并设置初始状态
    env.reset()
    if downward_start:
        env.unwrapped.state = [np.pi, 1.0]

    # 构建MPC代价函数
    # goal_weights = torch.tensor((1., 0.1), dtype=dtype)
    goal_weights = torch.tensor((1., 0.1), dtype=dtype)
    goal_state = torch.tensor((0., 0.), dtype=dtype)
    ctrl_penalty = 0.001
    q = torch.cat((goal_weights, ctrl_penalty * torch.ones(nu, dtype=dtype)))
    px = -torch.sqrt(goal_weights) * goal_state
    p = torch.cat((px, torch.zeros(nu, dtype=dtype)))
    Q = torch.diag(q).repeat(TIMESTEPS, N_BATCH, 1, 1)
    p = p.repeat(TIMESTEPS, N_BATCH, 1)
    cost = mpc.QuadCost(Q, p)

    # MPC控制器初始化
    u_init = None
    collected_dataset = torch.zeros((retrain_after_iter, nx + nu), dtype=dtype)
    total_reward = 0

    # 运行MPC
    logger.info("开始执行MPC控制（共%d步）...", run_iter)
    for i in range(run_iter):
        # 获取当前状态
        state = env.unwrapped.state.copy()
        state = torch.tensor(state, dtype=dtype).view(1, -1)
        command_start = time.perf_counter()

        # 创建MPC控制器
        ctrl = mpc.MPC(nx, nu, TIMESTEPS, 
                       u_lower=ACTION_LOW, u_upper=ACTION_HIGH, 
                       lqr_iter=LQR_ITER, exit_unconverged=False, 
                       eps=1e-2, n_batch=N_BATCH, backprop=False, 
                       verbose=0, u_init=u_init,
                       grad_method=mpc.GradMethods.AUTO_DIFF)
        # ctrl = mpc.MPC(nx, nu, TIMESTEPS, 
        #         u_lower=ACTION_LOW, u_upper=ACTION_HIGH, 
        #         lqr_iter=LQR_ITER, exit_unconverged=False, 
        #         eps=1e-2, n_batch=N_BATCH, backprop=False, 
        #         verbose=0, u_init=u_init,
        #         grad_method=mpc.GradMethods.FINITE_DIFF)

        # 计算最优动作
        nominal_states, nominal_actions, nominal_objs = ctrl(state, cost, dynamics)
        action = nominal_actions[0]
        u_init = torch.cat((nominal_actions[1:], torch.zeros(1, N_BATCH, nu, dtype=dtype)), dim=0)

        # 执行动作
        action_np = action.detach().numpy().flatten()
        s, r, terminated, truncated = env.step(action_np)
        total_reward += r

        # 记录耗时
        elapsed = time.perf_counter() - command_start
        logger.debug("Step %d | Action: %.4f | Reward: %.4f | Time: %.5fs", 
                     i, action.item(), -r, elapsed)

        # 渲染
        if render:
            env.render()

        # 收集数据（原脚本的重训练逻辑，仅保留数据收集）
        di = i % retrain_after_iter
        # collected_dataset[di, :nx] = torch.tensor(state).detach().clone()
        collected_dataset[di, :nx] = state.detach().clone()
        collected_dataset[di, nx:] = action

        # 重置环境
        if terminated or truncated:
            env.reset()
            env.unwrapped.state = [np.pi, 1.0]

    # 最终验证动力学模型（可选）
    logger.info("=== MPC结束后验证动力学模型 ===")
    Nv = 100
    statev = torch.cat(((torch.rand(Nv, 1, dtype=dtype) - 0.5) * 2 * math.pi,
                        (torch.rand(Nv, 1, dtype=dtype) - 0.5) * 16), dim=1)
    actionv = (torch.rand(Nv, 1, dtype=dtype) - 0.5) * (ACTION_HIGH - ACTION_LOW)
    
    # 对比手工模型
    y_true = true_dynamics(statev, actionv)
    y_pred = dynamics(statev, actionv)
    dtheta_true = angular_diff_batch(y_pred[:, 0], y_true[:, 0])
    dtheta_dt_true = y_pred[:, 1] - y_true[:, 1]
    
    # 对比仿真器
    y_sim_list = []
    for j in range(Nv):
        y_sim = simulator_dynamics(env, statev[j:j+1], actionv[j:j+1])
        y_sim_list.append(y_sim)
    y_sim = torch.cat(y_sim_list, dim=0)
    dtheta_sim = angular_diff_batch(y_pred[:, 0], y_sim[:, 0])
    dtheta_dt_sim = y_pred[:, 1] - y_sim[:, 1]

    logger.info("对比手工设计模型 - 角度误差: %.4f, 角速度误差: %.4f",
                dtheta_true.abs().mean(), dtheta_dt_true.abs().mean())
    logger.info("对比仿真器模型 - 角度误差: %.4f, 角速度误差: %.4f",
                dtheta_sim.abs().mean(), dtheta_dt_sim.abs().mean())

    # 输出总奖励
    logger.info("MPC执行完成 | 总奖励: %.4f", total_reward)

    # 关闭环境
    env.close()

if __name__ == "__main__":
    main()