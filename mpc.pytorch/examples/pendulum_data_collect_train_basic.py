import logging
import math
import numpy as np
import torch
import gym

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
ACTION_LOW = -2.0
ACTION_HIGH = 2.0
dtype = torch.double
H_UNITS = 32
TRAIN_EPOCH = 1000
FINE_TUNE_EPOCH = 100
BOOT_STRAP_ITER = 40000  # 随机动作收集步数
nx = 2  # 状态维度（角度、角速度）
nu = 1  # 动作维度

# 保存/加载路径
DATA_SAVE_PATH = "./pendulum_bootstrap_data.pt"
MODEL_SAVE_PATH = "./pendulum_dynamics_model.pt"

# 定义动力学神经网络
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

# 基于神经网络的近似动力学模型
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

# 真实动力学模型（手工设计）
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

# 仿真器动力学（调用Gym环境）
def simulator_dynamics(env, state, action):
    # 临时设置环境状态并执行step获取仿真结果
    env.unwrapped.state = state.detach().numpy().flatten()
    action_np = action.detach().numpy().flatten()
    obs, _, _, _ = env.step(action_np)
    # 从obs解析状态（Pendulum-v1的obs是[cos(th), sin(th), thdot]）
    th = np.arctan2(obs[1], obs[0])
    thdot = obs[2]
    next_state = torch.tensor([[th, thdot]], dtype=dtype)
    return next_state

# 动力学模型训练函数
def train_dynamics(dataset, bootstrap=True):
    # 构建训练数据（状态+动作 → 状态残差）
    XU = dataset.detach()
    dtheta = angular_diff_batch(XU[1:, 0], XU[:-1, 0])
    dtheta_dt = XU[1:, 1] - XU[:-1, 1]
    Y = torch.cat((dtheta.view(-1, 1), dtheta_dt.view(-1, 1)), dim=1)  # x' - x residual
    XU = XU[:-1]  # 匹配Y的维度

    # 初始化网络
    network = build_dynamics_network(H_UNITS)
    optimizer = torch.optim.Adam(network.parameters())

    # 训练循环
    epochs = TRAIN_EPOCH if bootstrap else FINE_TUNE_EPOCH
    for epoch in range(epochs):
        optimizer.zero_grad()
        Yhat = network(XU)
        loss = (Y - Yhat).norm(2, dim=1) ** 2
        loss.mean().backward()
        optimizer.step()
        if epoch % 10 == 0:
            logger.debug("Epoch %d loss %f", epoch, loss.mean().item())

    # 冻结参数
    for param in network.parameters():
        param.requires_grad = False

    # 构建动力学模型
    dynamics_model = PendulumDynamics(network)
    return dynamics_model

# 验证动力学模型（对比手工模型+仿真器）
def validate_dynamics(model, env):
    Nv = 1000  # 验证集大小
    statev = torch.cat(((torch.rand(Nv, 1, dtype=dtype) - 0.5) * 2 * math.pi,
                        (torch.rand(Nv, 1, dtype=dtype) - 0.5) * 16), dim=1)
    actionv = (torch.rand(Nv, 1, dtype=dtype) - 0.5) * (ACTION_HIGH - ACTION_LOW)

    env.reset()
    # env.unwrapped.state = [np.pi, 1.0]  # 设置初始状态为向下摆动

    # 1. 对比手工设计的真实动力学
    y_true = true_dynamics(statev, actionv)
    y_pred = model(statev, actionv)
    dtheta_true = angular_diff_batch(y_pred[:, 0], y_true[:, 0])
    dtheta_dt_true = y_pred[:, 1] - y_true[:, 1]
    E_true = torch.cat((dtheta_true.view(-1, 1), dtheta_dt_true.view(-1, 1)), dim=1).norm(dim=1)

    # 2. 对比仿真器动力学
    y_sim_list = []
    for i in range(Nv):
        s = statev[i:i+1]
        a = actionv[i:i+1]
        y_sim = simulator_dynamics(env, s, a)
        y_sim_list.append(y_sim)
    y_sim = torch.cat(y_sim_list, dim=0)
    dtheta_sim = angular_diff_batch(y_pred[:, 0], y_sim[:, 0])
    dtheta_dt_sim = y_pred[:, 1] - y_sim[:, 1]
    E_sim = torch.cat((dtheta_sim.view(-1, 1), dtheta_dt_sim.view(-1, 1)), dim=1).norm(dim=1)

    # 打印验证结果
    logger.info("=== 动力学模型验证结果 ===")
    logger.info("对比手工设计模型 - 角度误差: %.4f, 角速度误差: %.4f, 整体误差: %.4f",
                dtheta_true.abs().mean(), dtheta_dt_true.abs().mean(), E_true.mean())
    logger.info("对比仿真器模型 - 角度误差: %.4f, 角速度误差: %.4f, 整体误差: %.4f",
                dtheta_sim.abs().mean(), dtheta_dt_sim.abs().mean(), E_sim.mean())

# 收集随机动作数据
def collect_bootstrap_data(env):
    logger.info("开始收集随机动作数据（共%d步）...", BOOT_STRAP_ITER)
    new_data = np.zeros((BOOT_STRAP_ITER, nx + nu))
    # 初始化环境为向下状态
    env.reset()
    env.unwrapped.state = [np.pi, 1.0]

    for i in range(BOOT_STRAP_ITER):
        pre_action_state = env.unwrapped.state.copy()
        action = np.random.uniform(low=ACTION_LOW, high=ACTION_HIGH)
        # 执行动作
        _, _, terminated, truncated = env.step([action])
        # 记录状态和动作
        new_data[i, :nx] = pre_action_state
        new_data[i, nx:] = action
        # 重置环境（如果episode结束）
        if terminated or truncated:
            env.reset()
            env.unwrapped.state = [np.pi, 1.0]
        if i % 1000 == 0:
            logger.debug("收集进度: %d/%d", i, BOOT_STRAP_ITER)

    # 转换为tensor并归一化角度
    new_data = torch.from_numpy(new_data)
    new_data[:, 0] = angle_normalize(new_data[:, 0])
    return new_data

def main():
    # 创建环境
    env = gym.make(ENV_NAME, render_mode="rgb_array")

    # 加载/收集数据
    try:
        dataset = torch.load(DATA_SAVE_PATH)
        logger.info("从本地加载bootstrap数据: %s", DATA_SAVE_PATH)
    except FileNotFoundError:
        dataset = collect_bootstrap_data(env)
        torch.save(dataset, DATA_SAVE_PATH)
        logger.info("保存bootstrap数据到: %s", DATA_SAVE_PATH)

    # 训练动力学模型
    logger.info("开始训练动力学模型...")
    dynamics_model = train_dynamics(dataset, bootstrap=True)

    # 保存模型
    torch.save(dynamics_model.state_dict(), MODEL_SAVE_PATH)
    logger.info("保存动力学模型到: %s", MODEL_SAVE_PATH)

    # 验证模型
    validate_dynamics(dynamics_model, env)

    # 关闭环境
    env.close()

if __name__ == "__main__":
    main()