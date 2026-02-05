import logging
import math
import numpy as np
import torch
import gym
from torch.optim.lr_scheduler import StepLR  # 导入学习率调度器

# 配置日志
logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.DEBUG,
                    format='[%(levelname)s %(asctime)s %(pathname)s:%(lineno)d] %(message)s',
                    datefmt='%m-%d %H:%M:%S')

# ===================== 核心优化：设备配置 =====================
# 自动检测GPU，优先使用CUDA
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
logger.info(f"使用设备: {DEVICE}")
if torch.cuda.is_available():
    logger.info(f"GPU名称: {torch.cuda.get_device_name(0)}")

# 通用函数定义
def angle_normalize(x):
    return (((x + math.pi) % (2 * math.pi)) - math.pi)

def angular_diff_batch(a, b):
    """Angle difference from b to a (a - b) assumes the angles are not different by more than 2pi"""
    d = a - b
    d[d > math.pi] -= 2 * math.pi
    d[d < -math.pi] += 2 * math.pi
    return d

# ===================== 超参数优化：新增批量训练/学习率衰减配置 =====================
ENV_NAME = "Pendulum-v1"
ACTION_LOW = -2.0
ACTION_HIGH = 2.0
dtype = torch.double
H_UNITS = 32
TRAIN_EPOCH = 2000
FINE_TUNE_EPOCH = 100
BOOT_STRAP_ITER = 40000  # 随机动作收集步数
nx = 2  # 状态维度（角度、角速度）
nu = 1  # 动作维度

# 批量训练参数（新增）
BATCH_SIZE = 1024*64  # 降低batch size，避免GPU显存溢出（65536太大，普通GPU扛不住）
SHUFFLE_DATA = True  # 训练时打乱数据

# 学习率衰减参数（新增）
INIT_LR = 1e-3  # 初始学习率
LR_STEP_SIZE = 500  # 每500个epoch衰减一次
LR_GAMMA = 0.5  # 衰减系数（每次乘以0.5）

# 保存/加载路径
DATA_SAVE_PATH = "./pendulum_bootstrap_data.pt"
MODEL_SAVE_PATH = "./pendulum_dynamics_model.pt"

# 定义动力学神经网络（适配GPU）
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
    ).double().to(DEVICE)  # 核心优化：将网络移到指定设备（GPU/CPU）
    return network

# 基于神经网络的近似动力学模型（适配GPU）
class PendulumDynamics(torch.nn.Module):
    def __init__(self, network):
        super().__init__()
        self.network = network

    def forward(self, state, perturbed_action):
        # 核心优化：将输入移到GPU
        state = state.to(DEVICE)
        perturbed_action = perturbed_action.to(DEVICE)
        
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

# 真实动力学模型（手工设计，适配GPU）
def true_dynamics(state, action):
    state = state.to(DEVICE)
    action = action.to(DEVICE)
    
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

# 仿真器动力学（调用Gym环境，验证时使用CPU）
def simulator_dynamics(env, state, action):
    # 仿真器只能在CPU运行，需临时转回CPU
    state_cpu = state.detach().cpu().numpy().flatten()
    action_cpu = action.detach().cpu().numpy().flatten()
    
    env.unwrapped.state = state_cpu
    obs, _, _, _ = env.step(action_cpu)
    th = np.arctan2(obs[1], obs[0])
    thdot = obs[2]
    next_state = torch.tensor([[th, thdot]], dtype=dtype).to(DEVICE)  # 转回GPU
    return next_state

# ===================== 核心优化：批量训练+学习率衰减+GPU加速 =====================
def train_dynamics(dataset, bootstrap=True):
    # 1. 数据预处理（先在CPU处理，再分batch移到GPU，避免pin_memory报错）
    XU = dataset.detach().cpu()  # 数据先留在CPU
    dtheta = angular_diff_batch(XU[1:, 0], XU[:-1, 0])
    dtheta_dt = XU[1:, 1] - XU[:-1, 1]
    Y = torch.cat((dtheta.view(-1, 1), dtheta_dt.view(-1, 1)), dim=1)  # x' - x residual
    XU = XU[:-1]  # 匹配Y的维度

    # 2. 创建数据加载器（批量训练核心）
    dataset_tensor = torch.utils.data.TensorDataset(XU, Y)
    data_loader = torch.utils.data.DataLoader(
        dataset_tensor,
        batch_size=BATCH_SIZE,
        shuffle=SHUFFLE_DATA,
        pin_memory=True if torch.cuda.is_available() else False,  # 仅CPU张量pin_memory，GPU张量会自动处理
        num_workers=32
    )

    # 3. 初始化网络和优化器
    network = build_dynamics_network(H_UNITS)
    optimizer = torch.optim.Adam(network.parameters(), lr=INIT_LR)  # 初始学习率
    
    # 4. 学习率衰减调度器（新增）
    scheduler = StepLR(optimizer, step_size=LR_STEP_SIZE, gamma=LR_GAMMA)

    # 5. 训练循环（批量训练）
    epochs = TRAIN_EPOCH if bootstrap else FINE_TUNE_EPOCH
    logger.info(f"开始训练 | 总epoch: {epochs} | 批量大小: {BATCH_SIZE} | 初始学习率: {INIT_LR}")
    
    for epoch in range(epochs):
        total_loss = 0.0
        batch_count = 0
        
        # 按batch迭代训练（每个batch单独移到GPU）
        for batch_XU, batch_Y in data_loader:
            # 每个batch单独移到GPU（核心修复：避免整份数据提前移GPU导致pin_memory报错）
            batch_XU = batch_XU.to(DEVICE)
            batch_Y = batch_Y.to(DEVICE)
            
            optimizer.zero_grad()
            Yhat = network(batch_XU)
            loss = (batch_Y - Yhat).norm(2, dim=1) ** 2
            loss.mean().backward()
            optimizer.step()
            
            total_loss += loss.mean().item()
            batch_count += 1
        
        # 学习率衰减（每个epoch结束后更新）
        scheduler.step()
        
        # 每100个epoch打印日志（包含当前学习率）
        if epoch % 10 == 0:
            avg_loss = total_loss / batch_count
            current_lr = optimizer.param_groups[0]['lr']
            logger.debug(f"Epoch {epoch} | Loss: {avg_loss:.6f} | 当前学习率: {current_lr:.6f}")

    # 冻结参数
    for param in network.parameters():
        param.requires_grad = False

    # 构建动力学模型
    dynamics_model = PendulumDynamics(network)
    return dynamics_model

# 验证动力学模型（对比手工模型+仿真器，适配GPU）
def validate_dynamics(model, env):
    Nv = 1000  # 验证集大小
    # 验证数据生成在CPU，再移到GPU（避免显存占用过高）
    statev = torch.cat(((torch.rand(Nv, 1, dtype=dtype) - 0.5) * 2 * math.pi,
                        (torch.rand(Nv, 1, dtype=dtype) - 0.5) * 16), dim=1).to(DEVICE)
    # actionv = (torch.rand(Nv, 1, dtype=dtype) - 0.5) * (ACTION_HIGH - ACTION_LOW).to(DEVICE)
    actionv = (torch.rand(Nv, 1, dtype=dtype) - 0.5) * (ACTION_HIGH - ACTION_LOW)

    # 1. 对比手工设计的真实动力学
    y_true = true_dynamics(statev, actionv)
    y_pred = model(statev, actionv)
    dtheta_true = angular_diff_batch(y_pred[:, 0], y_true[:, 0])
    dtheta_dt_true = y_pred[:, 1] - y_true[:, 1]
    E_true = torch.cat((dtheta_true.view(-1, 1), dtheta_dt_true.view(-1, 1)), dim=1).norm(dim=1)

    # 2. 对比仿真器动力学（需逐样本执行，仿真器不支持批量）
    y_sim_list = []
    for i in range(Nv):
        s = statev[i:i+1]
        a = actionv[i:i+1]
        y_sim = simulator_dynamics(env, s, a)
        y_sim_list.append(y_sim)
    y_sim = torch.cat(y_sim_list, dim=0).to(DEVICE)
    dtheta_sim = angular_diff_batch(y_pred[:, 0], y_sim[:, 0])
    dtheta_dt_sim = y_pred[:, 1] - y_sim[:, 1]
    E_sim = torch.cat((dtheta_sim.view(-1, 1), dtheta_dt_sim.view(-1, 1)), dim=1).norm(dim=1)

    # 打印验证结果（转回CPU计算均值，避免GPU tensor打印问题）
    logger.info("=== 动力学模型验证结果 ===")
    logger.info("对比手工设计模型 - 角度误差: %.4f, 角速度误差: %.4f, 整体误差: %.4f",
                dtheta_true.abs().mean().cpu().item(), 
                dtheta_dt_true.abs().mean().cpu().item(), 
                E_true.mean().cpu().item())
    logger.info("对比仿真器模型 - 角度误差: %.4f, 角速度误差: %.4f, 整体误差: %.4f",
                dtheta_sim.abs().mean().cpu().item(), 
                dtheta_dt_sim.abs().mean().cpu().item(), 
                E_sim.mean().cpu().item())

# 收集随机动作数据（逻辑不变，数据保存为CPU tensor，加载时再移到GPU）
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

    # 转换为tensor并归一化角度（保存为CPU tensor，兼容不同设备）
    new_data = torch.from_numpy(new_data).double()
    new_data[:, 0] = angle_normalize(new_data[:, 0])
    return new_data

def main():
    # 创建环境
    env = gym.make(ENV_NAME, render_mode="rgb_array")

    # 加载/收集数据
    try:
        dataset = torch.load(DATA_SAVE_PATH)
        logger.info(f"从本地加载bootstrap数据: {DATA_SAVE_PATH} | 数据量: {dataset.shape[0]}")
    except FileNotFoundError:
        dataset = collect_bootstrap_data(env)
        torch.save(dataset, DATA_SAVE_PATH)
        logger.info(f"保存bootstrap数据到: {DATA_SAVE_PATH} | 数据量: {dataset.shape[0]}")

    # 训练动力学模型
    logger.info("开始训练动力学模型（设备: %s）...", DEVICE)
    dynamics_model = train_dynamics(dataset, bootstrap=True)

    # 保存模型（先转回CPU，避免设备不兼容）
    dynamics_model.cpu()
    torch.save(dynamics_model.state_dict(), MODEL_SAVE_PATH)
    logger.info("保存动力学模型到: %s", MODEL_SAVE_PATH)

    # 验证模型（验证前将模型转回原设备）
    dynamics_model.to(DEVICE)
    validate_dynamics(dynamics_model, env)

    # 关闭环境
    env.close()

if __name__ == "__main__":
    main()