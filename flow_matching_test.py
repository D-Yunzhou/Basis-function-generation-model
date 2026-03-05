import numpy as np

import torch
import torch.nn as nn


# 时间嵌入模块
class TimeEmbedding(nn.Module):
    """
        时间嵌入模块，生成一个高维的时间嵌入向量
        输出是一个 平滑、非线性的时间特征向量，让网络能 "感知" 时间的连续性
    """
    def __init__(self, dim):
        # dim: 时间编码的目标维度
        super().__init__()
        self.dim = dim
        self.net = nn.Sequential(
            nn.Linear(dim, dim*2),
            nn.SiLU(),
            nn.Linear(dim*2, dim)
        )
    def forward(self, t):
        # t: (batch,1) in [0,1]
        # simple sinusoidal embedding
        freqs = torch.arange(self.dim, device=t.device).float()
        # 对输入时间 t 进行一组不同频率的 正弦变换，类似 Transformer 的 positional encoding
        emb = torch.sin((t*100.0).unsqueeze(-1) * (freqs+1.0))
        emb = emb.view(t.shape[0], -1)
        return self.net(emb)  # 输出形状为 (batch, dim)



# ------------------------------
# Flow Matching 模型定义（简单 MLP）
class VelocityNet(nn.Module):
    """
    整个神经网络负责 预测在每个时刻的速度向量
    """
    def __init__(self, dim_c, cond_dim=4, t_dim=32, hidden=512):
        """
        :param dim_c: 输入样本系数向量的维度
        :param cond_dim: 条件向量的维度
        :param t_dim: 时间编码的维度
        :param hidden: 隐藏层的维度
        """
        super().__init__()
        self.time_emb = TimeEmbedding(t_dim)  # (B, t_dim)
        self.cond_mlp = nn.Sequential(     # (B, cond_dim)
            nn.Linear(cond_dim, 128),
            nn.SiLU(),
            nn.Linear(128, 64)
        )
        self.net = nn.Sequential(
            nn.Linear(dim_c + t_dim + 64, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim_c)
        )
    def forward(self, c, t, cond):
        # c: (B, dim_c), t: (B,1), cond: (B, cond_dim)
        t_embd = self.time_emb(t)
        cond_embd = self.cond_mlp(cond)
        x = torch.cat([c, t_embd, cond_embd], dim=-1)
        return self.net(x)  # # 输出速度向量v_t (B, dim_c)



# 采样生成函数：从先验积分到样本（支持 Euler 和 RK-4 积分 or 'dopri5'.）
def sample_from_flow(model, cond, n_samples=10, n_steps=100, prior_scale=1.0, mu_scale=0.5,
                     integrator='euler', DEVICE='cpu', prior_mu=None):
    """
    使用指定的积分器从流模型中采样。
    参数:
    - model: 流模型。
    - cond: 条件向量。
    - n_samples: 要生成的样本数量，默认10。
    - n_steps: 积分步数，默认100。
    - prior_scale: 先验噪声尺度，默认1.0。
    - integrator: 积分方法，可选'euler'或'rk4'或'or 'dopri5', 默认'euler'。
    - DEVICE: 设备，默认'cpu'。

    返回:
    - np.array: 生成的样本数组，形状为 (n_samples, dim)。
    """
    model.eval()
    dim = model.net[-1].out_features
    samples = []
    cond_t = torch.tensor(cond, dtype=torch.float32, device=DEVICE).unsqueeze(0).repeat(n_samples, 1)

    if integrator not in ['euler', 'rk4', 'dopri5']:
        raise ValueError("Integrator must be 'euler', 'rk4' or 'dopri5'.")

    with torch.no_grad():
        for i in range(n_samples):
            if prior_mu is not None:
                mu = prior_mu.clone().detach().to(dtype=torch.float32, device=DEVICE).view(1, -1)
                c = mu*mu_scale + torch.randn((1, dim), device=DEVICE) * prior_scale
            else:
                c = torch.randn((1, dim), device=DEVICE) * prior_scale
            c_t = c
            t_grid = np.linspace(0.0, 1.0, n_steps)

            for j in range(n_steps - 1):
                t = torch.tensor([[t_grid[j]]], dtype=torch.float32, device=DEVICE)
                dt = t_grid[j + 1] - t_grid[j]

                if integrator == 'euler':
                    v = model(c_t, t, cond_t[i:i + 1])  # 预测速度场
                    c_t = c_t + v * dt
                else:
                    # 定义速度场函数
                    def f(t_val, c_val):
                        t_tensor = torch.tensor([[t_val]], dtype=torch.float32, device=DEVICE)
                        return model(c_val, t_tensor, cond_t[i:i + 1])

                    if integrator == 'rk4':
                        # RK-4 步骤
                        k1 = f(t_grid[j], c_t)
                        k2 = f(t_grid[j] + dt / 2, c_t + (dt / 2) * k1)
                        k3 = f(t_grid[j] + dt / 2, c_t + (dt / 2) * k2)
                        k4 = f(t_grid[j] + dt, c_t + dt * k3)
                        c_t = c_t + (dt / 6) * (k1 + 2 * k2 + 2 * k3 + k4)

                    elif integrator == 'dopri5':
                        # Dopri5 (Dormand-Prince 5th order) 
                        k1 = f(t_grid[j], c_t)
                        k2 = f(t_grid[j] + (1 / 5) * dt, c_t + (1 / 5) * dt * k1)
                        k3 = f(t_grid[j] + (3 / 10) * dt, c_t + (3 / 40) * dt * k1 + (9 / 40) * dt * k2)
                        k4 = f(t_grid[j] + (4 / 5) * dt,
                               c_t + (44 / 45) * dt * k1 + (-56 / 15) * dt * k2 + (32 / 9) * dt * k3)
                        k5 = f(t_grid[j] + (8 / 9) * dt,
                               c_t + (19372 / 6561) * dt * k1 + (-25360 / 2187) * dt * k2 + (64448 / 6561) * dt * k3 + (
                                           -212 / 729) * dt * k4)
                        k6 = f(t_grid[j] + dt,
                               c_t + (9017 / 3168) * dt * k1 + (-355 / 33) * dt * k2 + (46732 / 5247) * dt * k3 + (
                                           49 / 176) * dt * k4 + (-5103 / 18656) * dt * k5)
                        c_t = c_t + dt * (
                                    (35 / 384) * k1 + (500 / 1113) * k3 + (125 / 192) * k4 + (-2187 / 6784) * k5 + (
                                        11 / 84) * k6)

            samples.append(c_t.cpu().numpy().reshape(-1))

    return np.stack(samples, axis=0)





