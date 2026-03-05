import os
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

import pickle
from flow_matching_test import VelocityNet, sample_from_flow, TimeEmbedding
from basis_func_trans import CurveBasisTransformer, build_yearly_curves


# ------------------------------
# 配置区
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

DAYS = 365

# ------------------------------
# 辅助函数：数据处理（便于第一次运行和调试）
class CRPSLoss(torch.nn.Module):
    def __init__(self, n_samples=128):        # 128 个样本就够了，速度快
        super().__init__()
        self.n_samples = n_samples

    def forward(self, model, c0, c1, t, cond):
        """
        从当前 (c0, t) 出发，用模型预测的速度场采样多条轨迹，计算 CRPS
        """
        B = c0.shape[0]
        samples = []

        with torch.no_grad():  # 采样时不需要梯度，省显存
            for _ in range(self.n_samples):
                # 每次重新采样噪声，实现蒙特卡洛估计
                noise = torch.randn_like(c0) * 0.5
                ct_i = (1 - t) * c0 + t * c1
                v_i = model(ct_i, t, cond)
                # 一步 Euler 积分到 t=1（CFM 允许任意路径，这里最简单）
                pred_at_1 = c0 + v_i * (1 - t) + noise * (1 - t)
                samples.append(pred_at_1.unsqueeze(0))

        samples = torch.cat(samples, dim=0)           # [S, B, D]
        samples = samples.permute(1, 0, 2)             # [B, S, D]

        y_true = c1.unsqueeze(1)                       # [B, 1, D]

        # CRPS 计算
        mae_term = torch.abs(samples - y_true).mean(dim=1)           # [B, D]
        spread_term = torch.abs(samples.unsqueeze(2) - samples.unsqueeze(1)).mean(dim=[1,2,3]) / 2

        crps_per_batch = mae_term.mean(dim=1) - spread_term           # [B]
        return crps_per_batch.mean()

def fast_crps_loss(v_pred, c0, c1, t, prior_scale=1.2):
    """
    数学推导见：https://arxiv.org/abs/2303.15920 Appendix C
    """
    target = c1 - c0                                   # 真实速度
    sigma_t = prior_scale * (1 - t)                    # 残余噪声标准差（解析）
    sigma_t = torch.clamp(sigma_t, min=1e-6)
    
    z = (v_pred - target) / sigma_t
    phi = torch.exp(-0.5 * z**2) / math.sqrt(2 * math.pi)
    Phi = 0.5 * (1 + torch.erf(z / math.sqrt(2.0)))
    
    crps = sigma_t * (z * (2 * Phi - 1) + 2 * phi - 1/math.sqrt(math.pi))
    return crps.mean()

# 实例化
crps_loss_fn = CRPSLoss(n_samples=128).to(DEVICE)
# ================================================

# 导入数据
def load_aemet_csvs(conds=['precipitation', 'altitude','latitude','longitude' 'year'], df_path='data_train.csv'):
    """
        将csv数据转换成训练的样本，并生成条件
        conds: 要作为条件的字段列表
        return: y_batch, shape为(batch, T_dim)
                conds为条件, shape为(batch, conds_dim)
    """
    samples = pd.read_csv(df_path)
    samples = samples[['site', 'date', 'temp_avg'] + conds]
    # 确保 year 为整数类型
    if 'year' in conds:
        samples['year'] = pd.to_numeric(samples['year'], errors='coerce').astype('Int64').astype('int')
        samples, y_batch = build_yearly_curves(samples, strategies={cond: np.mean for cond in conds if cond != 'year'})
    print('数据量: ', samples.shape)
    print("曲线量: ", y_batch.shape)

    conds_cols = list( dict.fromkeys(list(conds) + ['year']) )  # 确保 year 在条件中
    
    # 检查第一行数据，判断列类型（是否为数组/列表）
    first_row = samples.iloc[0]
    has_list_columns = any(
        isinstance(first_row[col], (list, np.ndarray)) and not np.isscalar(first_row[col])
        for col in conds_cols if col in samples.columns
    )
    
    if not has_list_columns:
        # 所有列都是标量，直接使用向量化操作
        conds = samples[conds_cols].values
    else:
        # 包含列表/数组类型的列，使用向量化操作处理
        conds_parts = []
        for col in conds_cols:
            if col not in samples.columns:
                continue
            col_data = samples[col].values
            
            # 检查该列是否为列表/数组类型
            if isinstance(col_data[0], (list, np.ndarray)) and not np.isscalar(col_data[0]):
                # 列表/数组类型：展开为矩阵
                col_matrix = np.stack(col_data, axis=0)
                conds_parts.append(col_matrix)
            else:
                # 标量类型：转换为列向量
                conds_parts.append(col_data.reshape(-1, 1))
        
        # 水平拼接所有条件
        conds = np.hstack(conds_parts) if len(conds_parts) > 1 else conds_parts[0]

    print('条件 shape: ', conds.shape)
    return y_batch, conds


# ------------------------------
# Step 2: 将样本转换为系数矩阵（以及标准化）
class CoeffDataset(Dataset):
    def __init__(self, coeffs, conds=None, scaler=None):
        """
        :param coeffs: shape(sample_size, coeff_dim)
        :param conds: shape(sample_size, conds_dim)
        :param scaler: 标准化器
        """
        self.coeffs = coeffs.astype(np.float32)
        self.conds = conds.astype(np.float32) if conds is not None else None
        if scaler is None:
            self.scaler = StandardScaler().fit(self.coeffs)
        else:
            self.scaler = scaler
        self.coeffs_std = self.scaler.transform(self.coeffs)

    def __len__(self):
        return len(self.coeffs)

    def __getitem__(self, idx):
        if self.conds is not None:
            return self.coeffs_std[idx], self.conds[idx]
        else:
            return self.coeffs_std[idx], np.zeros(1, dtype=np.float32)


# ------------------------------
# Year -> mean vector network
class YearMuNet(nn.Module):
    def __init__(self, dim_out, t_dim=32, year_min=None, year_max=None):
        """
        该模块将年份转为时间编码，用于先验分布的均值
        :param dim_out: 输出维度
        :param t_dim: 时间维度
        :param year_min: 最小年份
        :param year_max: 最大年份
        """
        super().__init__()
        self.time_emb = TimeEmbedding(t_dim)
        self.output_layer = nn.Linear(t_dim, dim_out)
        self.register_buffer('year_min', torch.tensor(float(year_min) if year_min is not None else 0.0))
        self.register_buffer('year_max', torch.tensor(float(year_max) if year_max is not None else 1.0))

    def forward(self, years):
        # years: (B,) or (B,1), raw integer years
        if years.dim() == 2 and years.shape[1] == 1:
            years = years.squeeze(1)
        years = years.float()
        denom = (self.year_max - self.year_min).clamp(min=1e-3)
        t = ((years - self.year_min) / denom).clamp(0.0, 1.0).unsqueeze(1)  # (B,1) in [0,1]
        emb = self.time_emb(t)
        
        return self.output_layer(emb)


# ------------------------------
# Step 3: Training loop（Flow Matching discrete variant）
def train_flow_matching(model, dataloader, n_epochs=200, lr=1e-4, prior_scale=1.0, mu_scale=0.5,
                        mu_net=None, year_idx_in_cond=None, device=DEVICE):
    # 将模型和时间编码网络的参数合并
    params = list(model.parameters()) + (list(mu_net.parameters()) if mu_net is not None else []) 
    optimizer = torch.optim.AdamW(params, lr=lr) 
    # 使用余弦退火学习率：在整个 n_epochs 内从 lr 平滑衰减到 eta_min
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=n_epochs, eta_min=lr * 1e-2
    )
    model.to(DEVICE)
    if mu_net is not None:
        mu_net.to(DEVICE)

    # 定义损失函数
    def mse_loss(v, x_1, x_0):
        # v预测的速度场(B, x_dim)
        loss = F.mse_loss(x_1 - x_0, v)
        return loss

    loss_history = []
    for epoch in range(n_epochs):
        total_loss = 0.0
        
        for batch_c, batch_cond in dataloader:
            batch_c = batch_c.to(DEVICE)
            batch_cond = batch_cond.to(DEVICE)
            B = batch_c.shape[0]   # batch_size

            # sample c1 = data, c0 ~ N(mu(year), I)
            c1 = batch_c
            if (mu_net is not None) and (year_idx_in_cond is not None):
                years = batch_cond[:, int(year_idx_in_cond)]  # (B,)
                mu_batch = mu_net(years)  # (B, dim_c)
                c0 = mu_scale*mu_batch + torch.randn_like(c1)*prior_scale
            else:
                c0 = torch.randn_like(c1) * prior_scale
            
            t = torch.rand((B,1), device=DEVICE)  # 对每个样本随机设定中间时刻
            ct = (1.0 - t) * c0 + t * c1          # 生成中间某个时刻对应的样本状态
            v_pred = model(ct, t, batch_cond)
            mse_loss_value = F.mse_loss(c1 - c0, v_pred)
            # mse_loss_value = mse_loss(v_pred, c1, c0)       # 最小化误差，逼近真实速度场
            # crps_loss = crps_loss_fn(model, c0, c1, t, batch_cond)
            crps_loss = fast_crps_loss(v_pred, c0, c1, t, prior_scale=0.5)
            loss = mse_loss_value + 2*crps_loss
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * B

        total_loss /= len(dataloader.dataset)
        loss_history.append(total_loss)
        # 每个 epoch 结束后更新学习率
        scheduler.step()
        # 每50个epoch输出一次
        if (epoch + 1) % 50 == 0 or epoch == 0 or (epoch + 1) == n_epochs:
            print(f"Epoch {epoch+1}/{n_epochs} - loss: {total_loss:.6f}")

    return model, loss_history




# ------------------------------
# demo pipeline function
def demo_pipeline(basis_type='bspline', use_synthetic=False):
    prior_scale, mu_scale = 0.5, 0.3

    # 1. load data
    if use_synthetic:
        y_batch, conds = synthetic_data(num_stations=40, years=6)
        conds_cols = ['latitude', 'longitude', 'altitude', 'year']  # synthetic_data 返回的条件顺序
    else:
        conds_list = ['precipitation', 'altitude','latitude','longitude','year']
        y_batch, conds = load_aemet_csvs(conds=conds_list, df_path='data_train.csv')
        # 根据 load_aemet_csvs 内部的逻辑，conds_cols 顺序与传入的 conds_list 相同（year 会被确保在最后）
        conds_cols = list(dict.fromkeys(conds_list + ['year']))

    # 2. fit coeffs
    if basis_type == 'bspline':
        transformer = CurveBasisTransformer(basis_type='bspline', n_basis=55, degree=4, normalize=True)
        coeffs = transformer.transform(mode='decompose', y=y_batch)
    elif basis_type == 'wavelet':
        transformer = CurveBasisTransformer(basis_type='wavelet', wavelet_name='db8', level=6, normalize=True)
        coeffs = transformer.transform(mode='decompose', y=y_batch)
    elif basis_type == 'fourier':
        transformer = CurveBasisTransformer(basis_type='fourier', n_harmonics=100, normalize=True)
        coeffs = transformer.transform(mode='decompose', y=y_batch)
    elif basis_type == 'polynomial':
        transformer = CurveBasisTransformer(basis_type='polynomial', degree=3, normalize=True)
        coeffs = transformer.transform(mode='decompose', y=y_batch)
    elif basis_type == 'chebyshev':
        transformer = CurveBasisTransformer(basis_type='chebyshev', degree=100, normalize=True)
        coeffs = transformer.transform(mode='decompose', y=y_batch)

    elif basis_type =='hybrid':    # 混合基函数
        transformer = CurveBasisTransformer(
            basis_type='hybrid', normalize=True,
            hybrid_bases=[
                # {'type': 'chebyshev', 'params': {'degree': 3}},
                # {'type': 'fourier', 'params': {'n_harmonics': 3}},
                {'type': 'wavelet', 'params': {'wavelet_name': 'db8', 'level': 6}},
                {'type': 'bspline', 'params': {'n_basis': 55, 'degree': 3}},
            ]
        )
        coeffs = transformer.transform(mode='decompose', y=y_batch, return_tensor=False)

    else:
        raise ValueError(f"Unknown basis type: {basis_type}")

    print('coeffs shape', coeffs.shape)

    # 3. build dataset & dataloader
    dataset = CoeffDataset(coeffs, conds)
    dl = DataLoader(dataset, batch_size=64, shuffle=True)

    # 4. build model
    model = VelocityNet(dim_c=coeffs.shape[1], cond_dim=conds.shape[1], t_dim=128, hidden=256)

    # 5. build time-encoding prior-mean network
    if 'year' not in conds_cols:
        raise ValueError("'year' 必须在条件列表中")
    year_idx = conds_cols.index('year')         # 根据 conds_cols 列表找到 year 的索引位置
    years_np = conds[:, year_idx].astype(float)
    year_min, year_max = float(np.min(years_np)), float(max(np.max(years_np), 2025))
    
    mu_net = YearMuNet(dim_out=coeffs.shape[1], t_dim=128, year_min=year_min, year_max=year_max)
    
    # 6. train（使用时间编码得到的均值向量作为先验均值）
    model, loss_history = train_flow_matching(model, dl, n_epochs=4000, lr=1e-3, 
                            prior_scale=prior_scale, mu_scale=mu_scale, 
                            mu_net=mu_net, year_idx_in_cond=year_idx, 
                            device=DEVICE)
    print('===========模型训练结束=============')

    print('===========模型采样================')
    # 7. sample for a test condition (first sample's cond)
    id = 70
    test_cond = conds[id]
    test_year = float(test_cond[year_idx])
    
    # 采样：用时间编码网络在测试年份生成均值向量
    with torch.no_grad():
        if mu_net is not None:
            prior_mu = mu_net(torch.tensor([test_year], dtype=torch.float32, device=DEVICE)).squeeze(0).cpu()
        else:
            prior_mu = None

    samples_c = sample_from_flow(model, test_cond, n_samples=5, n_steps=30, integrator='dopri5', 
                                    prior_mu=prior_mu, 
                                    prior_scale=prior_scale, mu_scale=mu_scale)

    # inverse transform coeffs
    coeffs_gen = dataset.scaler.inverse_transform(samples_c)
    print('generate coeffs shape: ', coeffs_gen.shape)
    # reconstruct
    rec_curve = transformer.transform(mode='reconstruct', coeffs=coeffs_gen)
    print("重构曲线格式:", rec_curve.shape)  # [n_samples, 365]
    

    # 8. plot
    day = np.arange(DAYS)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5), gridspec_kw={'width_ratios': [2, 1]})

    # 图1：原始和生成数据的对比
    ax1.plot(day, y_batch[id], label='original', linewidth=0.5, color='red')
    ax1.plot(day, y_batch[50], label='another sample', linewidth=0.5, color='green')
    
    for i in range(rec_curve.shape[0]):
        ax1.plot(day, rec_curve[i], alpha=0.5, linestyle='--', linewidth=1)
    
    ax1.set_title('Generated vs Original')
    ax1.set_xlabel('Day')
    ax1.legend()
    ax1.grid(True)

    # 图2：损失曲线
    epochs = np.arange(len(loss_history))
    ax2.plot(epochs[10:], loss_history[10:], label='Loss', color='purple')
    ax2.set_title('Training Loss Curve')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.legend()
    ax2.grid(True)

    plt.tight_layout()
    plt.show()
    
    # 同时返回 mu_net，方便在主程序中单独保存其参数
    return model, dataset, y_batch, conds, transformer, mu_net




if __name__ == '__main__':
    
    # 运行训练流程并保存模型
    model, dataset, y_batch, conds, transformer, mu_net = demo_pipeline(basis_type='hybrid', 
                                                                            use_synthetic=False)

    
    
    # 保存模型权重
    torch.save(model.state_dict(), "model/trained_model.pth")      # 保存参数
    torch.save(mu_net.state_dict(), "model/mu_net.pth")
    # 保存数据标准化器、其他对象
    with open("model/dataset_scaler.pkl", "wb") as f:
        pickle.dump(dataset.scaler, f)
    with open("model/transformer.pkl", "wb") as f:
        pickle.dump(transformer, f)
        
    
    print("训练模型与相关对象已保存，后续可在测试集加载使用。")
