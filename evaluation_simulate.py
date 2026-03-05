import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import ks_2samp, wasserstein_distance, gaussian_kde
from statsmodels.tsa.stattools import acf
from scipy.signal import periodogram
from typing import List, Dict, Tuple, Optional, Union
from tqdm import tqdm

plt.rcParams['font.family'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


class GenerativeModelEvaluator:
    """
    生成模型统计评估器
    用于对比真实数据 (Y_true) 和生成数据 (Y_model) 在三个统计维度上的保真度。
    """
    def __init__(self, Y_true: np.ndarray, Y_model: np.ndarray, C_true: np.ndarray, K: int, k: int = 1):
        """
        初始化评估器
        :param Y_true: 真实时序数据 [N_samples, DAYS]
        :param Y_model: 生成时序数据 
                       - 1对1模式 (k=1): [N_samples, DAYS]
                       - 1对多模式 (k>1): [N_samples * k, DAYS] 或 [N_samples, k, DAYS]
        :param C_true: 真实条件向量 [N_samples, N_CONDITIONS] (用于条件分析)
        :param K: 基函数系数的维度 (用于计算系数空间分布)
        :param k: 每个真实样本对应的生成样本数量，默认为1（1对1模式）
        """
        self.Y_true = self._to_numpy(Y_true)
        self.Y_model = self._to_numpy(Y_model)
        self.C_true = self._to_numpy(C_true)
        self.K = K
        self.k = k
        self.N_samples, self.DAYS = Y_true.shape
        
        # 处理 Y_model 的形状
        if k == 1:
            # 1对1模式：形状必须一致
            if Y_true.shape != Y_model.shape:
                raise ValueError(f"1对1模式: 真实数据和生成数据的形状须一致。Y_true: {Y_true.shape}, Y_model: {Y_model.shape}")
        else:
            # 1对多模式：支持两种输入格式
            if Y_model.ndim == 2:
                # 格式1: [N_samples * k, DAYS]
                if Y_model.shape[0] != Y_true.shape[0] * k:
                    raise ValueError(f"1对多模式: Y_model 形状应为 [N_samples * k, DAYS]。期望: [{Y_true.shape[0] * k}, {Y_true.shape[1]}], 实际: {Y_model.shape}")
                if Y_model.shape[1] != Y_true.shape[1]:
                    raise ValueError(f"1对多模式: Y_model 的时间维度须与 Y_true 一致。期望: {Y_true.shape[1]}, 实际: {Y_model.shape[1]}")
            elif Y_model.ndim == 3:
                # 格式2: [N_samples, k, DAYS]
                if Y_model.shape[0] != Y_true.shape[0]:
                    raise ValueError(f"1对多模式: Y_model 的样本数须与 Y_true 一致。期望: {Y_true.shape[0]}, 实际: {Y_model.shape[0]}")
                if Y_model.shape[1] != k:
                    raise ValueError(f"1对多模式: Y_model 的第二维须等于 k。期望: {k}, 实际: {Y_model.shape[1]}")
                if Y_model.shape[2] != Y_true.shape[1]:
                    raise ValueError(f"1对多模式: Y_model 的时间维度须与 Y_true 一致。期望: {Y_true.shape[1]}, 实际: {Y_model.shape[2]}")
            else:
                raise ValueError(f"1对多模式: Y_model 的维度应为2或3。实际维度: {Y_model.ndim}")
        
        if Y_true.shape[0] != C_true.shape[0]:
            raise ValueError("时序数据样本数与条件向量样本数须一致。")

        self.results: Dict[str, Dict] = {}

    @staticmethod
    def _to_numpy(arr):
        """将输入统一转换为 numpy.ndarray，兼容 torch.Tensor."""
        if arr is None:
            return arr
        if hasattr(arr, "detach"):
            arr = arr.detach().cpu().numpy()
        elif not isinstance(arr, np.ndarray):
            arr = np.asarray(arr)
        return arr
    
    def _get_model_samples_grouped(self):
        """
        获取按真实样本分组的生成样本。
        返回: [N_samples, k, DAYS] 或 [N_samples, DAYS] (当k=1时)
        """
        if self.k == 1:
            return self.Y_model  # [N_samples, DAYS]
        else:
            if self.Y_model.ndim == 2:
                # 格式1: [N_samples * k, DAYS] -> [N_samples, k, DAYS]
                return self.Y_model.reshape(self.N_samples, self.k, self.DAYS)
            else:
                # 格式2: 已经是 [N_samples, k, DAYS]
                return self.Y_model
    
    def _get_model_samples_flat(self):
        """
        获取展平后的生成样本（用于需要所有样本的评估）。
        返回: [N_samples * k, DAYS]
        """
        if self.k == 1:
            return self.Y_model  # [N_samples, DAYS]
        else:
            if self.Y_model.ndim == 2:
                return self.Y_model  # 已经是 [N_samples * k, DAYS]
            else:
                # [N_samples, k, DAYS] -> [N_samples * k, DAYS]
                return self.Y_model.reshape(self.N_samples * self.k, self.DAYS)
    
    def _get_model_samples_mean(self):
        """
        获取每个真实样本对应的 k 个生成样本的平均值。
        返回: [N_samples, DAYS]
        """
        if self.k == 1:
            return self.Y_model  # [N_samples, DAYS]
        else:
            grouped = self._get_model_samples_grouped()  # [N_samples, k, DAYS]
            return np.mean(grouped, axis=1)  # [N_samples, DAYS]

    # --- 辅助方法: 假设您已完成基函数投影，这里提供一个模拟函数 ---
    def _simulate_coefficient_extraction(self, Y: np.ndarray) -> np.ndarray:
        """
        模拟将时序数据投影到低维系数空间。
        在实际应用中，您需要用您的 Phi_pinv 矩阵进行真实的投影。
        这里使用 PCA 作为占位符，但维度 K 必须匹配。
        """
        if Y.shape[1] > self.K:
            # 简单地使用 K 个傅里叶基（假设数据已归一化）
            t = np.arange(self.DAYS)
            w = 2 * np.pi / self.DAYS
            Phi = np.ones((self.DAYS, 1))
            for k in range(1, (self.K - 1) // 2 + 1):
                Phi = np.hstack([Phi, np.cos(k * w * t).reshape(-1, 1), np.sin(k * w * t).reshape(-1, 1)])
            
            # 使用伪逆投影
            if Phi.shape[1] > self.K:
                 Phi = Phi[:, :self.K] # 确保维度匹配 K
            
            try:
                Phi_pinv = np.linalg.pinv(Phi)
                return Y @ Phi_pinv.T  # Coefficients C [N, K]
            except np.linalg.LinAlgError:
                # 矩阵不可逆时返回随机值作为错误处理
                return np.random.randn(Y.shape[0], self.K)
        
        # 如果时序维度小于K，直接返回截断后的数据（通常不会发生）
        return Y[:, :self.K]


    # ====================================================================
    # 维度一: 整体分布匹配度 (Overall Distribution Fidelity)
    # ====================================================================
    def evaluate_distribution_fidelity(self, transformer=None):
        """在系数空间进行 K-S 检验和统计量对比。"""
        # 1. 投影到系数空间
        # 对于分布评估，使用所有生成样本（展平）以更好地评估分布匹配度
        Y_model_flat = self._get_model_samples_flat()  # [N_samples * k, DAYS] 或 [N_samples, DAYS]
        
        if transformer==None:
            coeffs_true = self._simulate_coefficient_extraction(self.Y_true)
            coeffs_model = self._simulate_coefficient_extraction(Y_model_flat)
        else:
            coeffs_true = transformer.transform(mode='decompose', y=self.Y_true)
            coeffs_model = transformer.transform(mode='decompose', y=Y_model_flat)
        
        # 2. 计算 K-S 统计量 (在每个维度上)
        ks_stats = []
        ks_p_values = []

        # 3. 计算 平均边缘 Wasserstein 距离 (MMWD)
        w_distances = []
        
        # 依次对每个系数维度进行检验
        for i in range(self.K):
            # K-S 检验
            stat, p_val = ks_2samp(coeffs_true[:, i], coeffs_model[:, i])  
            ks_stats.append(stat)
            ks_p_values.append(p_val)

            # Wasserstein 距离 (Earth Mover's Distance)
            dist = wasserstein_distance(coeffs_true[:, i], coeffs_model[:, i])
            w_distances.append(dist)

        # 3. 统计量对比 (均值和方差的相对误差)
        mean_true = np.mean(coeffs_true, axis=0)
        mean_model = np.mean(coeffs_model, axis=0)
        var_true = np.var(coeffs_true, axis=0)
        var_model = np.var(coeffs_model, axis=0)

        mean_rel_err = np.mean( np.abs(mean_model - mean_true) / (np.abs(mean_true) + 1e-6) )
        var_rel_err = np.mean( np.abs(var_model - var_true) / (np.abs(var_true) + 1e-6) )
        
        self.results['DistributionFidelity'] = {
            'KS_Mean_Stat': np.mean(ks_stats),
            'KS_Pct_Match_p>0.05': np.mean(np.array(ks_p_values) > 0.05) * 100,
            'Mean_Wasserstein_Distance': np.mean(w_distances),
            'Mean_Relative_Error': mean_rel_err,
            'Variance_Relative_Error': var_rel_err,
            'C_true': coeffs_true,
            'C_model': coeffs_model
        }

    # ====================================================================
    # 维度二: 时间结构保真度 (Temporal Structure Preservation)
    # ====================================================================
    def evaluate_temporal_structure(self, max_lag=30, f_max=0.2, f_min=0.05):
        """计算 ACF 和 PSD 曲线差异。"""
        
        # 对于时间结构评估，使用每个真实样本对应的 k 个生成样本的平均值
        Y_model_mean = self._get_model_samples_mean()  # [N_samples, DAYS]
        
        # 1. 自相关函数 (ACF)
        # 计算所有样本的平均ACF
        acfs_true = np.array([acf(y, nlags=max_lag, fft=True, missing='drop') for y in self.Y_true])
        acfs_model = np.array([acf(y, nlags=max_lag, fft=True, missing='drop') for y in Y_model_mean])
        
        mean_acf_true = np.mean(acfs_true, axis=0)
        mean_acf_model = np.mean(acfs_model, axis=0)
        
        acf_mse = np.mean((mean_acf_true - mean_acf_model)**2)
        
        # 2. 功率谱密度 (PSD)
        # 采用 Periodogram 方法计算，确保频率范围一致
        fs_true, psd_true = periodogram(self.Y_true, axis=1)
        fs_model, psd_model = periodogram(Y_model_mean, axis=1)
        
        psd_true = psd_true
        psd_model = psd_model

        mean_psd_true = np.mean(psd_true, axis=0)
        mean_psd_model = np.mean(psd_model, axis=0)
        
        # 截断到感兴趣的频率范围 (如0.05 < f < 0.2)
        freq_idx = (f_min < fs_true) & (fs_true <= f_max)
        psd_mse = np.mean((mean_psd_true[freq_idx] - mean_psd_model[freq_idx])**2)
        
        self.results['TemporalStructure'] = {
            'ACF_MSE': acf_mse,
            'PSD_MSE': psd_mse,
            
            'ACF_True': mean_acf_true,
            'ACF_Model': mean_acf_model,

            'PSD_Freq': fs_true[freq_idx],
            'PSD_True': mean_psd_true[freq_idx],
            'PSD_Model': mean_psd_model[freq_idx]
        }

    # ====================================================================
    # 维度三: 条件依赖与随机性捕捉 (Conditional Dependence & Randomness)
    # ====================================================================
    def evaluate_conditional_fidelity(self, condition_idx: int, split_points: List[float], condition_name: Optional[str] = None):
        """
        评估模型在不同条件（如纬度）下的性能。
        :param condition_idx: C_true 中要分析的列索引 (如 0=纬度)
        :param split_points: 用于划分高 / 低条件组的百分位数或绝对值 [low_split, high_split]
        :param condition_name: 条件的名称，用于保存多个条件的结果（如果为None，则使用索引）
        """
        condition_values = self.C_true[:, condition_idx]
        
        # 划分条件组 (例如: 低纬度 vs. 高纬度)
        low_limit = np.percentile(condition_values, split_points[0])
        high_limit = np.percentile(condition_values, split_points[1])
        
        # 查找极端条件下的样本索引
        idx_low_cond = np.where(condition_values <= low_limit)[0]
        idx_high_cond = np.where(condition_values >= high_limit)[0]
        
        # 确保有足够的样本进行分析
        if len(idx_low_cond) < 10 or len(idx_high_cond) < 10:
            print("警告: 极端条件组样本太少，请调整 split_points。")
            return

        # 对于条件评估，使用每个真实样本对应的 k 个生成样本的平均值
        Y_model_mean = self._get_model_samples_mean()  # [N_samples, DAYS]

        # 1. 条件均值和方差对比
        low_true_mean = self.Y_true[idx_low_cond].mean(axis=0)
        low_model_mean = Y_model_mean[idx_low_cond].mean(axis=0)
        
        high_true_mean = self.Y_true[idx_high_cond].mean(axis=0)
        high_model_mean = Y_model_mean[idx_high_cond].mean(axis=0)
        
        # 2. 条件方差捕捉 (验证异方差性)
        # Var[Y | Low C] vs. Var[Y | High C]
        low_true_var = self.Y_true[idx_low_cond].var(axis=0).mean()
        low_model_var = Y_model_mean[idx_low_cond].var(axis=0).mean()
        
        high_true_var = self.Y_true[idx_high_cond].var(axis=0).mean()
        high_model_var = Y_model_mean[idx_high_cond].var(axis=0).mean()
        
        # 对于1对多模式，也保存分组后的样本用于可视化
        if self.k > 1:
            Y_model_grouped = self._get_model_samples_grouped()  # [N_samples, k, DAYS]
            low_model_samples = Y_model_grouped[idx_low_cond]  # [len(idx_low_cond), k, DAYS]
            high_model_samples = Y_model_grouped[idx_high_cond]  # [len(idx_high_cond), k, DAYS]
            # 展平用于可视化: [len(idx) * k, DAYS]
            low_model_samples_flat = low_model_samples.reshape(-1, self.DAYS)
            high_model_samples_flat = high_model_samples.reshape(-1, self.DAYS)
        else:
            low_model_samples_flat = Y_model_mean[idx_low_cond]
            high_model_samples_flat = Y_model_mean[idx_high_cond]

        # 使用条件名称或索引作为键，以支持多个条件的结果保存
        result_key = condition_name if condition_name is not None else f"condition_{condition_idx}"
        
        # 初始化 ConditionalFidelity 字典（如果还没有）
        if 'ConditionalFidelity' not in self.results:
            self.results['ConditionalFidelity'] = {}
        
        # 保存该条件的结果
        self.results['ConditionalFidelity'][result_key] = {
            'condition_idx': condition_idx,
            'condition_name': condition_name if condition_name is not None else f"条件_{condition_idx}",
            'Low_Cond_Mean_MSE': np.mean((low_true_mean - low_model_mean)**2),
            'High_Cond_Mean_MSE': np.mean((high_true_mean - high_model_mean)**2),
            
            'Low_Cond_Var_True': low_true_var,
            'Low_Cond_Var_Model': low_model_var,
            'High_Cond_Var_True': high_true_var,
            'High_Cond_Var_Model': high_model_var,
            
            'Low_True_Samples': self.Y_true[idx_low_cond],
            'Low_Model_Samples': low_model_samples_flat,
            'High_True_Samples': self.Y_true[idx_high_cond],
            'High_Model_Samples': high_model_samples_flat,
        }

    # ====================================================================
    # 系数向量分布对比 (KDE)
    # ====================================================================     
    def plot_coefficient_distributions(self, num_dims=9):
        """
        绘制前 num_dims 个系数的边缘分布 (KDE)，对比真实数据和生成数据。
        """
        dist_res = self.results.get('DistributionFidelity', {})
        if not dist_res:
            print("警告: 请先运行 evaluate_distribution_fidelity。")
            return

        C_true = dist_res['C_true']
        C_model = dist_res['C_model']
        
        K_plot = min(num_dims, self.K)
        grid_size = int(np.ceil(np.sqrt(K_plot)))

        fig, axes = plt.subplots(grid_size, grid_size, figsize=(5 * grid_size, 4 * grid_size))
        axes = axes.flatten()

        for i in range(K_plot):
            ax = axes[i]
            
            data_true = C_true[:, i]  # 真实数据 KDE 估计
            # 避免 KDE 失败：只在数据点大于1时计算
            if len(data_true) > 1:
                # 设定绘图范围
                x_min = min(data_true.min(), C_model[:, i].min())
                x_max = max(data_true.max(), C_model[:, i].max())
                x_grid = np.linspace(x_min - 0.1, x_max + 0.1, 100)
                
                # 真实 KDE
                kde_true = gaussian_kde(data_true)
                ax.plot(x_grid, kde_true(x_grid), label='真实分布 (True)', color='blue', linewidth=1.5)
                
                # 生成数据 KDE
                kde_model = gaussian_kde(C_model[:, i])
                ax.plot(x_grid, kde_model(x_grid), label='生成分布 (Model)', color='red', linestyle='--', linewidth=1.5)

            ax.set_title(f" $K={i+1}$", fontsize=12)
            ax.set_yticks([]) # 密度值通常不重要，去除Y轴刻度
            ax.grid(True, alpha=0.3)
            
            # 仅在第一个子图上显示图例
            if i == 0:
                ax.legend(loc='upper right')

        # 隐藏多余的子图
        for j in range(K_plot, len(axes)):
            fig.delaxes(axes[j])
            
        # fig.suptitle(f"维度一: 前 {K_plot} 个维度的系数向量边缘分布对比 (KDE)", fontsize=16, y=1.02)
        plt.tight_layout()
        plt.show()

    # ====================================================================
    # 可视化与总结
    # ====================================================================
    def plot_results(self, condition_name: str, num_dim=25, data_name='真实'):
        """绘制所有关键图表"""
        print("\n--- 绘制评估结果 ---")
        
        # --- 图 1: 系数分布对比 ---
        self.plot_coefficient_distributions(num_dims=num_dim)

        plt.figure(figsize=(15, 4))
        # plt.title("维度一: 系数空间平均分布对比 ($C$ Mean Distribution)", fontsize=14)
        # 仅展示前25个系数的均值
        K_plot = min(num_dim, self.K)
        mean_c_true = self.results['DistributionFidelity']['C_true'].mean(axis=0)[:K_plot]
        mean_c_model = self.results['DistributionFidelity']['C_model'].mean(axis=0)[:K_plot]

        x = np.arange(1, K_plot+1)
        width = 0.12
        plt.bar(x - width/2, mean_c_true, width, label='真实分布 (True)', color='blue', alpha=0.5)
        plt.bar(x + width/2, mean_c_model, width, label='生成分布 (model_Gen)', color='red', alpha=0.5)
        
        plt.xlabel("系数索引 $K$")
        plt.ylabel("平均值")
        plt.xticks(np.arange(1, K_plot+1))
        plt.legend()
        plt.tight_layout()
        plt.show()

        # --- 图 2: 时间结构保真度 (ACF and PSD) ---
        fig, axes = plt.subplots(1, 2, figsize=(16, 5))
        
        # 2.1 ACF 对比
        axes[0].plot(self.results['TemporalStructure']['ACF_True'], label='真实平均ACF', color='blue')
        axes[0].plot(self.results['TemporalStructure']['ACF_Model'], label='生成平均ACF', color='red', linestyle='--')
        # axes[0].set_title(f"维度二: 自相关函数 (ACF) 匹配度", fontsize=14)
        axes[0].set_xlabel("滞后 $K$ (Lag)")
        axes[0].set_ylabel("自相关系数")
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # 2.2 PSD 对比
        axes[1].plot(self.results['TemporalStructure']['PSD_Freq'], self.results['TemporalStructure']['PSD_True'], label='真实平均PSD', color='blue')
        axes[1].plot(self.results['TemporalStructure']['PSD_Freq'], self.results['TemporalStructure']['PSD_Model'], label='生成平均PSD', color='red', linestyle='--')
        # axes[1].set_title(f"维度二: 功率谱密度 (PSD) 匹配度", fontsize=14)
        axes[1].set_xlabel("频率 $f$")
        axes[1].set_ylabel("功率值")
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()

        # --- 图 3: 条件均值和方差捕捉 (Conditionality) ---
        fig, axes = plt.subplots(2, 1, figsize=(12, 10), sharex=True)
        
        # 从新结构中获取条件结果
        cond_fidelity_dict = self.results.get('ConditionalFidelity', {})
        cond_res = cond_fidelity_dict.get(condition_name, {})
        # 如果找不到，尝试向后兼容（可能是旧格式）
        if not cond_res or 'Low_True_Samples' not in cond_res:
            cond_res = cond_fidelity_dict if 'Low_True_Samples' in cond_fidelity_dict else {}
        
        if 'Low_True_Samples' not in cond_res:
            print(f"警告: 未找到条件 {condition_name} 的评估结果，跳过条件可视化。")
            return
        
        low_true = cond_res['Low_True_Samples']
        high_true = cond_res['High_True_Samples']
        low_model = cond_res['Low_Model_Samples']
        high_model = cond_res['High_Model_Samples']
        
        time_axis = np.arange(1, self.DAYS+1)
        
        def plot_conditional_band(ax, true_y, model_y, title):
            # 绘制真实数据均值和95%包络线
            mean_true = true_y.mean(axis=0)
            std_true = true_y.std(axis=0)
            ax.plot(time_axis, mean_true, color='blue', label=f'{data_name}数据均值', linewidth=2)
            ax.fill_between(time_axis, mean_true - 2*std_true, mean_true + 2*std_true, color='blue', alpha=0.1, label=f'{data_name}数据 95% 范围')
            
            # 绘制生成数据均值和95%包络线
            mean_model = model_y.mean(axis=0)
            std_model = model_y.std(axis=0)
            ax.plot(time_axis, mean_model, color='red', linestyle='--', label='生成数据均值', linewidth=1.5)
            ax.fill_between(time_axis, mean_model - 2*std_model, mean_model + 2*std_model, color='red', alpha=0.1, label='生成数据 95% 范围')
            
            ax.set_title(title, fontsize=14)
            ax.grid(True, alpha=0.3)
            ax.legend(loc='lower left')
            ax.set_ylabel("Value")
            
        plot_conditional_band(axes[0], low_true, low_model, f"条件: 低 {condition_name}")
        plot_conditional_band(axes[1], high_true, high_model, f"条件: 高 {condition_name}")
        axes[1].set_xlabel("时间步 (Days)")
        plt.tight_layout()
        plt.show()


    def print_summary(self, condition_name: str):
        """打印评估结果的总结"""
        print("\n=======================================================")
        print("         生成模型统计学评估报告 (CFM Simulation)        ")
        print("=======================================================")
        if self.k > 1:
            print(f"  总样本数: {self.N_samples}, 每个样本生成数: {self.k}, 时序长度: {self.DAYS}, 系数维度 K: {self.K}")
        else:
            print(f"  总样本数: {self.N_samples}, 时序长度: {self.DAYS}, 系数维度 K: {self.K}")
        
        # 维度一: 整体分布匹配度 (系数空间)
        dist_res = self.results.get('DistributionFidelity', {})
        print("\n--- 维度一: 整体分布保真度 (系数空间 C) ---")
        print(f"  平均 W-距离 (MMWD): {dist_res.get('Mean_Wasserstein_Distance', 0):.4f} (越接近0越好)") 
        
        print(f"  K-S 平均统计量: {dist_res.get('KS_Mean_Stat', 0):.4f} (越接近0越好)")
        print(f"  通过 K-S 检验 (p>0.05) 的系数百分比: {dist_res.get('KS_Pct_Match_p>0.05', 0):.1f}%")
        
        print(f"  系数均值相对误差 (Mean Rel Error): {dist_res.get('Mean_Relative_Error', 0):.4f}")
        print(f"  系数方差相对误差 (Var Rel Error): {dist_res.get('Variance_Relative_Error', 0):.4f}")

        # 维度二: 时间结构保真度 (时序空间 Y)
        temp_res = self.results.get('TemporalStructure', {})
        print("\n--- 维度二: 时间结构保真度 ---")
        print(f"  平均 ACF 曲线 MSE: {temp_res.get('ACF_MSE', 0):.6f} (越接近0越好)")
        print(f"  平均 PSD 曲线 MSE: {temp_res.get('PSD_MSE', 0):.6f} (越接近0越好)")

        # 维度三: 条件依赖捕捉 (时序空间 Y)
        cond_fidelity_dict = self.results.get('ConditionalFidelity', {})
        # 尝试从新结构中获取结果（使用condition_name作为键）
        cond_res = cond_fidelity_dict.get(condition_name, {})
        # 如果找不到，尝试向后兼容（可能是旧格式）
        if not cond_res or 'Low_Cond_Mean_MSE' not in cond_res:
            # 尝试使用旧格式（直接访问）
            cond_res = cond_fidelity_dict if 'Low_Cond_Mean_MSE' in cond_fidelity_dict else {}
        
        print(f"\n--- 维度三: 条件依赖捕捉 ({condition_name} 极值对比) ---")
        print(f"  低 {condition_name} 均值 MSE: {cond_res.get('Low_Cond_Mean_MSE', 0):.6f}")
        print(f"  高 {condition_name} 均值 MSE: {cond_res.get('High_Cond_Mean_MSE', 0):.6f}")
        
        print("  条件方差捕捉 (异方差性验证):")
        print(f"    低 {condition_name} (真实/生成): {cond_res.get('Low_Cond_Var_True', 0):.2f} / {cond_res.get('Low_Cond_Var_Model', 0):.2f}")
        print(f"    高 {condition_name} (真实/生成): {cond_res.get('High_Cond_Var_True', 0):.2f} / {cond_res.get('High_Cond_Var_Model', 0):.2f}")
        
        print("\n=======================================================")


    def run_all_evaluations(self, condition_idx: Union[int, List[int]], split_points: List[float], 
            condition_name: Union[str, List[str]], transformer=None):
        """
        执行所有评估步骤
        :param condition_idx: 单个条件索引或条件索引列表
        :param split_points: 用于划分高 / 低条件组的百分位数 [low_split, high_split]
        :param condition_name: 单个条件名称或条件名称列表（与condition_idx对应）
        :param transformer: 变换器（可选）
        """
        # 先运行一次分布和时间结构评估（这些不依赖于特定条件）
        self.evaluate_distribution_fidelity(transformer)
        self.evaluate_temporal_structure()
        
        # 将单个值转换为列表，以便统一处理
        if not isinstance(condition_idx, list):
            condition_idx = [condition_idx]
        if not isinstance(condition_name, list):
            condition_name = [condition_name]
        
        # 确保条件索引和名称列表长度一致
        if len(condition_idx) != len(condition_name):
            raise ValueError(f"condition_idx 和 condition_name 的长度必须一致。"
                           f"condition_idx: {len(condition_idx)}, condition_name: {len(condition_name)}")
        
        # 对每个条件进行评估
        for idx, name in zip(condition_idx, condition_name):
            print(f'\n{"="*60}')
            print(f'正在评估条件: {name} (索引: {idx})')
            print(f'{"="*60}')
            
            # 评估条件依赖
            self.evaluate_conditional_fidelity(condition_idx=idx, split_points=split_points, condition_name=name)
            
            # 打印和绘制该条件的结果
            self.print_summary(name)
            self.plot_results(name)
    








if __name__ == "__main__":
    import torch
    from torch.optim.lr_scheduler import CosineAnnealingLR
    from torch.utils.data import DataLoader
    from simulate_data2 import generate_climate_dataset_with_physics
    # ==========================================
    # 1. 模拟生成真实数据 (Y_true 和 C_true)
    # ==========================================
    N_STATIONS = 200 # 使用更多站点，生成足够样本
    YEARS = 10
    DAYS = 365
    Y_true, C_true, dataset_info = generate_climate_dataset_with_physics(N_STATIONS, YEARS, DAYS)

    # ==========================================
    # 2. 模拟生成模型的结果 (Y_model)

    # ====== 1. 拟合生成器模型（采用training中的管道） ======
    from basis_func_trans import CurveBasisTransformer
    from flow_matching_test import VelocityNet, sample_from_flow
    from training import CoeffDataset
    

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    basis_type = 'bspline'
    # 1.1 构建曲线变换器
    transformer = CurveBasisTransformer(basis_type=basis_type, n_basis=55, degree=3, normalize=True)
    # 1.2 曲线 → 系数
    coeffs_true = transformer.transform(mode='decompose', y=Y_true)
    # 1.3 系数标准化与数据集定义
    dataset = CoeffDataset(coeffs=coeffs_true, conds=C_true)
    coeffs_std = dataset.coeffs_std  # 标准化后的系数
    conds_std = dataset.conds

    # 1.4 构建dataloader
    batch_size = 256
    train_loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    # 1.5 创建模型 - 采用 training.py 的参数惯例
    # 系数维度
    coeff_dim = coeffs_std.shape[1]
    # 条件特征维度
    cond_dim = conds_std.shape[1]
    model = VelocityNet(dim_c=coeff_dim, cond_dim=cond_dim, t_dim=256).to(device)

    # 1.6 定义优化器与训练设置
    optimizer = torch.optim.Adam(model.parameters(), lr=5*1e-4)
    n_epochs = 3000
    scheduler = CosineAnnealingLR(optimizer, T_max=n_epochs, eta_min=1e-7)

    # 1.7 训练循环 (采用与training.py一致的Flow Matching标准实现)
    print("开始训练模型...")
    loss_history = []
    prior_scale = 2.0  
    
    for epoch in tqdm(range(n_epochs), desc="训练模型"):
        model.train()
        epoch_loss = 0
        for batch_c, batch_cond in train_loader:
            batch_c = batch_c.to(device)
            batch_cond = batch_cond.to(device)
            B = batch_c.shape[0]  # batch_size
            
            # Flow Matching标准流程：
            c1 = batch_c  # c1 = 数据点 (t=1时的状态)
            # c0 = 从先验分布采样 (t=0时的状态)
            c0 = torch.randn_like(c1) * prior_scale
            # 随机采样中间时刻 t ~ U[0,1]
            t = torch.rand((B, 1), device=device)
            # 计算中间状态: ct = (1-t) * c0 + t * c1
            ct = (1.0 - t) * c0 + t * c1
            # 模型预测速度场
            v_pred = model(ct, t, batch_cond)
            
            # 真实速度场: v_true = c1 - c0 (从c0到c1的方向)
            v_true = c1 - c0
            loss = torch.mean((v_pred - v_true) ** 2)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * B
        loss_history.append(epoch_loss / len(dataset))
        scheduler.step()

    # ======= 2. 用训练好的模型采样生成 =======
    print("开始采样生成...")
    model.eval()
    n_samples = Y_true.shape[0]
    Y_model = []
    with torch.no_grad():
        for i in tqdm(range(n_samples), desc="采样生成"):
            cond = conds_std[i]
            # 每个cond生成1条 -- shape [coeff_dim]
            coeff_sample = sample_from_flow(model, cond, n_samples=1, n_steps=20, integrator='dopri5', prior_scale=prior_scale, DEVICE=str(device))
            # inverse standardize
            coeff_sample_inv = dataset.scaler.inverse_transform(coeff_sample)
            # 曲线重构，shape [1, DAYS]
            y_rec = transformer.transform(mode='reconstruct', coeffs=coeff_sample_inv)
            # 若输出为Tensor则取其numpy
            if hasattr(y_rec, "numpy"):
                y_rec = y_rec.numpy()
            Y_model.append(y_rec[0])
    
    Y_model = np.stack(Y_model, axis=0)
    print(f"\n模拟数据生成完成。总样本数: {Y_true.shape[0]}")
    print("-----------------------------------------------------")


    # ==========================================
    # 3. 执行评估
    # ==========================================
    # C_true 的列索引: 0=纬度(Lat), 1=经度(Lon), 2=海拔(Elev), 3=年份(Year)
    CONDITION_TO_ANALYZE_IDX = 3   # 聚焦分析纬度对生成效果的影响
    CONDITION_NAME = "纬度 (Latitude)"
    SPLIT_POINTS = [10, 90]     # 划分点: 取纬度最低的 10% 和最高的 90%
    K_COEFFICIENTS = coeffs_true.shape[1]   # 假设模型使用 61 维系数 (例如 30个傅里叶谐波 + 截距)
    print('系数向量维度为：', K_COEFFICIENTS)
    
    evaluator = GenerativeModelEvaluator(
        Y_true=Y_true, 
        Y_model=Y_model, 
        C_true=C_true, 
        K=K_COEFFICIENTS
    )

    # 运行所有评估
    evaluator.run_all_evaluations(
        condition_idx=CONDITION_TO_ANALYZE_IDX, 
        split_points=SPLIT_POINTS,
        condition_name=CONDITION_NAME,
        transformer=transformer
    )

    plt.plot(np.arange(100, len(loss_history)), loss_history[100:], label="Loss value")
    plt.ylabel('Loss_value')
    plt.show()