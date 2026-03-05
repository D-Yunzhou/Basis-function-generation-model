import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
plt.rcParams['font.family'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False



class SyntheticClimateGenerator:
    """
    合成气候数据生成器
    用于生成包含趋势、季节性和异方差噪声的模拟时间序列，
    以验证基函数生成模型的有效性。
    """
    def __init__(self, config):
        """
        初始化生成器参数
        :param config: 包含参数的字典
        """
        self.length = config.get('length', 1000)
        self.dt = config.get('dt', 0.1)  # 时间步长
        self.seed = config.get('seed', 42)
        
        # 趋势参数
        self.trend_slope = config.get('trend_slope', 0.01)
        self.trend_nonlinear = config.get('trend_nonlinear', 5.0) # 非线性tanh项的强度
        
        # 季节性参数 (周期1: 比如年周期, 周期2: 比如高频波动)
        self.freq1 = config.get('freq1', 0.05) 
        self.amp1 = config.get('amp1', 10.0)
        self.freq2 = config.get('freq2', 0.5)
        self.amp2 = config.get('amp2', 2.0)
        
        # 噪声参数 (异方差性)
        self.noise_base = config.get('noise_base', 1.0)
        self.noise_hetero_factor = config.get('noise_hetero_factor', 0.5) # 控制噪声随时间变化的幅度

    def generate(self):
        """
        执行数据生成
        :return: 字典，包含总序列和各个分量
        """
        np.random.seed(self.seed)
        t = np.arange(self.length) * self.dt
        
        # 1. 生成趋势项 (Trend): 线性 + 非线性 (模拟气候变暖加速)
        # T(t) = alpha * t + beta * tanh(t / scale)
        trend = self.trend_slope * t + self.trend_nonlinear * np.tanh(t / (self.length * self.dt * 0.5))
        
        # 2. 生成多重季节项 (Multi-Seasonality)
        # S(t) = A1 * sin(w1 * t) + A2 * cos(w2 * t)
        seasonality = (self.amp1 * np.sin(2 * np.pi * self.freq1 * t) + 
                       self.amp2 * np.cos(2 * np.pi * self.freq2 * t))
        
        # 3. 生成异方差噪声项 (Heteroscedastic Noise)
        # sigma(t) = base * (1 + factor * sin(w1 * t)) -> 噪声强度随长周期波动
        # 模拟：夏季或冬季气候波动可能更剧烈
        sigma_t = self.noise_base * (1 + self.noise_hetero_factor * np.sin(2 * np.pi * self.freq1 * t))
        noise = sigma_t * np.random.normal(0, 1, self.length)
        
        # 4. 合成总序列
        x = trend + seasonality + noise
        
        return {
            "time": t,
            "total": x,
            "trend": trend,
            "seasonality": seasonality,
            "noise": noise,
            "sigma_t": sigma_t  # 返回真实的标准差分布，用于后续验证模型的不确定性捕捉能力
        }

    def plot_decomposition(self, data_dict):
        """
        可视化分解结果
        """
        t = data_dict['time']
        
        fig, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=True)
        
        # 总序列
        axes[0].plot(t, data_dict['total'], color='black', linewidth=1)
        axes[0].set_title("合成气候时间序列 X(t) (Synthetic Climate Time Series)", fontsize=12)
        axes[0].set_ylabel("Temperature Value")
        
        # 趋势项
        axes[1].plot(t, data_dict['trend'], color='red', linestyle='--')
        axes[1].set_title("分量 1: 长期趋势 T(t) (Trend Component)", fontsize=10)
        
        # 季节项
        axes[2].plot(t, data_dict['seasonality'], color='blue', alpha=0.7)
        axes[2].set_title("分量 2: 多重季节性 S(t) (Seasonal Component)", fontsize=10)
        
        # 噪声项 (带包络线)
        axes[3].plot(t, data_dict['noise'], color='grey', alpha=0.5, label='Noise')
        axes[3].plot(t, 2*data_dict['sigma_t'], color='orange', linestyle=':', label='2$\sigma$ Envelope')
        axes[3].plot(t, -2*data_dict['sigma_t'], color='orange', linestyle=':')
        axes[3].set_title("分量 3: 异方差噪声 E(t) (Heteroscedastic Noise)", fontsize=10)
        axes[3].legend(loc='upper right')
        
        plt.xlabel("Time")
        plt.tight_layout()
        return fig




if __name__ == "__main__":
    # ==========================================
    # 1. 配置参数 (可灵活调整以测试模型鲁棒性)
    config = {
        'length': 1000,         # 序列长度
        'dt': 0.1,              # 时间采样间隔
        'seed': 123,            # 随机种子
        
        # 趋势: 模拟缓慢上升的气温
        'trend_slope': 0.02,    
        'trend_nonlinear': 2.0, 
        
        # 季节: 模拟年循环(低频)和日波动(高频)
        'freq1': 0.02,          # 长周期频率
        'amp1': 8.0,            # 长周期振幅
        'freq2': 0.2,           # 短周期频率
        'amp2': 1.5,            # 短周期振幅
        
        # 噪声: 模拟不确定性随季节变化
        'noise_base': 1.5,          # 基础噪声水平
        'noise_hetero_factor': 0.6  # 异方差因子 (0.6 表示波动幅度变化很大)
    }

    config_daily = {
        'length': 365,          # 一年 365 天
        'dt': 1.0,              # 时间步长：1 天
        'seed': 42,
        
        # 趋势: 模拟这一年微弱的变暖
        'trend_slope': 0.001,    
        'trend_nonlinear': 3.0, # 短期一年内非线性趋势
        
        # 季节性关键参数
        # freq1 = 1/365 ≈ 0.0027 (年循环: 春夏秋冬)
        'freq1': 1/365,         
        'amp1': 15.0,           # 年温差幅度 (例如: 夏天30度, 冬天0度, 幅度15)
        
        # freq2 = 1/14 ≈ 0.07 (模拟每两周一次的天气系统波动)
        'freq2': 1/14,           
        'amp2': 2.0,            # 天气系统带来的温差
        
        # 噪声: 冬季波动大(异方差)
        'noise_base': 1.5,
        'noise_hetero_factor': 0.5 
    }
    # ==========================================
    # 2. 生成数据
    # ==========================================
    generator = SyntheticClimateGenerator(config_daily)
    data = generator.generate()

    print(f"数据生成完毕。序列长度: {len(data['total'])}")
    print(f"噪声标准差范围: [{data['sigma_t'].min():.2f}, {data['sigma_t'].max():.2f}]")

    # ==========================================
    # 3. 模拟基函数投影 (Coefficient Extraction)
    # 这里演示简单的傅里叶基系数提取，模拟您论文第4章的“编码器”步骤
    # ==========================================
    def extract_fourier_coefficients(series, n_harmonics=10):
        """
        简单的最小二乘法提取傅里叶系数 (演示用)
        X(t) ≈ c0 + Σ [a_k cos(kt) + b_k sin(kt)]
        """
        N = len(series)
        t = np.arange(N)
        # 构建基函数矩阵 Phi
        # 列: [1, cos(w*t), sin(w*t), cos(2w*t), sin(2w*t), ...]
        Phi = np.ones((N, 1))
        w = 2 * np.pi / N # 基频
        
        for k in range(1, n_harmonics + 1):
            cos_k = np.cos(k * w * t).reshape(-1, 1)
            sin_k = np.sin(k * w * t).reshape(-1, 1)
            Phi = np.hstack([Phi, cos_k, sin_k])
        
        # 最小二乘解: C = (Phi^T * Phi)^-1 * Phi^T * X
        # 使用 numpy 的 lstsq 求解更稳定
        coeffs, _, _, _ = np.linalg.lstsq(Phi, series, rcond=None)
        
        # 重建信号 (验证基函数逼近效果)
        reconstruction = Phi @ coeffs
        return coeffs, reconstruction

    # 提取前 50 个谐波的系数
    n_harmonics = 50
    coeffs, reconstructed_series = extract_fourier_coefficients(data['total'], n_harmonics=n_harmonics)

    print(f"提取基函数系数数量: {len(coeffs)}")
    print(f"基函数重构误差 (MSE): {np.mean((data['total'] - reconstructed_series)**2):.4f}")

    # ==========================================
    # 4. 可视化结果
    # ==========================================

    # 绘制 1: 原始数据的成分分解 (Ground Truth)
    fig1 = generator.plot_decomposition(data)

    # 绘制 2: 基函数逼近验证 (Data vs Reconstruction)
    # 这张图用于证明基函数能有效捕捉合成数据的特征
    fig2, ax = plt.subplots(figsize=(12, 4))
    ax.plot(data['time'], data['total'], label='原始合成数据 (Original)', color='black', alpha=0.5)
    ax.plot(data['time'], reconstructed_series, label=f'基函数重构 (K={n_harmonics})', color='red', linestyle='--')
    ax.set_title("基函数编码器验证 (Encoder Verification)", fontsize=12)
    ax.legend()
    ax.set_xlabel("Time")
    ax.set_ylabel("Temperature Value")

    plt.show()