import numpy as np
import pandas as pd

import torch
import pywt
from scipy.interpolate import BSpline
from numpy.polynomial.chebyshev import chebvander

# 基函数变换模块（曲线基函数变换）
class CurveBasisTransformer:
    def __init__(self, basis_type='poly', normalize=True, **kwargs):
        """
        basis_type: 'polynomial', 'fourier', 'wavelet', 'bspline', 'chebyshev', 'hybrid'
        normalize: 是否归一化系数
        kwargs: 基函数参数
            - For single basis: (degree, n_basis, wavelet_name, level, ...)
            - For hybrid: {'hybrid_bases': [{'type': 'chebyshev', 'params': {'degree': 5}}, ...]}
        """
        self.basis_type = basis_type
        self.params = kwargs
        self.normalize = normalize
        self.coeffs_mean = None
        self.coeffs_std = None
        self.last_length = None
        self.last_basis_matrix = None
        self.wavelet_shapes = None
        self.bspline_t = None
        self.bspline_degree = None
        self.hybrid_coeff_ranges = None
        self.hybrid_basis_matrices = None
        self._debug_printed = False  # 标志变量，用于控制调试信息只输出一次

    def transform(self, mode='decompose', y=None, coeffs=None, return_tensor=False):
        if mode == 'decompose':
            return self._decompose(y, return_tensor)
        elif mode == 'reconstruct':
            return self._reconstruct(coeffs)
        else:
            raise ValueError(f"Unknown mode: {mode}")

    def _decompose(self, y, return_tensor=False):
        if y is None:
            raise ValueError("y must be provided for decomposition")

        if isinstance(y, torch.Tensor):
            y = y.detach().cpu().numpy()
        y = np.asarray(y)
        if y.ndim == 1:
            y = y[None, :]
        batch, N = y.shape
        self.last_length = N
        x = np.arange(N)
        coeff_list = []

        for i in range(batch):
            yi = y[i]
            if self.basis_type == 'hybrid':
                hybrid_bases = self.params.get('hybrid_bases', [])
                if not hybrid_bases:
                    raise ValueError("hybrid_bases must be provided for hybrid basis")
                matrix_bases = [b for b in hybrid_bases if b.get('type') != 'wavelet']
                wavelet_bases = [b for b in hybrid_bases if b.get('type') == 'wavelet']
                if len(wavelet_bases) > 1:
                    raise ValueError("Only one wavelet basis allowed in hybrid")

                # Build matrices for matrix-based bases
                Phi_list = []
                dim_list = []
                for basis in matrix_bases:
                    basis_type = basis.get('type')
                    basis_params = basis.get('params', {})
                    if basis_type == 'polynomial':
                        degree = basis_params.get('degree', 5)
                        Phi = np.vander(x, degree + 1, increasing=True)   # Phi_shape: (N, degree + 1)
                    elif basis_type == 'fourier':
                        n_harm = basis_params.get('n_harmonics', 5)
                        Phi = [np.ones(N)]
                        for k in range(1, n_harm + 1):
                            Phi.append(np.sin(2 * np.pi * k * x / N))
                            Phi.append(np.cos(2 * np.pi * k * x / N))
                        Phi = np.column_stack(Phi)
                    elif basis_type == 'bspline':
                        n_basis = basis_params.get('n_basis', 15)
                        degree = basis_params.get('degree', 3)
                        n_internal = n_basis - (degree + 1)
                        if n_internal < 0:
                            raise ValueError('n_basis too small for degree')
                        internal = np.linspace(0, N - 1, n_internal + 2)[1:-1] if n_internal > 0 else np.array([])
                        t = np.concatenate((np.repeat(0.0, degree + 1), internal, np.repeat(N - 1.0, degree + 1)))
                        B = np.zeros((N, n_basis))
                        for j in range(n_basis):
                            c_j = np.zeros(n_basis)
                            c_j[j] = 1.0
                            spline_j = BSpline(t, c_j, degree, extrapolate=False)
                            B[:, j] = spline_j(x)
                        Phi = B
                        if i == 0:
                            self.bspline_t = t
                            self.bspline_degree = degree
                    elif basis_type == 'chebyshev':
                        degree = basis_params.get('degree', 5)
                        x_norm = 2 * (x / (N - 1)) - 1 if N > 1 else np.zeros(N)
                        Phi = chebvander(x_norm, degree)
                    else:
                        raise ValueError(f"Unknown matrix basis type in hybrid: {basis_type}")
                    Phi_list.append(Phi)
                    dim_list.append(Phi.shape[1])

                # Joint fit for matrix-based
                c_matrix = []
                if Phi_list:
                    Phi_hybrid = np.column_stack(Phi_list) # Phi_hybrid_shape: (N, sum(dim_list))
                    c_hybrid, _, _, _ = np.linalg.lstsq(Phi_hybrid, yi, rcond=None)
                    idx = 0
                    for dim in dim_list:
                        c_matrix.append(c_hybrid[idx:idx + dim])
                        idx += dim
                    y_fit_matrix = Phi_hybrid @ c_hybrid
                    if i == 0:
                        self.hybrid_basis_matrices = Phi_list
                else:
                    y_fit_matrix = np.zeros(N)
                    self.hybrid_basis_matrices = []

                # Wavelet on residual
                c_wavelet = []
                if wavelet_bases:
                    basis = wavelet_bases[0]
                    basis_params = basis.get('params', {})
                    wavelet = basis_params.get('wavelet_name', 'db8')
                    level = basis_params.get('level', 6)
                    max_level = pywt.dwt_max_level(N, pywt.Wavelet(wavelet).dec_len)
                    level = min(level, 6)  #
                    if level < 1:
                        raise ValueError(f"Signal length {N} too short for wavelet {wavelet}")
                    
                    residual = yi - y_fit_matrix  # residual_shape: (N,)
                    c_list = pywt.wavedec(residual, wavelet=wavelet, level=level, mode='symmetric')
                    if i == 0:
                        self.wavelet_shapes = [arr.shape for arr in c_list]
                        print(f"Wavelet shapes: {self.wavelet_shapes}")
                        print(f"Wavelet coeff length: {sum(np.prod(s) for s in self.wavelet_shapes)}")
                    
                    c_wavelet = [np.concatenate([arr.flatten() for arr in c_list])]

                # Combine coefficients
                c_all = c_matrix + c_wavelet
                c = np.concatenate(c_all) if c_all else np.array([])

                # Compute ranges
                if i == 0:
                    coeff_ranges = []
                    idx = 0
                    for cc in c_all:
                        size = len(cc)
                        coeff_ranges.append((idx, idx + size))
                        idx += size
                    self.hybrid_coeff_ranges = coeff_ranges
                    print(f"Hybrid coeff ranges: {self.hybrid_coeff_ranges}")
                    print(f"Total coeff length: {len(c)}")

            else:
                # Single basis logic (unchanged)
                if self.basis_type == 'polynomial':
                    degree = self.params.get('degree', 5)
                    Phi = np.vander(x, degree + 1, increasing=True)
                    c, _, _, _ = np.linalg.lstsq(Phi, yi, rcond=None)
                    self.last_basis_matrix = Phi
                elif self.basis_type == 'fourier':
                    n_harm = self.params.get('n_harmonics', 5)
                    Phi = [np.ones(N)]
                    for k in range(1, n_harm + 1):
                        Phi.append(np.sin(2 * np.pi * k * x / N))
                        Phi.append(np.cos(2 * np.pi * k * x / N))
                    Phi = np.column_stack(Phi)
                    c, _, _, _ = np.linalg.lstsq(Phi, yi, rcond=None)
                    self.last_basis_matrix = Phi
                elif self.basis_type == 'wavelet':
                    wavelet = self.params.get('wavelet_name', 'db8')
                    level = self.params.get('level', 6)
                    max_level = pywt.dwt_max_level(N, pywt.Wavelet(wavelet).dec_len)
                    level = min(level, 6)  # 
                    if level < 1:
                        raise ValueError(f"Signal length {N} too short for wavelet {wavelet}")
                    c_list = pywt.wavedec(yi, wavelet=wavelet, level=level, mode='symmetric')
                    if i == 0:
                        self.wavelet_shapes = [arr.shape for arr in c_list]
                        print(f"Wavelet shapes: {self.wavelet_shapes}")
                        print(f"Wavelet coeff length: {sum(np.prod(s) for s in self.wavelet_shapes)}")
                    c = np.concatenate([arr.flatten() for arr in c_list])
                elif self.basis_type == 'bspline':
                    n_basis = self.params.get('n_basis', 15)
                    degree = self.params.get('degree', 3)
                    n_internal = n_basis - (degree + 1)
                    if n_internal < 0:
                        raise ValueError('n_basis too small for degree')
                    internal = np.linspace(0, N - 1, n_internal + 2)[1:-1] if n_internal > 0 else np.array([])
                    t = np.concatenate((np.repeat(0.0, degree + 1), internal, np.repeat(N - 1.0, degree + 1)))
                    B = np.zeros((N, n_basis))
                    for j in range(n_basis):
                        c_j = np.zeros(n_basis)
                        c_j[j] = 1.0
                        spline_j = BSpline(t, c_j, degree, extrapolate=False)
                        B[:, j] = spline_j(x)
                    c, _, _, _ = np.linalg.lstsq(B, yi, rcond=None)
                    self.last_basis_matrix = B
                    self.bspline_t = t
                    self.bspline_degree = degree
                elif self.basis_type == 'chebyshev':
                    degree = self.params.get('degree', 5)
                    x_norm = 2 * (x / (N - 1)) - 1 if N > 1 else np.zeros(N)
                    Phi = chebvander(x_norm, degree)
                    c, _, _, _ = np.linalg.lstsq(Phi, yi, rcond=None)
                    self.last_basis_matrix = Phi
                else:
                    raise ValueError(f"Unknown basis type: {self.basis_type}")

            coeff_list.append(c)

        # Normalization: compute statistics on all coefficients, then normalize
        if self.normalize:
            coeffs_out = np.stack(coeff_list, axis=0)
            if self.coeffs_mean is None:
                # Compute global statistics across all samples
                self.coeffs_mean = coeffs_out.mean()
                self.coeffs_std = coeffs_out.std() + 1e-8
            # Normalize all coefficients using global statistics
            coeffs_out = (coeffs_out - self.coeffs_mean) / self.coeffs_std
        else:
            coeffs_out = np.stack(coeff_list, axis=0)
        if return_tensor:
            return torch.tensor(coeffs_out, dtype=torch.float32)
        else:
            return coeffs_out

    def _reconstruct(self, coeffs):
        if coeffs is None:
            raise ValueError("coeffs must be provided for reconstruction")
        if isinstance(coeffs, torch.Tensor):
            coeffs = coeffs.detach().cpu().numpy()
        if coeffs.ndim == 1:
            coeffs = coeffs[None, :]

        batch = coeffs.shape[0]
        y_list = []

        for i in range(batch):
            c = coeffs[i]
            expected_total_length = self.hybrid_coeff_ranges[-1][1] if self.basis_type == 'hybrid' else len(c)
            if len(c) < expected_total_length:
                raise ValueError(f"Input coeffs length {len(c)} is less than expected {expected_total_length}")
            if self.normalize:
                c = c * self.coeffs_std + self.coeffs_mean

            if self.basis_type == 'hybrid':
                hybrid_bases = self.params.get('hybrid_bases', [])
                if not hybrid_bases or not self.hybrid_coeff_ranges:
                    raise ValueError("Hybrid bases or coeff ranges not properly initialized")
                # Reorder bases to match decomposition order: matrix_bases first, then wavelet
                matrix_bases = [b for b in hybrid_bases if b.get('type') != 'wavelet']
                wavelet_bases = [b for b in hybrid_bases if b.get('type') == 'wavelet']
                ordered_bases = matrix_bases + wavelet_bases  # Match c_matrix + c_wavelet
                
                # 只在第一次输出调试信息
                # 兼容从旧版本 pickle 加载的对象（可能没有 _debug_printed 属性）
                if not getattr(self, '_debug_printed', False):
                    print(f"Ordered bases: {[b['type'] for b in ordered_bases]}")  # Debug
                    for j, (basis, (start, end)) in enumerate(zip(ordered_bases, self.hybrid_coeff_ranges)):
                        basis_type = basis.get('type')
                        expected_length = end - start
                        print(f"Basis {basis_type}, coeff range: ({start}, {end}), length: {expected_length}, expected: {expected_length}")
                    self._debug_printed = True
                
                y_hat = np.zeros(self.last_length)
                matrix_idx = 0
                
                for j, (basis, (start, end)) in enumerate(zip(ordered_bases, self.hybrid_coeff_ranges)):
                    c_j = c[start:end]
                    basis_type = basis.get('type')
                    basis_params = basis.get('params', {})
                    expected_length = end - start
                    
                    if len(c_j) != expected_length:
                        raise ValueError(f"Basis {basis_type} coefficient length {len(c_j)} does not match expected {expected_length}")
                    if basis_type in ['polynomial', 'fourier', 'bspline', 'chebyshev']:
                        if matrix_idx >= len(self.hybrid_basis_matrices):
                            raise ValueError(f"Matrix index {matrix_idx} out of range for basis {basis_type}")
                        y_hat += self.hybrid_basis_matrices[matrix_idx] @ c_j
                        matrix_idx += 1
                    elif basis_type == 'wavelet':
                        shapes = self.wavelet_shapes
                        if shapes is None:
                            raise ValueError("Wavelet shapes not initialized")
                        expected_wavelet_length = sum(np.prod(shape) for shape in shapes)
                        if len(c_j) != expected_wavelet_length:
                            raise ValueError(f"Wavelet coefficient length {len(c_j)} does not match expected {expected_wavelet_length}")
                        
                        idx = 0
                        c_list = []
                        for shape in shapes:
                            size = np.prod(shape)
                            try:
                                arr = c_j[idx:idx + size].reshape(shape)
                            except ValueError as e:
                                raise ValueError(f"Cannot reshape wavelet coefficients of size {len(c_j[idx:idx + size])} into shape {shape}: {str(e)}")
                            c_list.append(arr)
                            idx += size
                        wavelet = basis_params.get('wavelet_name', 'db8')
                        y_hat_j = pywt.waverec(c_list, wavelet=wavelet, mode='symmetric')
                        # Ensure output length matches input length
                        if len(y_hat_j) > self.last_length:
                            y_hat += y_hat_j[:self.last_length]
                        elif len(y_hat_j) < self.last_length:
                            # Pad with zeros if reconstruction is shorter (shouldn't happen, but safe)
                            y_hat_j_padded = np.pad(y_hat_j, (0, self.last_length - len(y_hat_j)), mode='constant')
                            y_hat += y_hat_j_padded
                        else:
                            y_hat += y_hat_j
                    else:
                        raise ValueError(f"Unknown basis type in hybrid: {basis_type}")
            else:
                if self.basis_type in ['polynomial', 'fourier', 'bspline', 'chebyshev']:
                    y_hat = self.last_basis_matrix @ c
                elif self.basis_type == 'wavelet':
                    shapes = self.wavelet_shapes
                    if shapes is None:
                        raise ValueError("Wavelet shapes not initialized")
                    expected_length = sum(np.prod(shape) for shape in shapes)
                    if len(c) != expected_length:
                        raise ValueError(f"Wavelet coefficient length {len(c)} does not match expected {expected_length}")
                    idx = 0
                    c_list = []
                    for shape in shapes:
                        size = np.prod(shape)
                        try:
                            arr = c[idx:idx + size].reshape(shape)
                        except ValueError as e:
                            raise ValueError(f"Cannot reshape wavelet coefficients of size {len(c[idx:idx + size])} into shape {shape}: {str(e)}")
                        c_list.append(arr)
                        idx += size
                    wavelet = self.params.get('wavelet_name', 'db8')  # Use same default as decomposition
                    y_hat = pywt.waverec(c_list, wavelet=wavelet, mode='symmetric')
                    # Ensure output length matches input length
                    if len(y_hat) > self.last_length:
                        y_hat = y_hat[:self.last_length]
                    elif len(y_hat) < self.last_length:
                        # Pad with zeros if reconstruction is shorter (shouldn't happen, but safe)
                        y_hat = np.pad(y_hat, (0, self.last_length - len(y_hat)), mode='constant')
                else:
                    raise ValueError(f"Unknown basis type: {self.basis_type}")

            y_list.append(y_hat)

        return torch.tensor(np.stack(y_list, axis=0), dtype=torch.float32)




def build_yearly_curves(df,
                        strategies=None,
                        group_keys=['site', 'year'],
                        curve_key='temp_avg',
                        default_strategy='array'):
    """
    将日度数据转换为年度样本，每列可自定义处理方式。
    Parameters
    ----------
    df : DataFrame 原始数据，包含至少 group_keys + 时间序列列。
    group_keys : list
        分组键（默认 ['site', 'year']）。
    strategies : dict
        每个字段的处理策略，格式如：
        {   'temp_avg': 'array',                   # 保留数组
            'humidity': np.mean,                   # 按年平均
            'wind_speed': lambda x: np.std(x),     # 标准差
            'region': 'first'                      # 取第一个值
        }
    default_strategy : str or callable
        默认策略（未在 strategies 中指定的字段使用），
        可取 'array' / 'first' / np.mean 等。

    Returns
    -------
    grouped_df : DataFrame 每个样本一行，包含 [group_keys + 各字段处理结果]
    """

    if strategies is None:
        strategies = {}
    
    # 确保输入按时间排序（方便 array 提取）
    sort_cols = group_keys + [c for c in ['date'] if c in df.columns]
    df = df.sort_values(sort_cols)

    def process_group(g):
        record = {}
        for col in df.columns:
            if col in group_keys:
                continue
            strat = strategies.get(col, default_strategy)

            if strat == 'array':
                record[col] = g[col].values
            elif strat == 'first':
                record[col] = g[col].iloc[0]
            elif callable(strat):
                record[col] = strat(g[col].dropna().values)
            else:
                raise ValueError(f"Unsupported strategy for {col}: {strat}")
        return pd.Series(record)

    grouped = df.groupby(group_keys).apply(process_group).reset_index()
    curve_y = np.stack(grouped[curve_key].to_numpy())
    
    return grouped, curve_y







if __name__ == '__main__':

    N = 365
    df = pd.read_csv('data_vaild.csv')
    df = df[['site','date','temp_avg','year', 'altitude', 'precipitation']]
    
    df_sample, y_batch= build_yearly_curves(df, strategies={'precipitation': np.mean, 'altitude': 'first'})
    print('样本变量：', df_sample.columns)
    print("样本量：", y_batch.shape)

    # 小波分解
    transformer = CurveBasisTransformer(basis_type='wavelet', wavelet_name='db8', level=6, normalize=True)
    c_batch = transformer.transform(mode='decompose', y=y_batch)
    print("系数格式:", c_batch.shape)  # [batch_size, coeff_dim]
    y_hat_batch = transformer.transform(mode='reconstruct', coeffs=c_batch)
    print("重构曲线格式:", y_hat_batch.shape)  # [batch_size, 365]
    
    # Bspline分解
    transformer = CurveBasisTransformer(basis_type='bspline', n_basis=150, degree=20, normalize=True)
    c_batch = transformer.transform(mode='decompose', y=y_batch)
    y_hat_batch = transformer.transform(mode='reconstruct', coeffs=c_batch)
    
    
    # 可视化
    import matplotlib.pyplot as plt

    sample_size = 5
    # 可视化，每条曲线一个子图
    fig, axes = plt.subplots(sample_size, 1, figsize=(12, 3 * sample_size), sharex=True)
    for i in range(sample_size):
        index = i+np.random.randint(100)
        axes[i].plot(np.arange(N), y_batch[index], label='Original', color='blue')
        axes[i].plot(np.arange(N), y_hat_batch[index].numpy(), label='Reconstructed', color='red', linestyle='--')
        axes[i].set_title(f'Station {df_sample.iloc[index]["site"]}')
        axes[i].legend()
        axes[i].grid(True)

    plt.xlabel('Day')
    plt.tight_layout()
    plt.show()