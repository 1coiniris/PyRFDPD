"""KFCNNVP 的幅相核。全局 LS 和 Adam 训练见 KFCNN_base.py。"""

import torch
import torch.nn as nn

from Model.KFC_NN import ComplexReadout
from Model.KFCNN_base import KFCNNBase, ridge


class KFCNNVP(KFCNNBase):
    use_whitening = True

    def __init__(self, layer_dims=None, layer_dims_phase=None, K=3, M=80, M2=15,
                 activation="Tanh", alpha=1e-5, *, linear_memory=False, power=None,
                 amp_hidden=(8, 8), phase_hidden=12):
        super().__init__()
        self.name = 'KFCNNVP'
        self.M = M
        self.M2 = M2
        self.K = K
        self.alpha = alpha
        self.activation = activation
        self.linear_memory = linear_memory  # 是否拼接 M+1 个线性记忆项
        # 显式给出首层宽度时，M+1 表示仅包络，2(M+1) 表示包络和功率。
        if power is None:
            power = layer_dims is None or layer_dims[0] == 2 * (M + 1)
        self.power = power
        amp_size = 2 * (M + 1) if power else M + 1
        self.whitening = False              # 只在训练时使用，训练结束后合并到第一层

        # 幅度网络输出 P 个实数，相位网络输出 P 对 I/Q
        P = (M2 + 1) * K
        # 兼容旧权重中只记录隐层宽度的配置
        if layer_dims is None:
            layer_dims = [amp_size, *amp_hidden, P]
        if layer_dims_phase is None:
            layer_dims_phase = [2 * (M + 1), phase_hidden, 2 * P]

        if M < 0 or M2 < 0 or K < 1:
            raise ValueError('请检查 M、M2 和 K')
        if len(layer_dims) < 2 or layer_dims[0] != amp_size or layer_dims[-1] != P:
            raise ValueError(f'幅度网络输入应为 {amp_size}，输出应为 {P}')
        if len(layer_dims_phase) < 2 or layer_dims_phase[0] != 2 * (M + 1) or layer_dims_phase[-1] != 2 * P:
            raise ValueError(f'相位网络输入应为 {2 * (M + 1)}，输出应为 {2 * P}')
        self.layer_dims = list(layer_dims)
        self.layer_dims_phase = list(layer_dims_phase)

        act = {'ReLU': nn.ReLU, 'Tanh': nn.Tanh, 'GELU': nn.GELU}
        if activation not in act:
            raise ValueError(f'不支持的激活函数 {activation}')

        # 1. 幅度网络，最后一层不加激活函数
        self.DVR_layers = nn.Sequential()
        for index, (in_dim, out_dim) in enumerate(zip(layer_dims[:-1], layer_dims[1:])):
            self.DVR_layers.add_module("linear " + str(index), nn.Linear(in_dim, out_dim).double())
            if index < len(layer_dims) - 2:
                self.DVR_layers.add_module("actFunc " + str(index), act[activation]())

        # 2. 相位网络，实部和虚部交替排列
        self.phase_layers = nn.Sequential()
        for index, (in_dim, out_dim) in enumerate(zip(layer_dims_phase[:-1], layer_dims_phase[1:])):
            self.phase_layers.add_module("linear " + str(index), nn.Linear(in_dim, out_dim).double())
            if index < len(layer_dims_phase) - 2:
                self.phase_layers.add_module("actFunc " + str(index), act[activation]())

        # 3. 复数输出层，系数由最小二乘求解，不参与梯度更新
        if self.linear_memory:
            P += M + 1
        self.linear = ComplexReadout(P)
        self.linear.requires_grad_(False)

    def forward(self, x_window, coef=None):
        """输入复数记忆窗口 [N, M+1]，返回与 KFCNN 一致的 [N, 2] 实部和虚部。"""
        if coef is None:
            KFC_out_full = self.get_basis(x_window)
            y_pred = self.linear(KFC_out_full)
        else:
            y_pred = self.DVR_NN_v(x_window, coef)
        return torch.view_as_real(y_pred)

    def get_basis(self, x_window):
        """由 [x(n-M), ..., x(n)] 构造复数核矩阵，每行对应一个输出样本。"""
        amplitude, phase, r = self.get_factors(x_window)
        basis = amplitude * phase * torch.conj(r).reshape(-1, 1)
        # 默认只保留幅相乘积核。linear_memory=True 时拼接原始延迟项。
        if self.linear_memory:
            basis = torch.cat((basis, x_window), dim=1)
        return basis

    def amplitude_input(self, amplitude):
        """保留所有一次项，有需要时将对应的二次项拼在后面。"""
        if self.power:
            return torch.cat((amplitude, amplitude.square()), dim=1)
        return amplitude

    def get_factors(self, x_window):
        """幅度函数和归一化坐标下的复相位函数。"""
        N = len(x_window)
        P = (self.M2 + 1) * self.K

        # 1. 相位归一化，以当前时刻 x(n) 为相位参考
        X_norm, r, X_amp = self.phase_normalization(x_window)
        X_amp = self.amplitude_input(X_amp)

        # 2. 训练时白化。推理时该变换已合并到网络首层
        if self.whitening:
            X_amp = (X_amp - self.amp_mean) @ self.amp_whitener
            X_norm = X_norm @ self.phase_whitener

        # 3. 幅度网络 [N, M+1] 或 [N, 2*(M+1)] -> [N, P]
        DVR_amp = self.DVR_layers(X_amp)
        DVR_core = torch.abs(DVR_amp)

        # 4. 相位网络 [N, 2*(M+1)] -> [N, 2*P] -> [N, P] 复数
        X_norm_real = torch.view_as_real(X_norm).reshape(N, -1)
        Phase_out_real = self.phase_layers(X_norm_real)
        Phase_out_norm = torch.view_as_complex(Phase_out_real.reshape(N, P, 2))

        return DVR_core, Phase_out_norm, r

    # -------------------- 白化处理 --------------------
    @torch.no_grad()
    def init_whitening(self, X_train):
        X_norm, _, X_amp = self.phase_normalization(X_train)
        X_amp = self.amplitude_input(X_amp)
        self.amp_mean = X_amp.mean(dim=0)
        self.amp_whitener = _whitener(X_amp - self.amp_mean)
        self.phase_whitener = _whitener(X_norm)
        self.whitening = True

    @torch.no_grad()
    def merge_whitening(self):
        """把输入变换 (x - mean) @ W 合并到第一个全连接层的权重和偏置。"""
        amp_layer = self.DVR_layers[0]
        amp_layer.weight.copy_(amp_layer.weight @ self.amp_whitener.T)
        amp_layer.bias.sub_(amp_layer.weight @ self.amp_mean)

        phase_layer = self.phase_layers[0]
        W_phase = _iq_matrix(self.phase_whitener)
        phase_layer.weight.copy_(phase_layer.weight @ W_phase.T)
        self.whitening = False

    # -------------------- 复数输出层与权重保存 --------------------
    @property
    def coef(self):
        return torch.complex(self.linear.weight[0], self.linear.weight[1])

    @coef.setter
    @torch.no_grad()
    def coef(self, value):
        self.linear.weight[0].copy_(value.real)
        self.linear.weight[1].copy_(value.imag)

    def save_checkpoint(self, model_path, signal, seed, epochs, stats):
        if signal is None:
            # 与原版 KFCNN 一致，可直接用 load_state_dict(torch.load(model_path)) 加载
            torch.save(self.state_dict(), model_path)
            return
        config = dict(layer_dims=self.layer_dims, layer_dims_phase=self.layer_dims_phase,
                      K=self.K, M=self.M, M2=self.M2, activation=self.activation, alpha=self.alpha,
                      linear_memory=self.linear_memory, power=self.power)
        torch.save(dict(config=config, state_dict=self.state_dict(), signal=signal,
                        seed=seed, steps=epochs, alpha=self.alpha, **stats), model_path)

    @classmethod
    def load_checkpoint(cls, model_path, signal):
        saved = torch.load(model_path, map_location='cpu', weights_only=True)
        if saved['signal'] != signal:
            raise ValueError(f"权重信号 {saved['signal']} 与当前信号 {signal} 不一致")
        config = saved['config']
        if 'smooth' in config or 'layer_dims' not in config:
            # 仅在重放旧实验时保留旧权重对应的输入和激活。
            return _load_legacy(saved)
        model = cls(**config)
        model.load_state_dict(saved['state_dict'])
        return model.eval()

    def fit(self, x, y, *, steps=1000, learning_rate=0.001, alpha=None,
            whiten=True, logger=None):
        if alpha is not None:
            self.alpha = alpha
        return self.model_train(x, y, None, logger, para=[learning_rate, steps], whiten=whiten)


def _load_legacy(saved):
    """只用于旧版 .pt 的推理，避免改变历史模型的输出。"""
    config = dict(saved['config'])
    smooth = config.pop('smooth', 1e-3)
    power_only = config.pop('power', True)
    config.setdefault('linear_memory', True)

    class LegacyModel(KFCNNVP):
        def amplitude_input(self, amplitude):
            return amplitude.square() if power_only else amplitude

    class LegacyMagnitude(nn.Module):
        def forward(self, z):
            return torch.sqrt(z.square() + smooth)

    model = LegacyModel(**config, power=False)
    model.load_state_dict(saved['state_dict'])
    model.power = power_only
    if smooth:
        model.DVR_layers.add_module('legacy_magnitude', LegacyMagnitude())
    return model.eval()


def _whitener(x):
    """各特征方向乘以 1/sqrt(特征值 + 1e-5)，小特征值方向只做有限放大。"""
    covariance = x.conj().T @ x / len(x)
    values, vectors = torch.linalg.eigh(covariance)
    scale = (values.clamp_min(0) + 1e-5).rsqrt()
    return (vectors * scale) @ vectors.conj().T


def _iq_matrix(matrix):
    """每个复数 a+jb 对应实矩阵 [[a,b],[-b,a]]，用于交替排列的 I/Q 行向量。"""
    real, imag = matrix.real, matrix.imag
    size = len(matrix)
    result = real.new_empty(2 * size, 2 * size)
    result[0::2, 0::2] = real
    result[0::2, 1::2] = imag
    result[1::2, 0::2] = -imag
    result[1::2, 1::2] = real
    return result
