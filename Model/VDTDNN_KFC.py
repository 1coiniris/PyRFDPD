# -*- coding: utf-8 -*-
"""
VDTDNN_KFC
==========

VDTDNN 的 "KFC 化" 版本：把原来的输出层（对 I/Q 的实线性组合）替换为
**核函数 + 线性参数（LIP）** 形式：

1) 用前馈神经网络从记忆窗口的包络特征生成一组实函数 A_i(n)（每个记忆抽头一个）；
2) 乘 cos/sin 恢复相位，得到复数核函数::

       phi_i(n) = A_i(n) * ( cos(theta_i) + j*sin(theta_i) )
                = A_i(n) * exp(j*theta_i(n)),   theta_i = angle(x(n-i))

3) 输出为核函数的线性加权::

       y(n) = sum_i coef_i * phi_i(n)

   其中 coef 用复数最小二乘（LS）求解（DVR_NN_e），网络训练时最后若干 epoch
   也会切换到该 LS 系数（与 DVRNN/KFCNN 的训练方式一致）。

输入特征与 VDTDNN 相同：窗口幅度 |x(n-i)| 的 1..K 次幂拼接。
``layer_dims`` 约定：[K*(M+1), hidden..., M+1]（最后一维 = 每个抽头一个幅度函数）。
注意 ``get_basis`` 会把 create_memory_seq 的窗口（[x(n-M),...,x(n)]）翻转为
``[x(n),...,x(n-M)]``，保证第 i 列核函数严格使用 x(n-i)（delay=i）。

与 KernelExport 兼容的接口：`get_basis(x_window)` 返回复数核矩阵 (batch, M+1)，
`DVR_NN_e` 提复数系数，`DVR_NN_v` 返回 X @ coef。
"""

import time

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

import Model.volterra_nn as volterra_nn
from function import Function_Calculate as cal


class VDTDNN_KFC(nn.Module):
    """VDTDNN + 核函数生成 + 复数 LS 线性组合。"""

    def __init__(self, layer_dims, M, K=1, activation="ReLU"):
        super().__init__()
        self.name = 'VDTDNN_KFC'
        self.M = int(M)
        self.K = int(K)
        self.activation = activation
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        assert int(layer_dims[0]) == self.K * (self.M + 1), (
            f'layer_dims[0] 应为 K*(M+1)={self.K * (self.M + 1)}，收到 {layer_dims[0]}')
        assert int(layer_dims[-1]) == self.M + 1, (
            f'layer_dims[-1] 应为 M+1={self.M + 1}（每个记忆抽头一个幅度函数），收到 {layer_dims[-1]}')
        self.P = self.M + 1          # 核函数个数 P
        self.layer_dims = [int(v) for v in layer_dims]

        # 前馈网络：包络特征 -> 每个抽头的幅度函数 A_i(n)
        self.amp_layers = nn.Sequential()
        for index, (in_dim, out_dim) in enumerate(zip(layer_dims[:-1], layer_dims[1:])):
            self.amp_layers.add_module(f"linear {index}", nn.Linear(int(in_dim), int(out_dim)).double())
            if activation == "ReLU":
                self.amp_layers.add_module(f"actFunc {index}", nn.ReLU())
            elif activation == "Tanh":
                self.amp_layers.add_module(f"actFunc {index}", nn.Tanh())
            elif activation == "Sigmoid":
                self.amp_layers.add_module(f"actFunc {index}", nn.Sigmoid())
            elif activation == "GELU":
                self.amp_layers.add_module(f"actFunc {index}", nn.GELU())
            elif activation == "None":
                pass
            else:
                raise ValueError(f'不支持的 activation: {activation}')

        # 与 DVRNN/KFCNN 对齐的实值输出层（仅用于 forward(coef=None) 的独立前向/联合训练基线）
        self.linear = nn.Linear(2 * self.P, 2, bias=False).double()

    # ------------------------------------------------------------------
    # 特征 / 核函数
    # ------------------------------------------------------------------
    def envelope_features(self, x_window):
        """输入特征：|x(n-i)|^1 .. |x(n-i)|^K 拼接，shape=(batch, K*(M+1))。"""
        A = torch.abs(x_window)                       # (batch, M+1)
        feats = [A]
        for k in range(2, self.K + 1):
            feats.append(A ** k)
        return torch.cat(feats, dim=1)

    def get_basis(self, x_window):
        """核函数矩阵 X (batch, M+1, complex)。

        ``x_window`` 来自 ``create_memory_seq``，列顺序为
        ``[x(n-M), ..., x(n)]``（最老 → 最新）。内部先翻转为
        ``[x(n), ..., x(n-M)]``，使第 i 列严格对应延迟 i::

            X[:, i] = A_i(n) * exp(j*theta(n-i))

        这样 ``mem_delay=i``/表达式 ``A_net(i)·e^(jθ(n-i))`` 与实际核函数一致。
        """
        x_seq = torch.flip(x_window, dims=[1])        # 列 i -> x(n-i)
        feats = self.envelope_features(x_seq).to(torch.float64)
        A = self.amp_layers(feats)                    # (batch, M+1) 实函数 A_i(n)
        theta = torch.angle(x_seq)                    # (batch, M+1) 各抽头相位
        re = A * torch.cos(theta)                     # I 路
        im = A * torch.sin(theta)                     # Q 路
        return torch.complex(re, im)                  # (batch, M+1)

    # ------------------------------------------------------------------
    # 复数 LS 系数
    # ------------------------------------------------------------------
    def DVR_NN_e(self, x_window, y, alpha=1e-3, pri=0):
        """由基函数矩阵 X 与目标 y 求复数最小二乘系数 coef（含 L2 正则）。"""
        X = self.get_basis(x_window)
        np_X = X.detach().cpu().numpy()
        np_y = y.detach().cpu().numpy()
        np_XH = np.conjugate(np_X.T)
        np_coef = np.linalg.pinv(np_XH @ np_X + alpha * np.eye(np_X.shape[1])) @ np_XH @ np_y
        coef = torch.from_numpy(np_coef).to(self.device)
        self.coef = coef
        if pri == 1:
            y_model = (X @ coef).detach().cpu().numpy()
            nmse = cal.nmse(np_y, y_model)
            print(f"train NMSE: {nmse:.3f} dB")
        return coef

    def DVR_NN_v(self, x_window, coef):
        """给定系数，线性组合得到复数输出 y = X @ coef。"""
        X = self.get_basis(x_window)
        return X @ coef

    # ------------------------------------------------------------------
    def forward(self, x_window, coef=None):
        if coef is None:
            X = self.get_basis(x_window)
            Xr = torch.view_as_real(X).reshape(len(X), -1)
            y_pred = self.linear(Xr)
        else:
            y = self.DVR_NN_v(x_window, coef)
            y_pred = torch.view_as_real(y.contiguous())
        return y_pred

    # ------------------------------------------------------------------
    # 训练（与 DVRNN/KFCNN 相同的 LS 辅助训练流程）
    # ------------------------------------------------------------------
    def model_train(self, x, y, model_path, logger=None, total_train=1,
                    para=(0.001, 150, 512, 1e-5, 1000)):
        learning_rate = para[0]
        epochs = int(para[1])
        batch_size = int(para[2])
        alpha = para[3] if len(para) > 3 else 1e-5
        LS_step = int(para[4]) if len(para) > 4 else 1000
        device = self.device

        if total_train == 0:
            optimizer = optim.Adam(self.linear.parameters(), lr=learning_rate)
        else:
            optimizer = optim.Adam(self.parameters(), lr=learning_rate)
        criterion = nn.MSELoss()

        X_train, X_val, Y_train, Y_val = self.create_dataset(x, y)
        train_loader = DataLoader(TensorDataset(X_train, Y_train),
                                  batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(TensorDataset(X_val, Y_val),
                                batch_size=batch_size, shuffle=True)
        x_train_coef = X_train.to(device)
        y_train_coef = Y_train.to(device)

        if logger is not None:
            logger.info('------------------------Training-------------------------------')
        best_metric = float('inf')
        best_model_state = None
        start_time = time.time()

        for epoch in range(epochs):
            self.train()
            train_loss_total = 0.0
            for inputs, targets in tqdm(train_loader):
                optimizer.zero_grad()
                batch_x_signal = inputs.to(device).to(torch.complex128)
                targets = targets.to(device)
                targets_real = torch.view_as_real(targets)
                if epochs - epoch <= LS_step:
                    coef = self.DVR_NN_e(x_train_coef, y_train_coef, alpha)
                    outputs = self(batch_x_signal, coef)
                else:
                    outputs = self(batch_x_signal)
                loss = criterion(outputs, targets_real)
                loss.backward()
                optimizer.step()
                train_loss_total += loss.item()

            self.eval()
            val_loss_total = 0.0
            with torch.no_grad():
                for inputs, targets in tqdm(val_loader):
                    batch_x_signal = inputs.to(device).to(torch.complex128)
                    targets = targets.to(device)
                    targets_real = torch.view_as_real(targets)
                    if epochs - epoch <= LS_step:
                        val_outputs = self(batch_x_signal, coef)
                    else:
                        val_outputs = self(batch_x_signal)
                    val_loss_total += criterion(val_outputs, targets_real).item()

            avg_train_loss = train_loss_total / len(train_loader)
            avg_val_loss = val_loss_total / len(val_loader)
            save = 0
            if avg_val_loss < best_metric:
                best_metric = avg_val_loss
                best_model_state = self.state_dict()
                save = 1
                torch.save(best_model_state, model_path)
            if logger is not None:
                logger.info(f'Epoch {epoch + 1:03} | Train Loss: {avg_train_loss:.7f} | '
                            f'Val Loss: {avg_val_loss:.7f} | save:{save}')

        if best_model_state is None:
            best_model_state = self.state_dict()
            torch.save(best_model_state, model_path)
        elapsed = time.time() - start_time
        if logger is not None:
            logger.info(f"Final model saved to {model_path}")
            logger.info(f"model train time: {elapsed:.6f} s")

    # ------------------------------------------------------------------
    def create_dataset(self, x, y, test_size=0.2):
        sequences = volterra_nn.create_memory_seq(x, self.M)      # [N, M+1]
        X_tensor = torch.from_numpy(sequences).to(torch.complex128)
        Y_tensor = torch.from_numpy(y).to(torch.complex128)
        X_train, X_val, Y_train, Y_val = train_test_split(
            X_tensor, Y_tensor, test_size=test_size, shuffle=False)
        return [X_train, X_val, Y_train, Y_val]

    def apply_dpd(self, signal, coef=None):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.to(device)
        self.eval()
        sequences = volterra_nn.create_memory_seq(signal, self.M)
        x = torch.from_numpy(sequences).to(device).to(torch.complex128)
        with torch.no_grad():
            out = self(x, coef)
        out_complex = torch.view_as_complex(out.contiguous()).cpu()
        return out_complex.numpy()
