# -*- coding: utf-8 -*-
"""
PNTDNN_KFC
==========

相位归一化（Phase-Normalized）TDNN 的 "KFC 化" 版本。对应原 PNRVTDNN 的思路，
但把最后的输出层替换为 **核函数 + 线性参数（LIP）** 形式：

1) 先做相位归一化（与 PNRVTDNN / KFCNN 相同）::

       r(n)     = conj(x(n)) / (|x(n)| + eps)
       X_norm   = r(n) * [x(n), x(n-1), ..., x(n-M)]
       A        = [|x(n)|, |x(n-1)|, ..., |x(n-M)|]

2) 前馈神经网络输入特征 = [Re(X_norm) 全部, Im(X_norm) 去掉当前时刻, A^1..A^K]；
   网络输出 2P 个实数值，前 P 个为归一化域核函数的实部、后 P 个为虚部::

       psi_p(n) = Re_p(n) + j * Im_p(n),          p = 1..P

3) 归一化域输出为核函数线性加权: y_norm(n) = sum_p coef_p * psi_p(n)；
   最后做输出相位恢复::

       y(n) = conj(r(n)) * y_norm(n)

   把相位恢复吸收进核函数（对每个采样点 conj(r) 是公共标量，两者等价）：::

       phi_p(n) = conj(r(n)) * psi_p(n)
       y(n)     = sum_p coef_p * phi_p(n)

   因此 `get_basis()` 返回的 X 已包含输出相位恢复，`X @ coef` 即最终 y；
   coef 用复数最小二乘（DVR_NN_e）求解，训练最后若干 epoch 切换到 LS 系数
   （与 DVRNN/KFCNN 一致）。

``layer_dims`` 约定：[input_size, hidden..., 2P]，其中
input_size = 2*(M+1) + K*(M+1) - 1 = (K+2)*(M+1)-1，最后一维必须为偶数（2P）。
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


class PNTDNN_KFC(nn.Module):
    """相位归一化 TDNN + 核函数生成 + 复数 LS 线性组合。"""

    def __init__(self, layer_dims, M, K=1, activation="ReLU"):
        super().__init__()
        self.name = 'PNTDNN_KFC'
        self.M = int(M)
        self.K = int(K)
        self.activation = activation
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.input_size = 2 * (self.M + 1) + self.K * (self.M + 1) - 1
        assert int(layer_dims[0]) == self.input_size, (
            f'layer_dims[0] 应为 2*(M+1)+K*(M+1)-1={self.input_size}，收到 {layer_dims[0]}')
        assert int(layer_dims[-1]) % 2 == 0, (
            f'layer_dims[-1] 必须是偶数 2P（实部+虚部），收到 {layer_dims[-1]}')
        self.layer_dims = [int(v) for v in layer_dims]
        self.P = self.layer_dims[-1] // 2          # 核函数个数

        # 隐藏层 + 最后一层线性输出 2P 个实数值（实部/虚部）
        self.layers = nn.Sequential()
        for index, (in_dim, out_dim) in enumerate(zip(layer_dims[:-1], layer_dims[1:])):
            self.layers.add_module(f"linear {index}", nn.Linear(int(in_dim), int(out_dim)).double())
            if activation == "ReLU":
                self.layers.add_module(f"actFunc {index}", nn.ReLU())
            elif activation == "Tanh":
                self.layers.add_module(f"actFunc {index}", nn.Tanh())
            elif activation == "Sigmoid":
                self.layers.add_module(f"actFunc {index}", nn.Sigmoid())
            elif activation == "GELU":
                self.layers.add_module(f"actFunc {index}", nn.GELU())
            elif activation == "None":
                pass
            else:
                raise ValueError(f'不支持的 activation: {activation}')
        # self.layers.add_module("linear re/im",
        #                        nn.Linear(int(layer_dims[-2]), int(layer_dims[-1]), bias=True).double())

        # 与 DVRNN/KFCNN 对齐的实值输出层（仅用于 forward(coef=None) 的独立前向/联合训练基线）
        self.linear = nn.Linear(2 * self.P, 2, bias=False).double()

    # ------------------------------------------------------------------
    # 相位归一化 / 特征 / 核函数
    # ------------------------------------------------------------------
    def phase_normalization(self, z):
        """r = conj(z_current)/|z_current|；X_norm = r*z；A = |z|。"""
        z_current = z[:, -1]
        r = torch.conj(z_current) / (torch.abs(z_current).to(torch.float64) + 1e-10)
        X_norm = r.unsqueeze(1) * z
        A = torch.abs(z)
        return X_norm, r, A

    def input_features(self, x_window):
        """FNN 输入特征（与 PNRVTDNN 同构，但包络用 A^1..A^K 不重复）。"""
        X_norm, r, A = self.phase_normalization(x_window)
        x_real = X_norm.real                                  # (batch, M+1)
        x_imag = X_norm.imag[:, :-1]                          # 当前时刻虚部≈0，去掉
        env = A
        for k in range(2, self.K + 1):
            env = torch.cat((env, A ** k), dim=1)             # (batch, K*(M+1))
        return torch.cat((x_real, x_imag, env), dim=1), r

    def get_basis_norm(self, x_window):
        """归一化域的复数核函数矩阵 psi (batch, P)，以及 r(n)。"""
        feats, r = self.input_features(x_window)
        out = self.layers(feats.to(torch.float64))            # (batch, 2P)
        re = out[:, :self.P]
        im = out[:, self.P:]
        psi = torch.complex(re, im)                           # (batch, P)
        return psi, r

    def get_basis(self, x_window):
        """完整核函数矩阵 X (batch, P, complex)，已包含输出相位恢复。

        X[:, p] = conj(r) * psi_p(n)，因此 y = X @ coef 就是最终（相位恢复后）输出。
        """
        psi, r = self.get_basis_norm(x_window)
        X = torch.conj(r).unsqueeze(1) * psi                  # 输出相位恢复
        return X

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
        """给定系数，线性组合得到相位恢复后的复数输出 y = X @ coef。"""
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


# 兼容原模型命名习惯（PNRVTDNN 的 KFC 版）
PNRVTDNN_KFC = PNTDNN_KFC
