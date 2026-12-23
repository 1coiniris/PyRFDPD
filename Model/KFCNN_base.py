"""仅用于 KFCNNVP 的全批次 Adam 训练和全局复数 LS 提参。"""

from copy import deepcopy
import time

import torch
import torch.nn as nn
import torch.optim as optim

from function import Function_Calculate as cal


class KFCNNBase(nn.Module):
    use_whitening = False

    def model_train(self, x, y, model_path, logger=None, total_train=1, para=None,
                    *, whiten=True, signal=None, seed=None):
        """para 为 [学习率, epochs]。兼容旧列表的第 4 项 alpha，忽略 batch_size 和 LS_step。"""
        if para is None:
            para = [0.001, 1000]
        learning_rate, epochs = para[0], int(para[1])
        alpha = para[3] if len(para) > 3 else self.alpha
        if alpha <= 0 or (total_train and (learning_rate <= 0 or epochs <= 0)):
            raise ValueError('学习率、训练轮数和正则化系数必须为正数')
        self.alpha = alpha
        start_time = time.time()

        # 1. 按时间划分数据。训练期间 LS 和 Adam 使用相同的完整训练子集。
        X_train, X_val, Y_train, Y_val = self.create_dataset(x, y)
        if total_train == 0:
            self.eval()
            self.DVR_NN_e(torch.cat((X_train, X_val)), torch.cat((Y_train, Y_val)), alpha)
            if model_path is not None:
                self.save_checkpoint(model_path, signal, seed, 0, {})
            return {}

        if self.use_whitening and whiten:
            self.init_whitening(X_train)

        # 2. Adam 只更新幅度网和相位网，输出层由 LS 确定。
        parameters = list(self.DVR_layers.parameters()) + list(self.phase_layers.parameters())
        optimizer = optim.Adam(parameters, lr=learning_rate)
        criterion = nn.MSELoss()
        train_targets = torch.view_as_real(Y_train)
        val_targets = torch.view_as_real(Y_val)
        train_info = dict(optimizer='Adam', learning_rate=learning_rate,
                          batch_size=len(X_train), full_batch=True, whiten=whiten)

        if logger is not None:
            logger.info('------------------------Training-------------------------------')
            logger.info(f'Adam | lr: {learning_rate} | epochs: {epochs} | full batch: {len(X_train)} | alpha: {alpha}')

        # 3. 初始网络先提参一次。以后每轮末的 LS 解直接用于下一轮。
        coef = self.DVR_NN_e(X_train, Y_train, alpha)
        best_metric = float('inf')
        best_model = None
        for epoch in range(epochs):
            self.train()
            optimizer.zero_grad()
            outputs = self(X_train, coef)
            train_loss = criterion(outputs, train_targets)
            train_loss.backward()
            optimizer.step()

            # 更新后只用训练子集重算复系数，用匹配的网络和系数做整段验证。
            self.eval()
            with torch.no_grad():
                coef = self.DVR_NN_e(X_train, Y_train, alpha)
                val_outputs = self(X_val, coef)
                val_loss = criterion(val_outputs, val_targets).item()

            save = 0
            if val_loss < best_metric:
                best_metric = val_loss
                best_epoch = epoch + 1
                best_model = deepcopy(self)
                if self.use_whitening and whiten:
                    best_model.merge_whitening()
                if model_path is not None:
                    best_model.save_checkpoint(model_path, signal, seed, best_epoch, train_info)
                save = 1
            if logger is not None:
                logger.info(f'Epoch {epoch + 1:03} | Train Loss: {train_loss.item():.7f} | '
                            f'Val Loss: {val_loss:.7f} | save:{save}')

        # 4. 恢复验证最优网络。选模结束后才用整个训练段重估部署系数。
        if best_model is None:
            raise RuntimeError('未得到有效的验证结果')
        self.load_state_dict(best_model.state_dict())
        if self.use_whitening:
            self.whitening = False
        val_db = 10 * torch.log10(best_metric / val_targets.square().mean())
        stats = dict(best_step=best_epoch, val_db=val_db.item())
        self.DVR_NN_e(torch.cat((X_train, X_val)), torch.cat((Y_train, Y_val)), alpha)
        if model_path is not None:
            self.save_checkpoint(model_path, signal, seed, epochs, {**train_info, **stats})
            if logger is not None:
                logger.info(f"Final model saved to {model_path}")
        if logger is not None:
            logger.info(f'Best epoch: {best_epoch} | Val NMSE: {stats["val_db"]:.3f} dB')
            logger.info(f'model train time: {time.time() - start_time:.6f} s')
        return stats

    def save_checkpoint(self, model_path, signal, seed, epochs, stats):
        torch.save(self.state_dict(), model_path)

    @property
    def device(self):
        return self.linear.weight.device

    @torch.no_grad()
    def DVR_NN_e(self, x_window, y, alpha=None, pri=0):
        """冻结核网络，用复数最小二乘提取系数，并写入输出层。"""
        if alpha is None:
            alpha = self.alpha
        basis = self.get_basis(x_window)
        coef = ridge(basis, y, alpha)
        self.coef = coef
        if pri == 1:
            y_model = basis @ coef
            nmse = cal.nmse(y.cpu().numpy(), y_model.cpu().numpy())
            print(f'train NMSE: {nmse:.3f} dB')
        return coef

    def DVR_NN_v(self, x_window, coef):
        """用提取的复系数预测输出，返回 [N] 复数信号。"""
        basis = self.get_basis(x_window)
        y_pred = basis @ coef
        return y_pred

    def phase_normalization(self, z):
        """返回相位归一化的记忆窗口、归一化因子和原始包络。"""
        z_current = z[:, -1]
        r = torch.conj(z_current) / (torch.abs(z_current) + 1e-10)
        X_norm = z * r.unsqueeze(1)
        A = torch.abs(z)
        return X_norm, r, A

    def create_dataset(self, x, y, test_size=0.2):
        """按原始采样时刻划分数据，跳过前 M 个历史不完整的样本。"""
        X_tensor = self.windows(x)
        Y_tensor = torch.as_tensor(y, dtype=torch.complex128, device=self.device)
        split = int(len(x) * (1 - test_size)) - self.M
        if Y_tensor.shape != (len(x),) or not 0 < split < len(X_tensor):
            raise ValueError('请检查输入输出长度、记忆深度和验证集比例')
        Y_tensor = Y_tensor[self.M:]
        X_train, X_val = X_tensor[:split], X_tensor[split:]
        Y_train, Y_val = Y_tensor[:split], Y_tensor[split:]
        return X_train, X_val, Y_train, Y_val

    def windows(self, x):
        """构造完整记忆窗口，首行 x[0:M+1] 对应 y[M]。"""
        x = torch.as_tensor(x, dtype=torch.complex128, device=self.device)
        if x.ndim != 1 or len(x) <= self.M:
            raise ValueError('输入信号必须是一维数组，且长度大于 M')
        return x.unfold(0, self.M + 1, 1).contiguous()

    @torch.no_grad()
    def apply_dpd(self, signal, coef=None):
        """循环补齐段首，返回与输入等长的复数信号。"""
        self.eval()
        x = torch.as_tensor(signal, dtype=torch.complex128, device=self.device)
        if self.M > 0:
            x = torch.cat((x[-self.M:], x))
        outputs = self(self.windows(x), coef)
        return torch.view_as_complex(outputs).cpu().numpy()

    @torch.no_grad()
    def predict(self, x, start=None):
        start = self.M if start is None else start
        if start < self.M:
            raise ValueError('预测起点必须大于等于 M')
        x_window = self.windows(x[start - self.M:])
        return self.DVR_NN_v(x_window, self.coef).cpu().numpy()


@torch.no_grad()
def ridge(basis, target, alpha):
    """求解 (XᴴX + αI)c = Xᴴy。最优系数处损失对 c 的导数为零。"""
    XH = basis.conj().T
    XHX = XH @ basis
    XHX.diagonal().add_(alpha)
    return torch.linalg.solve(XHX, XH @ target)
