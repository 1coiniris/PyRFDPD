import torch
import torch.nn as nn
import numpy as np
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
import time
from function import Function_Calculate as cal
from tqdm import tqdm
from matplotlib import pyplot as plt
import Model.volterra_nn as volterra_nn

class KFC_NN(nn.Module):
    def __init__(self, layer_dims,layer_dims_phase,K, M, M2,  activation="ReLU",alpha = 1e-4):
        super().__init__()
        # self.total_train = 1
        self.alpha = alpha
        self.name = 'KFCNN'
        self.M = M
        self.M2 = M2
        self.K = K
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        assert activation == "ReLU" or "Tanh" or "GELU" or "None"
        self.activation = activation
        self.DVR_layers = nn.Sequential()
        self.phase_layers = nn.Sequential()

        layer_dims_amp = layer_dims
        # layer_dims_phase = [2 * (M2 + 1),M2+1,(M + 1) * K * 2]
        for index, (in_dim, out_dim) in enumerate(zip(layer_dims_amp[:-1], layer_dims_amp[1:])):
            self.DVR_layers.add_module("linear " + str(index), nn.Linear(in_dim, out_dim).double())
            if activation == "ReLU":
                self.DVR_layers.add_module("actFunc " + str(index), nn.ReLU())
            elif activation == "Tanh":
                self.DVR_layers.add_module("actFunc " + str(index), nn.Tanh())
            elif activation == "GELU":
                self.DVR_layers.add_module("actFunc " + str(index), nn.GELU())
        if self.activation != "ABS":
            self.DVR_layers = self.DVR_layers[:-1]  # remove the last activation layer
        # self.amp_linear = nn.Linear(M+1, (M+1)*K).double()
        # self.DDR_linear = nn.Linear(1, (M+1)*K).double()
        # self.DDR_linear = nn.Linear(M + 1, (M + 1) * K).double()
        # self.amp_act = nn.()
        # self.linear = nn.Linear((K*(M+1)*6+M+1)*2, 2,bias=False).double()
        for index, (in_dim, out_dim) in enumerate(zip(layer_dims_phase[:-1], layer_dims_phase[1:])):
            self.phase_layers.add_module("linear " + str(index), nn.Linear(in_dim, out_dim).double())
            if activation == "ReLU":
                self.phase_layers.add_module("actFunc " + str(index), nn.ReLU())
            elif activation == "Tanh":
                self.phase_layers.add_module("actFunc " + str(index), nn.Tanh())
            elif activation == "GELU":
                self.phase_layers.add_module("actFunc " + str(index), nn.GELU())
        if self.activation != "ABS":
            self.phase_layers = self.phase_layers[:-1]  # remove the last activation layer

        self.linear = nn.Linear((K * (M2 + 1)) * 2, 2, bias=False).double()#+M+1

        if self.activation != "ABS":
            if self.activation == "ReLU":
                self.act = nn.ReLU()
            elif self.activation == "Tanh":
                self.act = nn.Tanh()
            elif self.activation == "GELU":
                self.act = nn.GELU()
        # self.linear_2 = nn.Linear(12, 2, bias=False).double()
        # self.main_layers = nn.Sequential()
        # self.para_layers = nn.Sequential()
        # self.main_nn = volterra_nn.GMP_NN(self.layer_dim1, L, M = self.M,activation=activation)
        # self.para_nn = volterra_nn.MCP_BASE_NN(self.layer_dim2, L, M = self.M, K = 5,activation=activation)
        # self.out_layer = nn.Linear(2*M+2, 2,bias=False)

    def forward(self, x_window,coef = None):
        """
        x_window: 当前窗口的记忆输入 [batch, (M2+1)]
        """
        if coef is None:
            KFC_out_full = self.get_basis(x_window)
            KFC_out_full_real = torch.view_as_real(KFC_out_full)
            # DVR = DVR_out_full_real.view(len(DVR_out_full_real), -1)
            KFC = KFC_out_full_real.flatten(1)
            y_pred = self.linear(KFC)
        else:
            y = self.DVR_NN_v(x_window,coef)
            y_pred = torch.view_as_real(y)
        # out = self.linear(DVR)
        # # out_act = self.act(out)
        # y_pred = self.linear_2(out)
        return y_pred


    def model_train(self,x,y,model_path,logger=None,total_train = 1,para = [0.001,150,512,1e-2]):
        learning_rate = para[0]
        epochs = para[1]
        batch_size = para[2]
        alpha = para[3]
        LS_step = para[4]
        device = self.device

        # optim
        if total_train == 0:
            optimizer = optim.Adam(self.linear.parameters(), lr=learning_rate)
        else:
            optimizer = optim.Adam(self.parameters(), lr=learning_rate)
        criterion = nn.MSELoss()


        # dataset
        X_train, X_val, Y_train, Y_val = self.create_dataset(x, y)
        train_dataset = TensorDataset(X_train, Y_train)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False)
        val_dataset = TensorDataset(X_val, Y_val)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        x_train_coef = X_train.to(device)
        y_train_coef = Y_train.to(device)
        # y_train_coef_real = torch.view_as_real(y_train_coef)
        # x_val_coef = X_val.to(device)
        # y_val_coef = Y_val.to(device)
        # y_val_coef_real = torch.view_as_real(y_val_coef)
        # coef = self.DVR_NN_e(x_train_coef, y_train_coef, alpha)

        # train
        logger.info(f'------------------------Joint Training with Orthogonal Loss-------------------------------')
        train_loss_list = []
        val_loss_list = []
        ortho_loss_list = []
        best_metric = float('inf')
        best_model_state = None

        # 训练循环
        start_time = time.time()  # 记录开始时间
        nosave_count = 0
        for epoch in range(epochs):
            self.train()
            i = 0
            train_loss_total = 0
            # if epochs - epoch < LS_step:
            #     # coef = self.DVR_NN_e(x_train_coef, y_train_coef, alpha)
            #     outputs = self(x_train_coef, coef)
            #     mse_loss = criterion(outputs, y_train_coef_real)
            #     total_loss = mse_loss  # + ortho_weight * ortho_loss
            #     # total_loss = mse_loss + 1e-6 * ortho_loss
            #     total_loss.backward()
            #     optimizer.step()
            #     train_loss_total += mse_loss.item()
            # else:
            for inputs, targets in tqdm(train_loader):
                # 获取对应的复数信号窗口 [batch, M+1]
                optimizer.zero_grad()

                batch_x_signal = inputs.to(device)
                # 生成基函数 [batch, num_basis]
                # amp_basis = self.get_basis_amp(batch_x_signal)
                # 计算正交性损失
                # ortho_loss = self.orthogonal_loss(amp_basis)

                targets = targets.to(device)
                targets_real = torch.view_as_real(targets)
                targets_real = targets_real.to(device)
                if epochs-epoch<LS_step:
                    coef = self.DVR_NN_e(x_train_coef,y_train_coef,alpha)
                    outputs = self(batch_x_signal,coef)
                else:
                    outputs = self(batch_x_signal)
                # outputs = self(batch_x_signal)
                # coef = self.DVR_NN_e(batch_x_signal,targets,alpha=self.alpha)
                # outputs = self(batch_x_signal,coef)
                # outputs = self(batch_x_signal)
                # 计算预测损失
                mse_loss = criterion(outputs, targets_real)
                total_loss = mse_loss #+ ortho_weight * ortho_loss
                # total_loss = mse_loss + 1e-6 * ortho_loss
                total_loss.backward()
                optimizer.step()
                train_loss_total += mse_loss.item()
                # ortho_loss_total += ortho_loss.item()

            # 验证
            self.eval()
            val_loss_total = 0
            with torch.no_grad():
                # if epochs - epoch < LS_step:
                #     coef = self.DVR_NN_e(x_train_coef, y_train_coef, alpha)
                #     val_outputs = self(x_val_coef, coef)
                #     val_loss_total += criterion(val_outputs, y_val_coef_real).item()
                # else:
                for inputs, targets in tqdm(val_loader):
                    # 将数据移动到设备上
                    # 获取对应的复数信号窗口 [batch, M+1]
                    batch_x_signal = inputs.to(device)
                    targets = targets.to(device)
                    targets_real = torch.view_as_real(targets)
                    targets_real = targets_real.to(device)
                    if epochs - epoch < LS_step:
                        # coef = self.DVR_NN_e(batch_x_signal, targets, alpha)
                        val_outputs = self(batch_x_signal, coef)
                    else:
                        val_outputs = self(batch_x_signal)
                    # val_outputs = self(batch_x_signal)
                    # coef = self.DVR_NN_e(batch_x_signal, targets,alpha=alpha)
                    # val_outputs = self(batch_x_signal, coef)
                    # val_outputs = self(batch_x_signal)
                    val_loss_total += criterion(val_outputs, targets_real).item()

            # 计算平均损失
            avg_train_loss = train_loss_total / len(train_loader)
            # avg_ortho_loss = ortho_loss_total / len(train_loader)
            avg_val_loss = val_loss_total / len(val_loader)

            train_loss_list.append(avg_train_loss)
            # ortho_loss_list.append(avg_ortho_loss)
            val_loss_list.append(avg_val_loss)
            # # 记录指标
            # metrics = {
            #     'epoch': epoch,
            #     'train_loss': train_loss,
            #     'val_loss': val_loss,
            # }

            # # 保存当前模型（按周期命名）
            # torch.save(model.state_dict(), f'model_epoch_{epoch}.pth')
            save = 0
            # 更新最佳模型
            # if val_loss_list[-1] < best_metric:
            #     best_metric = val_loss_list[-1]
            #     save = 1
            #     # 保存模型参数（推荐保存为 .pt 或 .pth 文件）
            #     best_model = self.state_dict()
            # 保存最佳模型
            if avg_val_loss < best_metric:
                best_metric = avg_val_loss
                best_model_state = self.state_dict()
                save = 1
                torch.save(best_model_state, model_path)
                # logger.info(f"Model improved, saved to {model_path}")
            # print(f'Epoch {epoch + 1:02} | Train Loss: {train_loss / len(train_loader):.6f} | Val Loss: {val_loss / len(val_loader):.6f} | save:{save}')
            logger.info(
                f'Epoch {epoch + 1:03} | Train Loss: {avg_train_loss:.7f} | Val Loss: {avg_val_loss:.7f} | save:{save}')
            if save == 0:
                nosave_count = nosave_count + 1
            else:
                nosave_count = 0
            # if nosave_count > 100:
            #     break

        # 保存最终模型
        # torch.save(self.state_dict(), model_path)
        logger.info(f"Final model saved to {model_path}")
        # logger.info(f"model save: {model_path} ")
        end_time = time.time()  # 记录结束时间
        elapsed_time = end_time - start_time
        logger.info(f"model train time: {elapsed_time:.6f} s")


        # if 1:
        #     y_train_loss = train_loss_list  # loss值，即y轴
        #     x_train_loss = range(len(y_train_loss))  # loss的数量，即x轴
        #
        #     plt.figure()
        #
        #     # 去除顶部和右边框框
        #     ax = plt.axes()
        #     ax.spines['top'].set_visible(False)
        #     ax.spines['right'].set_visible(False)
        #
        #     plt.xlabel('iters')  # x轴标签
        #     plt.ylabel('loss')  # y轴标签
        #
        #     # 以x_train_loss为横坐标，y_train_loss为纵坐标，曲线宽度为1，实线，增加标签，训练损失，
        #     # 默认颜色，如果想更改颜色，可以增加参数color='red',这是红色。
        #     plt.plot(x_train_loss, y_train_loss, linewidth=1, linestyle="solid", label="train loss")
        #     plt.legend()
        #     plt.title('Loss curve')
        #     plt.savefig(f'figures/MCP_NN/DVR_NN_loss_curve.png')
        #     plt.close()

    def get_basis(self,x_window):
        """
        x_window: 当前窗口的记忆输入 [batch, (M2+1)]
        """
        M = self.M
        K = self.K
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # 相位归一化
        X_norm, r, A = self.phase_normalization(x_window)
        X_norm_real = torch.view_as_real(X_norm).view(len(X_norm), -1)


        # x(n)
        xn = x_window[:,-1] #当前信号x(n) (16384,1)
        xn_amp = torch.abs(xn)  #当前信号|x(n)| (16384,1)
        xn_amp_matrix = xn_amp.unsqueeze(1).repeat(1, M + 1).unsqueeze(2).repeat(1, 1, K)  # 当前信号|x(n)| (16384,M+1,K)
        xn_matrix = xn.unsqueeze(1).repeat(1, M + 1).unsqueeze(2).repeat(1, 1, K)  # (16384,(M+1)*K)
        DVR_xn = xn_matrix.view(len(xn), -1)
        DVR_xn_amp = xn_amp_matrix.view(len(xn), -1)

        # x(n-i) (16384,M2+1)
        X_tensor = x_window #记忆信号x(n-i) (16384,M2+1)
        X_tensor_real = torch.view_as_real(X_tensor).view(len(X_tensor),-1)

        # x(n-i) (16384,M+1)
        X_tensor_M = x_window
        X_matrix = X_tensor_M.unsqueeze(2).repeat(1, 1, K)  # K维度延拓 x(n-i) (16384,M+1,K)
        DVR_X = X_matrix.view(len(X_matrix), -1)    # 展平 x(n-i) (16384,(M+1)*K)

        # |x(n-i)| DVR CORE
        X_amp = torch.abs(X_tensor)  #|x(n-i)| (16384,M2+1)
        # amp_matrix = X_amp.unsqueeze(2).repeat(1, 1, K)  # K维度延拓 |x(n-i)| (16384,M+1,K)
        # DVR_amp_matrix = amp_matrix - threshold_matrix  # (16384,M+1,K)
        # ABS_DVR_amp = torch.abs(DVR_amp_matrix)  # (16384,M+1,K)
        # DVR_core = ABS_DVR_amp.view(len(ABS_DVR_amp), -1)    # (16384,(M+1)*K)
        # DVR_amp = self.amp_linear(X_amp)    # (16384,(M+1)*K)
        DVR_amp = self.DVR_layers(X_amp)
        DVR_core = torch.abs(DVR_amp)  # (16384,(M+1)*K)

        # if self.activation == "ABS":
        #     DVR_core = torch.abs(DVR_amp)  # (16384,(M+1)*K)
        # else:
        #     DVR_core = self.act(DVR_amp)

        # Phase net
        Phase_out_real = self.phase_layers(X_norm_real)
        Phase_out_real = Phase_out_real.view(-1, (self.M2 + 1) * K, 2)  # [batch, (M+1)*k, 2]
        Phase_out_norm = torch.view_as_complex(Phase_out_real)
        Phase_out = torch.conj(r).view(len(r), -1) * Phase_out_norm
        # a = torch.conj(r).view(len(r), -1)
        DVR_out_full = DVR_core * Phase_out

        # theta(n-i) DVR PHASE
        X_phase = torch.angle(X_tensor_M)  #theta(n-i) (16384,M+1)
        e_j_phase = torch.exp(1j * X_phase)  # (16384,M+1)
        e_j_phase_matrix = e_j_phase.unsqueeze(2).repeat(1, 1, K)  # (16384,M+1,K)
        # DVR_phase = torch.flatten(e_j_phase_matrix)  # (16384,(M+1)*K)
        DVR_phase = e_j_phase_matrix.view(len(e_j_phase_matrix), -1)

        # ABS(|x(n)|-beta) DDR CORE
        # DDR_amp_matrix = xn_amp_matrix - threshold_matrix #(16384,M+1,K)
        # ABS_DDR_amp = torch.abs(DDR_amp_matrix)     # (16384,M+1,K)
        # DDR_core = ABS_DDR_amp.view(len(ABS_DDR_amp), -1) # (16384,(M+1)*K)
        # DDR_amp = self.DDR_linear(X_amp)  # (16384,(M+1)*K)
        # # DDR_amp = self.DDR_linear(xn_amp.unsqueeze(1)) # (16384,(M+1)*K)
        # # DDR_amp = self.DDR_layers(xn_amp.unsqueeze(1))
        # if self.activation == "ABS":
        #     DDR_core = torch.abs(DDR_amp)  # (16384,(M+1)*K)
        # else:
        #     DDR_core = self.act(DDR_amp)

        # DVR basis
        DVR_out_linear = X_tensor_M  # (16384,M+1)
        # DVR_out_1 = DVR_core * DVR_phase  # (16384,(M+1)*K)
        # DVR_out_21 = DVR_core * DVR_phase * DVR_xn_amp  # (16384,(M+1)*K)
        # DVR_out_22 = DVR_core * DVR_xn
        # DVR_out_23 = DVR_core * DVR_X

        # DVR_out_MP_3 = DVR_core * DVR_xn * DVR_xn_amp ** 2
        # DVR_out_MP_5 = DVR_core * DVR_xn * DVR_xn_amp ** 4

        # DVR_out_DDR_1 = DDR_core * DVR_X
        # DVR_out_DDR_2 = DDR_core * DVR_xn * DVR_xn * torch.conj(DVR_X)
        # DVR_out_DDR_1 = DVR_core * DVR_X
        # DVR_out_DDR_2 = DVR_core * DVR_xn * DVR_xn * torch.conj(DVR_X)
        #
        DVR_out_full = torch.concatenate((DVR_out_full,), dim=1)#DVR_out_linear,DVR_out_linear
        # # 添加正交化层
        # # 使用QR分解（更稳定）
        # # Q, R = torch.linalg.qr(DVR_out_full,mode='reduced')
        # # return Q
        return DVR_out_full

    def DVR_NN_e(self,x_window,y,alpha=1e-4,pri = 0):
        """使用最小二乘法提取系数（冻结基函数网络）"""
        # self.eval()  # 设置为评估模式
        M = self.M
        # threshold = self.threshold
        K = self.K
        device = self.device

        # sequences = volterra_nn.create_memory_seq(x, M)  # [N, M+1]
        # x_window = torch.from_numpy(sequences).to(device)

        # 生成正交基函数
        # with torch.no_grad():
        basis = self.get_basis(x_window)

        X = basis
        np_X = X.cpu().detach().numpy()
        y_copy = y
        np_y = y_copy.cpu().detach().numpy()
        # # 计算共轭转置 (对实数矩阵等价于转置)
        # XH = X.conj().T
        #
        # # 计算正则化矩阵
        # I = torch.eye(X.shape[1], device=device)
        # reg_matrix = alpha * I
        # # 核心计算: (X^H X + αI)^(-1) X^H y
        # XHX = XH @ X
        # XHX_reg = XHX + reg_matrix
        # # 使用 Cholesky 分解求解更稳定
        # try:
        #     L = torch.linalg.cholesky(XHX_reg)
        #     coef = torch.cholesky_solve(XH @ y, L)
        # except RuntimeError:  # 如果 Cholesky 失败，使用伪逆
        #     pinv = torch.linalg.pinv(XHX_reg)
        #     coef = pinv @ XH @ y
        # pinv = torch.linalg.pinv(XHX_reg)
        # coef = pinv @ XH @ y
        # X = basis.cpu().detach().numpy()
        # X = self.get_basis(x_window).cpu().detach().numpy()
        np_XH = np.conjugate(np_X.T)
        np_coef = np.linalg.pinv(np_XH.dot(np_X) + alpha * np.eye(np_X.shape[1])).dot(np_XH).dot(np_y)
        coef = torch.from_numpy(np_coef).to(device)
        y_model = X @ coef

        y_model = y_model.cpu().detach().numpy()
        self.coef = coef
        NMSE = cal.nmse(np_y, y_model)
        if pri==1:
            print(f"train NMSE: {NMSE:.3f} dB")
        return coef

    def DVR_NN_v(self, x_window, coef):
        """使用提取的系数进行预测（冻结基函数网络）"""
        # self.eval()  # 设置为评估模式
        M = self.M
        K = self.K
        device = self.device
        # sequences = volterra_nn.create_memory_seq(x, M)  # [N, M+1]
        # x_window = torch.from_numpy(sequences).to(device)

        # 生成正交基函数
        # with torch.no_grad():
        basis = self.get_basis(x_window)
        X = basis
        # X = basis.cpu().detach().numpy()
        # X = self.get_basis(x_window).cpu().detach().numpy()
        y = X @ coef
        return y

    def phase_normalization(self, z):
        """
        相位归一化处理

        参数:
            z: 复数输入张量，形状为(batch_size, M+1)

        返回:
            X_norm: 归一化后的复数张量
            r: 归一化因子
            A: 包络张量
        """
        # 计算当前时刻的归一化因子 r(k) = z*(k)/|z(k)|
        z_current = z[:, -1]  # 当前时刻样本
        r = torch.conj(z_current) / (torch.abs(z_current) + 1e-10)

        # 对整个记忆窗口应用相位归一化
        X_norm = r.unsqueeze(1) * z

        # 计算包络向量 A(k) = [|z(k)|, |z(k-1)|, ..., |z(k-M)|]
        A = torch.abs(z)

        return X_norm, r, A

    # 数据预处理函数
    def create_dataset(self,x, y, test_size=0.2):
        M = self.M
        M2 = self.M2
        # 转换为实部虚部分离格式

        sequences = volterra_nn.create_memory_seq(x,M)  # [N, M+1]

        X_tensor = torch.from_numpy(sequences)
        # targets = volterra_nn.complex_to_real(y)    # [N, 1]
        targets = y

        Y_tensor = torch.from_numpy(y) # (N, 2)
        # Y_tensor = torch.view_as_complex(Y_tensor)
        X_train, X_val, Y_train, Y_val = train_test_split(X_tensor, Y_tensor, test_size=test_size, shuffle=False)
        return [X_train, X_val, Y_train, Y_val]

    def apply_dpd(self, signal,coef = None):
        M = self.M
        M2 = self.M2
        # threshold = self.threshold
        K = self.K
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # 将模型移动到设备上
        self.to(device)
        self.eval()
        sequences = volterra_nn.create_memory_seq(signal, M2)  # [N, M+1]
        x = torch.from_numpy(sequences).to(device)
        # if coef is None:
        #     out = self(x)
        #     out_complex = torch.view_as_complex(out).cpu()
        #     y_pred = out_complex.detach().numpy()
        # else:
        out = self(x,coef)
        out_complex = torch.view_as_complex(out).cpu()
        y_pred = out_complex.detach().numpy()
        # y_pred = np.stack()
        return y_pred
    # def train(self):
    #     self.train()

    def modified_gram_schmidt(self, V):
        """改进的Gram-Schmidt正交化"""
        U = V.clone()
        for k in range(V.shape[1]):
            # 归一化当前列
            norm = torch.norm(U[:, k])
            if norm > 1e-8:
                U[:, k] = U[:, k] / norm

            # 投影并减去其他方向的成分
            if k < V.shape[1] - 1:
                proj = (U[:, k].conj() @ U[:, k + 1:]).real
                U[:, k + 1:] = U[:, k + 1:] - U[:, k].unsqueeze(1) * proj
        return U

    def orthogonal_loss(self, basis):
        """
        计算正交但不标准化基函数的损失
        目标：最小化非对角线元素的绝对值
        """
        # 计算Gram矩阵
        G = basis.conj().T @ basis

        # 创建非对角线元素的掩码
        n = G.shape[0]
        mask = ~torch.eye(n, dtype=torch.bool, device=G.device)

        # 提取非对角线元素
        off_diag = G[mask]

        # 计算平均幅度（使用绝对值）
        # return torch.mean(torch.abs(off_diag))
        return torch.sum(torch.abs(off_diag))

    def get_basis_amp(self,x_window):
        """
        x_window: 当前窗口的记忆输入 [batch, (M+1)]
        """
        M = self.M
        K = self.K
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # threshold
        # threshold = torch.from_numpy(self.threshold)
        # threshold_matrix = threshold.unsqueeze(1).t().expand(M + 1, -1)  # (M+1,K) K维度延拓 -1 表示保持K维度不变
        # threshold_matrix = threshold_matrix.to(device) # x_windows已移动到设备
        # x(n)
        xn = x_window[:,-1] #当前信号x(n) (16384,1)
        xn_amp = torch.abs(xn)  #当前信号|x(n)| (16384,1)
        xn_amp_matrix = xn_amp.unsqueeze(1).repeat(1, M + 1).unsqueeze(2).repeat(1, 1, K)  # 当前信号|x(n)| (16384,M+1,K)
        xn_matrix = xn.unsqueeze(1).repeat(1, M + 1).unsqueeze(2).repeat(1, 1, K)  # (16384,(M+1)*K)
        DVR_xn = xn_matrix.view(len(xn), -1)
        DVR_xn_amp = xn_amp_matrix.view(len(xn), -1)

        # x(n-i)
        X_tensor = x_window #记忆信号x(n-i) (16384,M+1)
        X_matrix = X_tensor.unsqueeze(2).repeat(1, 1, K)  # K维度延拓 x(n-i) (16384,M+1,K)
        DVR_X = X_matrix.view(len(X_matrix), -1)    # 展平 x(n-i) (16384,(M+1)*K)

        # |x(n-i)| DVR CORE
        X_amp = torch.abs(X_tensor)  #|x(n-i)| (16384,M+1)
        # amp_matrix = X_amp.unsqueeze(2).repeat(1, 1, K)  # K维度延拓 |x(n-i)| (16384,M+1,K)
        # DVR_amp_matrix = amp_matrix - threshold_matrix  # (16384,M+1,K)
        # ABS_DVR_amp = torch.abs(DVR_amp_matrix)  # (16384,M+1,K)
        # DVR_core = ABS_DVR_amp.view(len(ABS_DVR_amp), -1)    # (16384,(M+1)*K)
        # DVR_amp = self.amp_linear(X_amp)    # (16384,(M+1)*K)
        DVR_amp = self.DVR_layers(X_amp)
        DVR_core = torch.abs(DVR_amp)  # (16384,(M+1)*K)
        # if self.activation == "ABS":
        #     DVR_core = torch.abs(DVR_amp)  # (16384,(M+1)*K)
        # else:
        #     DVR_core = self.act(DVR_amp)


        # theta(n-i) DVR PHASE
        X_phase = torch.angle(X_tensor)  #theta(n-i) (16384,M+1)
        e_j_phase = torch.exp(1j * X_phase)  # (16384,M+1)
        e_j_phase_matrix = e_j_phase.unsqueeze(2).repeat(1, 1, K)  # (16384,M+1,K)
        # DVR_phase = torch.flatten(e_j_phase_matrix)  # (16384,(M+1)*K)
        DVR_phase = e_j_phase_matrix.view(len(e_j_phase_matrix), -1)

        # ABS(|x(n)|-beta) DDR CORE
        # DDR_amp_matrix = xn_amp_matrix - threshold_matrix #(16384,M+1,K)
        # ABS_DDR_amp = torch.abs(DDR_amp_matrix)     # (16384,M+1,K)
        # DDR_core = ABS_DDR_amp.view(len(ABS_DDR_amp), -1) # (16384,(M+1)*K)
        # DDR_amp = self.DDR_linear(X_amp)  # (16384,(M+1)*K)
        # # DDR_amp = self.DDR_linear(xn_amp.unsqueeze(1)) # (16384,(M+1)*K)
        # # DDR_amp = self.DDR_layers(xn_amp.unsqueeze(1))
        # if self.activation == "ABS":
        #     DDR_core = torch.abs(DDR_amp)  # (16384,(M+1)*K)
        # else:
        #     DDR_core = self.act(DDR_amp)

        AMP_Core = DVR_core

        return AMP_Core


class ComplexReadout(nn.Module):
    """复系数线性输出层: y = sum_p c_p * B_p, c_p 为复数。

    显式用两个实数参数矩阵表示实部/虚部，保证训练时的输出层与
    DVR_NN_e 中的复数最小二乘提取保持完全一致的模型假设。
    """

    def __init__(self, P):
        super().__init__()
        self.in_features = 2 * P  # 保持与 KernelExport 中 linear.in_features 的兼容
        self.weight = nn.Parameter(
            torch.randn(2, P, dtype=torch.float64) / (P ** 0.5)
        )

    def forward(self, B):
        c = torch.complex(self.weight[0], self.weight[1])
        return (B * c).sum(dim=1)


class AKFCNN(nn.Module):
    def __init__(self, layer_dims,layer_dims_phase,K, M, M2,  activation="ReLU",alpha = 1e-4):
        super().__init__()
        # self.total_train = 1
        self.alpha = alpha
        self.name = 'KFCNN'
        self.M = M
        self.M2 = M2
        self.K = K
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        assert activation == "ReLU" or "Tanh" or "GELU" or "None"
        self.activation = activation
        self.DVR_layers = nn.Sequential()
        self.phase_layers = nn.Sequential()

        self.BO_layer = nn.Sequential()
        self.BO_layer.add_module("BO layer",nn.Linear((M+1)*2, (M2+1)*2).double())
        layer_dims_amp = layer_dims
        # layer_dims_phase = [2 * (M2 + 1),M2+1,(M + 1) * K * 2]
        for index, (in_dim, out_dim) in enumerate(zip(layer_dims_amp[:-1], layer_dims_amp[1:])):
            self.DVR_layers.add_module("linear " + str(index), nn.Linear(in_dim, out_dim).double())
            if activation == "ReLU":
                self.DVR_layers.add_module("actFunc " + str(index), nn.ReLU())
            elif activation == "Tanh":
                self.DVR_layers.add_module("actFunc " + str(index), nn.Tanh())
            elif activation == "GELU":
                self.DVR_layers.add_module("actFunc " + str(index), nn.GELU())
        if self.activation != "ABS":
            self.DVR_layers = self.DVR_layers[:-1]  # remove the last activation layer
        # self.amp_linear = nn.Linear(M+1, (M+1)*K).double()
        # self.DDR_linear = nn.Linear(1, (M+1)*K).double()
        # self.DDR_linear = nn.Linear(M + 1, (M + 1) * K).double()
        # self.amp_act = nn.()
        # self.linear = nn.Linear((K*(M+1)*6+M+1)*2, 2,bias=False).double()
        for index, (in_dim, out_dim) in enumerate(zip(layer_dims_phase[:-1], layer_dims_phase[1:])):
            self.phase_layers.add_module("linear " + str(index), nn.Linear(in_dim, out_dim).double())
            if activation == "ReLU":
                self.phase_layers.add_module("actFunc " + str(index), nn.ReLU())
            elif activation == "Tanh":
                self.phase_layers.add_module("actFunc " + str(index), nn.Tanh())
            elif activation == "GELU":
                self.phase_layers.add_module("actFunc " + str(index), nn.GELU())
        if self.activation != "ABS":
            self.phase_layers = self.phase_layers[:-1]  # remove the last activation layer

        # 复系数输出层：与 DVR_NN_e 的复数最小二乘提取保持一致
        self.linear = ComplexReadout((M2 + 1) * K)

        if self.activation != "ABS":
            if self.activation == "ReLU":
                self.act = nn.ReLU()
            elif self.activation == "Tanh":
                self.act = nn.Tanh()
            elif self.activation == "GELU":
                self.act = nn.GELU()
        # self.linear_2 = nn.Linear(12, 2, bias=False).double()
        # self.main_layers = nn.Sequential()
        # self.para_layers = nn.Sequential()
        # self.main_nn = volterra_nn.GMP_NN(self.layer_dim1, L, M = self.M,activation=activation)
        # self.para_nn = volterra_nn.MCP_BASE_NN(self.layer_dim2, L, M = self.M, K = 5,activation=activation)
        # self.out_layer = nn.Linear(2*M+2, 2,bias=False)

    def forward(self, x_window,coef = None):
        """
        x_window: 当前窗口的记忆输入 [batch, (M+1)]
        """
        if coef is None:
            y_pred = torch.view_as_real(self.linear(self.get_basis(x_window)))
        else:
            y_pred = torch.view_as_real(self.DVR_NN_v(x_window, coef))
        return y_pred


    def model_train(self,x,y,model_path,logger=None,total_train = 1,para = [0.001,150,512,1e-2]):
        learning_rate = para[0]
        epochs = para[1]
        batch_size = para[2]
        alpha = para[3]
        LS_step = para[4]
        device = self.device

        # optim
        if total_train == 0:
            optimizer = optim.Adam(self.linear.parameters(), lr=learning_rate)
        else:
            optimizer = optim.Adam(self.parameters(), lr=learning_rate)
        criterion = nn.MSELoss()


        # dataset
        X_train, X_val, Y_train, Y_val = self.create_dataset(x, y)
        train_dataset = TensorDataset(X_train, Y_train)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False)
        val_dataset = TensorDataset(X_val, Y_val)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        x_train_coef = X_train.to(device)
        y_train_coef = Y_train.to(device)
        y_train_coef_real = torch.view_as_real(y_train_coef)
        x_val_coef = X_val.to(device)
        y_val_coef = Y_val.to(device)
        y_val_coef_real = torch.view_as_real(y_val_coef)

        # train
        logger.info(f'------------------------Joint Training with Orthogonal Loss-------------------------------')
        train_loss_list = []
        val_loss_list = []
        ortho_loss_list = []
        best_metric = float('inf')
        best_model_state = None

        # 训练循环
        start_time = time.time()  # 记录开始时间
        nosave_count = 0
        for epoch in range(epochs):
            self.train()
            i = 0
            train_loss_total = 0
            if epochs - epoch < LS_step:
                coef = self.DVR_NN_e(x_train_coef, y_train_coef, alpha)
                outputs = self(x_train_coef, coef)
                mse_loss = criterion(outputs, y_train_coef_real)
                total_loss = mse_loss  # + ortho_weight * ortho_loss
                # total_loss = mse_loss + 1e-6 * ortho_loss
                total_loss.backward()
                optimizer.step()
                train_loss_total += mse_loss.item()
            else:
                for inputs, targets in tqdm(train_loader):
                    # 获取对应的复数信号窗口 [batch, M+1]
                    optimizer.zero_grad()

                    batch_x_signal = inputs.to(device)
                    # 生成基函数 [batch, num_basis]
                    # amp_basis = self.get_basis_amp(batch_x_signal)
                    # 计算正交性损失
                    # ortho_loss = self.orthogonal_loss(amp_basis)

                    targets = targets.to(device)
                    targets_real = torch.view_as_real(targets)
                    targets_real = targets_real.to(device)
                    # if epochs-epoch<LS_step:
                    #     coef = self.DVR_NN_e(x_train_coef,y_train_coef,alpha)
                    #     outputs = self(batch_x_signal,coef)
                    # else:
                    #     outputs = self(batch_x_signal)
                    # coef = self.DVR_NN_e(batch_x_signal,targets,alpha=self.alpha)
                    # outputs = self(batch_x_signal,coef)
                    # outputs = self(batch_x_signal)
                    outputs = self(batch_x_signal)
                    # 计算预测损失
                    mse_loss = criterion(outputs, targets_real)
                    total_loss = mse_loss #+ ortho_weight * ortho_loss
                    # total_loss = mse_loss + 1e-6 * ortho_loss
                    total_loss.backward()
                    optimizer.step()
                    train_loss_total += mse_loss.item()
                    # ortho_loss_total += ortho_loss.item()

            # 验证
            self.eval()
            val_loss_total = 0
            with torch.no_grad():
                if epochs - epoch < LS_step:
                    # coef = self.DVR_NN_e(batch_x_signal, targets, alpha)
                    val_outputs = self(x_val_coef, coef)
                    val_loss_total += criterion(val_outputs, y_val_coef_real).item()
                else:
                    for inputs, targets in tqdm(val_loader):
                        # 将数据移动到设备上
                        # 获取对应的复数信号窗口 [batch, M+1]
                        batch_x_signal = inputs.to(device)
                        targets = targets.to(device)
                        targets_real = torch.view_as_real(targets)
                        targets_real = targets_real.to(device)
                        # if epochs - epoch < LS_step:
                        #     # coef = self.DVR_NN_e(batch_x_signal, targets, alpha)
                        #     val_outputs = self(batch_x_signal, coef)
                        # else:
                        #     val_outputs = self(batch_x_signal)
                        val_outputs = self(batch_x_signal)
                        # coef = self.DVR_NN_e(batch_x_signal, targets,alpha=alpha)
                        # val_outputs = self(batch_x_signal, coef)
                        # val_outputs = self(batch_x_signal)
                        val_loss_total += criterion(val_outputs, targets_real).item()

            # 计算平均损失
            avg_train_loss = train_loss_total / len(train_loader)
            # avg_ortho_loss = ortho_loss_total / len(train_loader)
            avg_val_loss = val_loss_total / len(val_loader)

            train_loss_list.append(avg_train_loss)
            # ortho_loss_list.append(avg_ortho_loss)
            val_loss_list.append(avg_val_loss)
            # # 记录指标
            # metrics = {
            #     'epoch': epoch,
            #     'train_loss': train_loss,
            #     'val_loss': val_loss,
            # }

            # # 保存当前模型（按周期命名）
            # torch.save(model.state_dict(), f'model_epoch_{epoch}.pth')
            save = 0
            # 更新最佳模型
            # if val_loss_list[-1] < best_metric:
            #     best_metric = val_loss_list[-1]
            #     save = 1
            #     # 保存模型参数（推荐保存为 .pt 或 .pth 文件）
            #     best_model = self.state_dict()
            # 保存最佳模型
            if avg_val_loss < best_metric:
                best_metric = avg_val_loss
                best_model_state = self.state_dict()
                save = 1
                torch.save(best_model_state, model_path)
                # logger.info(f"Model improved, saved to {model_path}")
            # print(f'Epoch {epoch + 1:02} | Train Loss: {train_loss / len(train_loader):.6f} | Val Loss: {val_loss / len(val_loader):.6f} | save:{save}')
            logger.info(
                f'Epoch {epoch + 1:03} | Train Loss: {avg_train_loss:.7f} | Val Loss: {avg_val_loss:.7f} | save:{save}')
            if save == 0:
                nosave_count = nosave_count + 1
            else:
                nosave_count = 0
            # if nosave_count > 100:
            #     break

        # 保存最终模型
        # torch.save(self.state_dict(), model_path)
        logger.info(f"Final model saved to {model_path}")
        # logger.info(f"model save: {model_path} ")
        end_time = time.time()  # 记录结束时间
        elapsed_time = end_time - start_time
        logger.info(f"model train time: {elapsed_time:.6f} s")


        # if 1:
        #     y_train_loss = train_loss_list  # loss值，即y轴
        #     x_train_loss = range(len(y_train_loss))  # loss的数量，即x轴
        #
        #     plt.figure()
        #
        #     # 去除顶部和右边框框
        #     ax = plt.axes()
        #     ax.spines['top'].set_visible(False)
        #     ax.spines['right'].set_visible(False)
        #
        #     plt.xlabel('iters')  # x轴标签
        #     plt.ylabel('loss')  # y轴标签
        #
        #     # 以x_train_loss为横坐标，y_train_loss为纵坐标，曲线宽度为1，实线，增加标签，训练损失，
        #     # 默认颜色，如果想更改颜色，可以增加参数color='red',这是红色。
        #     plt.plot(x_train_loss, y_train_loss, linewidth=1, linestyle="solid", label="train loss")
        #     plt.legend()
        #     plt.title('Loss curve')
        #     plt.savefig(f'figures/MCP_NN/DVR_NN_loss_curve.png')
        #     plt.close()

    def \
            get_basis(self,x_window):
        """
        x_window: 当前窗口的记忆输入 [batch, (M+1)]
        """
        N = len(x_window)

        # 1) 先用真实 x(n) 做相位归一化，固定复相位参考。
        X_norm, r, _ = self.phase_normalization(x_window)

        # 2) 在相位归一化域内用 BO 层压缩记忆。
        x_norm_real = torch.view_as_real(X_norm).view(N, -1)
        X_BO_real = self.BO_layer(x_norm_real)
        X_BO = torch.view_as_complex(X_BO_real.view(N, self.M2 + 1, 2))

        # 3) 幅度核函数：|X_BO| -> DVR_layers
        X_amp = torch.abs(X_BO)
        DVR_amp = self.DVR_layers(X_amp)
        DVR_core = torch.abs(DVR_amp)

        # 4) 相位核函数：X_BO -> phase_layers，再恢复真实 x(n) 的相位
        phase_in = torch.view_as_real(X_BO).view(N, -1)
        Phase_out_real = self.phase_layers(phase_in)
        Phase_out_norm = torch.view_as_complex(
            Phase_out_real.view(N, (self.M2 + 1) * self.K, 2)
        )
        Phase_out = torch.conj(r).view(N, -1) * Phase_out_norm

        return DVR_core * Phase_out

    def DVR_NN_e(self,x_window,y,alpha=1e-4,pri = 0):
        """使用最小二乘法提取系数（冻结基函数网络）"""
        # self.eval()  # 设置为评估模式
        M = self.M
        # threshold = self.threshold
        K = self.K
        device = self.device

        # sequences = volterra_nn.create_memory_seq(x, M)  # [N, M+1]
        # x_window = torch.from_numpy(sequences).to(device)

        # 生成正交基函数
        # with torch.no_grad():
        basis = self.get_basis(x_window)

        X = basis
        np_X = X.cpu().detach().numpy()
        y_copy = y
        np_y = y_copy.cpu().detach().numpy()
        # # 计算共轭转置 (对实数矩阵等价于转置)
        # XH = X.conj().T
        #
        # # 计算正则化矩阵
        # I = torch.eye(X.shape[1], device=device)
        # reg_matrix = alpha * I
        # # 核心计算: (X^H X + αI)^(-1) X^H y
        # XHX = XH @ X
        # XHX_reg = XHX + reg_matrix
        # # 使用 Cholesky 分解求解更稳定
        # try:
        #     L = torch.linalg.cholesky(XHX_reg)
        #     coef = torch.cholesky_solve(XH @ y, L)
        # except RuntimeError:  # 如果 Cholesky 失败，使用伪逆
        #     pinv = torch.linalg.pinv(XHX_reg)
        #     coef = pinv @ XH @ y
        # pinv = torch.linalg.pinv(XHX_reg)
        # coef = pinv @ XH @ y
        # X = basis.cpu().detach().numpy()
        # X = self.get_basis(x_window).cpu().detach().numpy()
        np_XH = np.conjugate(np_X.T)
        np_coef = np.linalg.pinv(np_XH.dot(np_X) + alpha * np.eye(np_X.shape[1])).dot(np_XH).dot(np_y)
        coef = torch.from_numpy(np_coef).to(device)
        y_model = X @ coef

        y_model = y_model.cpu().detach().numpy()
        self.coef = coef
        NMSE = cal.nmse(np_y, y_model)
        if pri==1:
            print(f"train NMSE: {NMSE:.3f} dB")
        return coef

    def DVR_NN_v(self, x_window, coef):
        """使用提取的系数进行预测（冻结基函数网络）"""
        # self.eval()  # 设置为评估模式
        M = self.M
        K = self.K
        device = self.device
        # sequences = volterra_nn.create_memory_seq(x, M)  # [N, M+1]
        # x_window = torch.from_numpy(sequences).to(device)

        # 生成正交基函数
        # with torch.no_grad():
        basis = self.get_basis(x_window)
        X = basis
        # X = basis.cpu().detach().numpy()
        # X = self.get_basis(x_window).cpu().detach().numpy()
        y = X @ coef
        return y

    def phase_normalization(self, z):
        """
        相位归一化处理

        参数:
            z: 复数输入张量，形状为(batch_size, M+1)

        返回:
            X_norm: 归一化后的复数张量
            r: 归一化因子
            A: 包络张量
        """
        # 计算当前时刻的归一化因子 r(k) = z*(k)/|z(k)|
        z_current = z[:, -1]  # 当前时刻样本
        r = torch.conj(z_current) / (torch.abs(z_current) + 1e-10)

        # 对整个记忆窗口应用相位归一化
        X_norm = r.unsqueeze(1) * z

        # 计算包络向量 A(k) = [|z(k)|, |z(k-1)|, ..., |z(k-M)|]
        A = torch.abs(z)

        return X_norm, r, A

    # 数据预处理函数
    def create_dataset(self,x, y, test_size=0.2):
        M = self.M
        M2 = self.M2
        # 转换为实部虚部分离格式

        sequences = volterra_nn.create_memory_seq(x,M)  # [N, M+1]

        X_tensor = torch.from_numpy(sequences)
        # targets = volterra_nn.complex_to_real(y)    # [N, 1]
        targets = y

        Y_tensor = torch.from_numpy(y) # (N, 2)
        # Y_tensor = torch.view_as_complex(Y_tensor)
        X_train, X_val, Y_train, Y_val = train_test_split(X_tensor, Y_tensor, test_size=test_size, shuffle=False)
        return [X_train, X_val, Y_train, Y_val]

    def apply_dpd(self, signal,coef = None):
        M = self.M
        M2 = self.M2
        # threshold = self.threshold
        K = self.K
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # 将模型移动到设备上
        self.to(device)
        self.eval()
        sequences = volterra_nn.create_memory_seq(signal, M)  # [N, M+1]
        x = torch.from_numpy(sequences).to(device)
        # if coef is None:
        #     out = self(x)
        #     out_complex = torch.view_as_complex(out).cpu()
        #     y_pred = out_complex.detach().numpy()
        # else:
        out = self(x,coef)
        out_complex = torch.view_as_complex(out).cpu()
        y_pred = out_complex.detach().numpy()
        # y_pred = np.stack()
        return y_pred
    # def train(self):
    #     self.train()

    def modified_gram_schmidt(self, V):
        """改进的Gram-Schmidt正交化"""
        U = V.clone()
        for k in range(V.shape[1]):
            # 归一化当前列
            norm = torch.norm(U[:, k])
            if norm > 1e-8:
                U[:, k] = U[:, k] / norm

            # 投影并减去其他方向的成分
            if k < V.shape[1] - 1:
                proj = (U[:, k].conj() @ U[:, k + 1:]).real
                U[:, k + 1:] = U[:, k + 1:] - U[:, k].unsqueeze(1) * proj
        return U

    def orthogonal_loss(self, basis):
        """
        计算正交但不标准化基函数的损失
        目标：最小化非对角线元素的绝对值
        """
        # 计算Gram矩阵
        G = basis.conj().T @ basis

        # 创建非对角线元素的掩码
        n = G.shape[0]
        mask = ~torch.eye(n, dtype=torch.bool, device=G.device)

        # 提取非对角线元素
        off_diag = G[mask]

        # 计算平均幅度（使用绝对值）
        # return torch.mean(torch.abs(off_diag))
        return torch.sum(torch.abs(off_diag))

    def get_basis_amp(self,x_window):
        """
        x_window: 当前窗口的记忆输入 [batch, (M+1)]
        """
        M = self.M
        K = self.K
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # threshold
        # threshold = torch.from_numpy(self.threshold)
        # threshold_matrix = threshold.unsqueeze(1).t().expand(M + 1, -1)  # (M+1,K) K维度延拓 -1 表示保持K维度不变
        # threshold_matrix = threshold_matrix.to(device) # x_windows已移动到设备
        # x(n)
        xn = x_window[:,-1] #当前信号x(n) (16384,1)
        xn_amp = torch.abs(xn)  #当前信号|x(n)| (16384,1)
        xn_amp_matrix = xn_amp.unsqueeze(1).repeat(1, M + 1).unsqueeze(2).repeat(1, 1, K)  # 当前信号|x(n)| (16384,M+1,K)
        xn_matrix = xn.unsqueeze(1).repeat(1, M + 1).unsqueeze(2).repeat(1, 1, K)  # (16384,(M+1)*K)
        DVR_xn = xn_matrix.view(len(xn), -1)
        DVR_xn_amp = xn_amp_matrix.view(len(xn), -1)

        # x(n-i)
        X_tensor = x_window #记忆信号x(n-i) (16384,M+1)
        X_matrix = X_tensor.unsqueeze(2).repeat(1, 1, K)  # K维度延拓 x(n-i) (16384,M+1,K)
        DVR_X = X_matrix.view(len(X_matrix), -1)    # 展平 x(n-i) (16384,(M+1)*K)

        # |x(n-i)| DVR CORE
        X_amp = torch.abs(X_tensor)  #|x(n-i)| (16384,M+1)
        # amp_matrix = X_amp.unsqueeze(2).repeat(1, 1, K)  # K维度延拓 |x(n-i)| (16384,M+1,K)
        # DVR_amp_matrix = amp_matrix - threshold_matrix  # (16384,M+1,K)
        # ABS_DVR_amp = torch.abs(DVR_amp_matrix)  # (16384,M+1,K)
        # DVR_core = ABS_DVR_amp.view(len(ABS_DVR_amp), -1)    # (16384,(M+1)*K)
        # DVR_amp = self.amp_linear(X_amp)    # (16384,(M+1)*K)
        DVR_amp = self.DVR_layers(X_amp)
        DVR_core = torch.abs(DVR_amp)  # (16384,(M+1)*K)
        # if self.activation == "ABS":
        #     DVR_core = torch.abs(DVR_amp)  # (16384,(M+1)*K)
        # else:
        #     DVR_core = self.act(DVR_amp)


        # theta(n-i) DVR PHASE
        X_phase = torch.angle(X_tensor)  #theta(n-i) (16384,M+1)
        e_j_phase = torch.exp(1j * X_phase)  # (16384,M+1)
        e_j_phase_matrix = e_j_phase.unsqueeze(2).repeat(1, 1, K)  # (16384,M+1,K)
        # DVR_phase = torch.flatten(e_j_phase_matrix)  # (16384,(M+1)*K)
        DVR_phase = e_j_phase_matrix.view(len(e_j_phase_matrix), -1)

        # ABS(|x(n)|-beta) DDR CORE
        # DDR_amp_matrix = xn_amp_matrix - threshold_matrix #(16384,M+1,K)
        # ABS_DDR_amp = torch.abs(DDR_amp_matrix)     # (16384,M+1,K)
        # DDR_core = ABS_DDR_amp.view(len(ABS_DDR_amp), -1) # (16384,(M+1)*K)
        # DDR_amp = self.DDR_linear(X_amp)  # (16384,(M+1)*K)
        # # DDR_amp = self.DDR_linear(xn_amp.unsqueeze(1)) # (16384,(M+1)*K)
        # # DDR_amp = self.DDR_layers(xn_amp.unsqueeze(1))
        # if self.activation == "ABS":
        #     DDR_core = torch.abs(DDR_amp)  # (16384,(M+1)*K)
        # else:
        #     DDR_core = self.act(DDR_amp)

        AMP_Core = DVR_core

        return AMP_Core