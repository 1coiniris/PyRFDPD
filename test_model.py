import matplotlib
# from sympy.printing.pytorch import torch

matplotlib.use('Agg')
# from matplotlib import pyplot as plt
# import matplotlib.pyplot as plt
# from anyio import sleep
import numpy as np
import ast
import torch
import torch.nn as nn
import torch.optim as optim
from scipy.io import savemat
from torch.utils.data import DataLoader, TensorDataset
from pyrfdpd.utils import plot
# import Model.volterra_nn as MCP_NN
# import Model.Mixed_NN as MIX_NN
import Model.DVR as DVR
import Model.gmp as gmp
import Model.DDR as DDR
import Model.DVR_NN as DVR_NN
import Model.Orth_NN as ORTH_NN
import Model.VDTDNN as VDTDNN
import Model.RVTDNN as RVTDNN
import Model.PNRVTDNN as PNRVTDNN
import Model.AKPTDNN as AKPTDNN
import Model.KFC_NN as KFCNN
from Model.KFCNN_VP import KFCNNVP
import Model.VDTDNN_KFC as VDTDNN_KFC
import Model.PNTDNN_KFC as PNTDNN_KFC
import argparse
import time
import os
from function import Function_Calculate as cal, Function_Lib as fun
try:
    from function import KernelExport as kexp
except Exception as _kernel_export_err:  # pragma: no cover
    kexp = None
    print(f'[warn] KernelExport import failed: {_kernel_export_err!r}')
# from function import FunctionAnalyzer as analyzer
# from tqdm import tqdm



# 检查是否有可用的GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(device)

parser = argparse.ArgumentParser(description='PA forward modeling')
parser.add_argument('-log_path', help='log file path to save result')
parser.add_argument('--kfcnn-vp', nargs='?', const='', metavar='CHECKPOINT',
                    help='train KFCNNVP only, or evaluate a saved KFCNNVP checkpoint')
args = parser.parse_args()

file_path = 'results/modeling/'
if args.kfcnn_vp is not None:
    file_path += f'kfcnn_vp/run_{time.strftime("%Y%m%d_%H%M%S")}_{os.getpid()}/'

figure_path = f'{file_path}/figure'
mat_path = f'{file_path}/data'
log_path = f'{file_path}/log'
model_path = f'{file_path}/model'
logger_filename = f"test_OFDM_{time.strftime('%Y%m%d%H')}"

os.makedirs(file_path, exist_ok=True)
os.makedirs(log_path, exist_ok=True)
os.makedirs(figure_path, exist_ok=True)
os.makedirs(mat_path, exist_ok=True)
os.makedirs(model_path, exist_ok=True)

# ===================== 核函数矩阵 / 系数矩阵导出开关 =====================
# 六类模型（DVR / GMP / DVRNN / KFCNN / VDTDNN_KFC / PNTDNN_KFC）正向建模完成后，
# 把核函数矩阵 X (N×P) 与系数 coef (P×1) 导出到 results/modeling/kernel_data/kernel_*.mat，
# 供 matlab/kernel_analysis/ 做频谱/时域对比分析。格式见 docs/kernel_export_contract.md。
EXPORT_KERNEL = 1          # 1: 导出；0: 关闭（不影响原有建模/绘图流程）
KERNEL_N_EXPORT = 16384    # 每个模型导出的样本数（与验证信号长度取小）
kernel_data_dir = f'{file_path}kernel_data'
os.makedirs(kernel_data_dir, exist_ok=True)


def _export_kernel(kind, model_obj, coef=None, **kwargs):
    """正向建模完成后导出核函数与系数（try/except 保护，失败不阻断主流程）。"""
    if not EXPORT_KERNEL or kexp is None:
        return
    kexp.export_model_kernel_safe(
        kind, model_obj, x=x, y=y, coef=coef, fs=fs, bw=BW,
        out_dir=kernel_data_dir, signal_name=signal, model_tag=filename,
        x_train=x_train, y_train=y_train, n_export=KERNEL_N_EXPORT,
        logger=logger, **kwargs)

plot_swich = 1
NMSE_state_list = []
########################## 信号描述 ################################
# signal = '400M' #'LMBA200M'
# signal = 'LMBA200M'
# signal = '100M'
# signal = 'ILC_100M'
# signal = 'ILC_400M'
# signal = 'NXP_100M'
signal = 'OFDM_array_100M_16384QAM'
# signal = 'ILC_OFDM_array_100M_16384'

count = 0
for state in range(1):
    x_train, y_train, x, y, fs, BW = fun.get_data(signal,state = state)
    if plot_swich:
        fun.PA_figure(x,y,fs,figure_path)

    # test_map = []
    # for prefix in ['DVRNN_ReLU_2_10_',]:#'DVRNN_Tanh_5_10','DVRNN_Tanh_7_10','DVRNN_Tanh_7_15']: #'PNRVTDNN_ReLU_10_3_','PNRVTDNN_ReLU_10_5_',
    #     NN_map = fun.generate_NN_map(prefix,2,[[8,8],[12,12],[10,12]],2)
    #     test_map.extend(NN_map)
    # 模型设置
    test_map = [
        # 'DVR_9_10_[0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9]_1e-9',
        # 'DVR_9_15_[0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9]_1e-9',
        # 'DVR_9_20_[0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9]_1e-9',
        # 'DVR_9_25_[0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9]_1e-9',
        # 'DVR_9_30_[0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9]_1e-9',
        # 'DVR_9_35_[0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9]_1e-9',
        # 'DVR_9_40_[0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9]_1e-9',
        # 'DVR_9_45_[0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9]_1e-9',
        # 'DVR_9_50_[0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9]_1e-9',
        # 'DVR_9_55_[0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9]_1e-9',
        # 'DVR_9_7_[0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9]_1e-9',

        # 'GMP_[7, 5, 5]_[10, 5, 5]_[5, 5]',
        # 'GMP_[7, 5, 5]_[10, 10, 10]_[10, 10]',
        # 'GMP_[7, 5, 5]_[20, 10, 10]_[5, 5]',
        # 'GMP_[7, 5, 5]_[20, 15, 15]_[10, 10]',
        # 'GMP_[7, 5, 5]_[25, 15, 15]_[10, 10]',
        # 'GMP_[7, 5, 5]_[25, 15, 15]_[15, 15]',
        # 'GMP_[7, 5, 5]_[25, 20, 20]_[15, 15]',
        # 'GMP_[7, 5, 5]_[25, 20, 20]_[20, 20]',
        # 'GMP_[7, 5, 5]_[30, 20, 20]_[15, 15]',
        # 'GMP_[7, 5, 5]_[30, 25, 25]_[15, 15]',
        # 'GMP_[7, 5, 5]_[30, 25, 25]_[20, 20]',
        # 'GMP_[7, 5, 5]_[30, 15, 15]_[10, 10]',
        # 'GMP_[7, 5, 5]_[35, 15, 15]_[10, 10]',
        # 'GMP_[7, 5, 5]_[40, 15, 15]_[10, 10]',
        # 'GMP_[7, 5, 5]_[40, 25, 25]_[10, 10]',
        # 'GMP_[7, 5, 5]_[40, 25, 25]_[15, 15]',
        #
        # 'DVRNN_Tanh_3_40_6_16_8',
        # 'KFCNN_Tanh_3_40_20_8_8',


        # 'VDTDNN_Tanh_3_40_16',
        # 'VDTDNN_Tanh_3_20_24_20_16',
        # 'VDTDNN_Tanh_3_25_24_20_16',
        # 'VDTDNN_Tanh_3_25_32_32_24',
        # 'VDTDNN_Tanh_3_30_32_32_24',
        # 'VDTDNN_Tanh_3_35_32_32_24',
        # 'VDTDNN_Tanh_3_40_32_32_24',
        # 'VDTDNNKFC_Tanh_3_40_16',
        # 'VDTDNNKFC_Tanh_3_20_24_20_16',
        # 'VDTDNNKFC_Tanh_3_25_24_20_16',
        # 'VDTDNNKFC_Tanh_3_25_32_32_24',
        # 'VDTDNNKFC_Tanh_3_30_32_32_24',
        # 'VDTDNNKFC_Tanh_3_35_32_32_24',
        # 'VDTDNNKFC_Tanh_3_40_32_32_24',
        # 'VDTDNNKFC_Tanh_3_40_32_32_24',

        # 'PNTDNN_Tanh_3_20_16_12_8',
        # # 'PNTDNN_Tanh_3_20_32_32_24',
        # 'PNTDNN_Tanh_3_25_16_12_8',
        # # 'PNTDNN_Tanh_3_25_32_32_24',
        # 'PNTDNN_Tanh_3_30_16_12_8',
        # # 'PNTDNN_Tanh_3_30_32_32_24',
        # 'PNTDNN_Tanh_3_35_16_12_8',
        # 'PNTDNN_Tanh_3_35_32_32_24',
        # 'PNTDNN_Tanh_3_40_16_12_8',
        # 'PNTDNN_Tanh_3_40_32_32_24',

        # 'PNTDNNKFC_Tanh_3_20_16_12_8',
        # 'PNTDNNKFC_Tanh_3_20_32_32_24',
        # 'PNTDNNKFC_Tanh_3_25_16_12_8',
        # 'PNTDNNKFC_Tanh_3_25_32_32_24',
        # 'PNTDNNKFC_Tanh_3_30_16_12_8',
        # 'PNTDNNKFC_Tanh_3_30_32_32_24',
        # 'PNTDNNKFC_Tanh_3_35_16_12_8',
        # 'PNTDNNKFC_Tanh_3_35_32_32_24',
        'PNTDNNKFC_Tanh_3_40_16_12_8',
        # 'PNTDNNKFC_Tanh_3_40_32_32_24',

        # 'KFCNNVP_Tanh_5_40_10_12_12_8',
        # KFCNNVP_激活函数_K_M_M2_相位隐层_幅度隐层1_幅度隐层2
        # 'KFCNNVP_Tanh_3_40_15_12_8_8',
        # 'KFCNNVP_Tanh_3_80_15_12_8_8',
        # 'KFCNN_Tanh_3_20_10_12_8_8',
        # 'KFCNN_Tanh_5_20_10_12_12_8',
        # 'KFCNN_Tanh_3_25_10_12_8_8',
        # 'KFCNN_Tanh_5_25_15_16_12_8',
        # 'KFCNN_Tanh_3_30_10_12_8_8',
        # 'KFCNN_Tanh_5_30_15_16_12_8',
        # 'KFCNN_Tanh_3_35_15_12_8_8',
        # 'KFCNN_Tanh_5_35_20_16_12_8',
        # 'KFCNN_Tanh_3_40_15_12_8_8',
        # 'KFCNN_Tanh_3_40_15_12_8_8',
        # 'PNTDNN_Tanh_3_40_16_12_8',
        # 'PNTDNNKFC_Tanh_3_40_4_16_12_8',

        # 'GMP_[11, 9, 9]_[40, 20, 3]_[4, 4]',
        # 'DVR_7_5_[0.1,0.3,0.4,0.5,0.6,0.8,0.9]_1e-9',
        # 'DVR_9_5_[0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9]_1e-9',
        # 'DVR_9_7_[0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9]_1e-9',
        # 'GMP_[9, 7, 7]_[7, 3, 3]_[2, 2]',
        # 'DVR_7_7_[0.1,0.3,0.4,0.5,0.6,0.8,0.9]_1e-9',
        # 'DVRNN_Tanh_3_7_6_8_8',
        # 'KFCNN_Tanh_5_7_7_8_8',
        # 'VDTDNN_Tanh_3_7_16_14_12',
        # 'PNTDNN_Tanh_3_7_32_32_24',
        # 'VDTDNNKFC_Tanh_3_7_16_14_12',
        # 'PNTDNNKFC_Tanh_3_7_32_32_24',
        # 'VDTDNNKFC_Tanh_3_40_32_32',          # VDTDNN_KFC：activation_K_M_hidden...
        # 'PNTDNNKFC_Tanh_3_40_32_32',        # PNTDNN_KFC：activation_K_M_P_hidden...
        # 'GMP_[7, 5, 5]_[5, 3, 3]_[2, 2]',
        # 'GMP_[7, 5, 5]_[7, 3, 3]_[2, 2]',
        # 'GMP_[9, 7, 7]_[7, 3, 3]_[2, 2]',
        # 'GMP_[11, 9, 9]_[3, 3, 3]_[4, 4]',
        # 'AKPTDNN_ReLU_10_6_4',
        # 'AKPTDNN_Tanh_50_6_4',

        # 'DVRNN_Tanh_2_50_6_12_8',
        # 'KFCNN_Tanh_2_50_19_12',
        # 'PNRVTDNN_Tanh_50_3_32_24_16_12',



        # 'DVRNN_ReLU_1_10_8_8',
        # 'DVRNN_ReLU_1_10_12_8',

        # 'PNRVTDNN_Tanh_10_3_8',
        # 'PNRVTDNN_Tanh_10_3_8_8',
        # 'PNRVTDNN_Tanh_10_3_12_8',
        # # 'PNRVTDNN_Tanh_10_3_12_8_8',
        # 'PNRVTDNN_Tanh_10_3_12_12_8',
        # 'PNRVTDNN_Tanh_10_3_16_12',
        # 'PNRVTDNN_Tanh_10_3_16_12_8',
        # # 'PNRVTDNN_Tanh_10_3_16_12_12',
        # #
        # 'PNRVTDNN_Sigmoid_10_3_8',
        # 'PNRVTDNN_Sigmoid_10_3_8_8',
        # 'PNRVTDNN_Sigmoid_10_3_12_8',
        # # 'PNRVTDNN_Sigmoid_10_3_12_8_8',
        # 'PNRVTDNN_Sigmoid_10_3_12_12_8',
        # 'PNRVTDNN_Sigmoid_10_3_16_12',
        # 'PNRVTDNN_Sigmoid_10_3_16_12_8',
        # # 'PNRVTDNN_Sigmoid_10_3_16_12_12',
        # #
        # 'PNRVTDNN_ReLU_10_3_8',
        # 'PNRVTDNN_ReLU_10_3_8_8',
        # 'PNRVTDNN_ReLU_10_3_12_8',
        # # 'PNRVTDNN_ReLU_10_3_12_8_8',
        # 'PNRVTDNN_ReLU_10_3_12_12_8',
        # 'PNRVTDNN_ReLU_10_3_16_12',
        # 'PNRVTDNN_ReLU_10_3_16_12_8',
        # 'PNRVTDNN_ReLU_10_3_16_12_12',

        # 'VDTDNN_Tanh_10_3_8',
        # 'VDTDNN_Tanh_10_3_12',
        # 'VDTDNN_Tanh_10_3_12_12',
        # 'VDTDNN_Tanh_10_5_12_12',
        # 'VDTDNN_Tanh_10_5_12_12_12',
        # 'VDTDNN_Tanh_10_5_16_16_12',
        # 'VDTDNN_Tanh_10_5_16_12_12',
        #
        # 'VDTDNN_Sigmoid_10_3_8',
        # 'VDTDNN_Sigmoid_10_3_12',
        # 'VDTDNN_Sigmoid_10_3_12_12',
        # 'VDTDNN_Sigmoid_10_5_12_12',
        # 'VDTDNN_Sigmoid_10_5_12_12_12',
        # 'VDTDNN_Sigmoid_10_5_16_16_12',
        # 'VDTDNN_Sigmoid_10_5_16_12_12',
        #
        # 'VDTDNN_ReLU_10_3_8',
        # 'VDTDNN_ReLU_10_3_12',
        # 'VDTDNN_ReLU_10_3_12_12',
        # 'VDTDNN_ReLU_10_5_12_12',
        # 'VDTDNN_ReLU_10_5_12_12_12',
        # 'VDTDNN_ReLU_10_5_16_16_12',
        # 'VDTDNN_ReLU_10_5_16_12_12',

        # 'DDR_2_9_7',
        # 'DDR_7_7',
        # 'DDR_9_7',
        # 'GMP_[5, 5, 5]_[5, 5, 5]_[2, 2]',
        # 'GMP_[7, 5, 5]_[5, 5, 5]_[2, 2]',
        # 'GMP_[7, 3, 3]_[5, 3, 3]_[2, 2]',
        # 'GMP_[9, 3, 3]_[5, 3, 3]_[2, 2]',
        # 'GMP_[9, 5, 5]_[5, 5, 5]_[2, 2]',
        # 'GMP_[9, 7, 7]_[5, 5, 5]_[2, 2]',
        # 'GMP_[9, 7, 7]_[5, 5, 5]_[3, 3]',
        #
        ]

    total_train = 1
    nn_train_para = [0.001, 1000, 512]  # PNTDNN、VDTDNN [学习率, epochs, batch_size]
    if args.kfcnn_vp is not None:
        test_map = ['KFCNNVP_Tanh_3_80_15_12_8_8']
        total_train = 0 if args.kfcnn_vp else 1

    NMSE_list = []



    for test_state in test_map:
        count = count + 1
        Model = test_state.split('_')

        filename = f"Modeling_{time.strftime('%Y%m%d%H')}"
        if count ==1:
            logger = fun.create_logger(args.log_path or log_path, filename)

        if Model[0] == 'DVR':  # DVR [K,M]
            # 参数设置
            M = ast.literal_eval(Model[2])
            threshold = ast.literal_eval(Model[3])
            K = len(threshold)

            filename = f"DVR_K{K}_M{M}_threshold{threshold}_{time.strftime('%Y%m%d%H%M')}"
            logger.info(f'------signal BW{BW / 1e6}M fs{fs / 1e6}MHz------')

            # print(f'------------------------{Model}_M{M}_{layer_dims}_{activation}-------------------------------')
            logger.info(f'------------------------{Model[0]}_M{M}_K{K}-------------------------------')
            # 初始化模型
            dvr = DVR.DVR(M=M, threshold=threshold)
            coef = dvr.DVR_e(x_train, y_train, alpha=1e-7)
            y_pred = dvr.DVR_v(x_train, coef)
            logger.info(f'{Model[0]} train NMSE:')
            NMSE = cal.nmse(y_train[M + 11:], y_pred[M + 11:], logger, 1)
            y_pred = dvr.DVR_v(x, coef)
            logger.info(f'{Model[0]} coef num {len(coef)}')
            _export_kernel('DVR', dvr, coef)

        if Model[0] == 'GMP':
            K = ast.literal_eval(Model[1])  # [int(num) for num in re.findall(r'\d+', Model[1])]
            L = ast.literal_eval(Model[2])  # [int(num) for num in re.findall(r'\d+', Model[2])]
            M = ast.literal_eval(Model[3])  # [int(num) for num in re.findall(r'\d+', Model[3])]
            GMP = gmp.GMP(K, L, M)
            filename = f"GMP_K{K}_L{L}_M{M}_{time.strftime('%Y%m%d%H%M')}"
            logger.info(f'----------------{Model[0]}_K{K}_L{L}_M{M}--------------------')
            start_time = time.time()  # 记录开始时间
            coef = GMP.model_e(x_train, y_train,alpha=1e-7)
            end_time = time.time()  # 记录结束时间
            elapsed_time = end_time - start_time
            # logger.info(f"model train time: {elapsed_time:.6f} s")
            y_pred = GMP.model_v(x_train, coef)
            logger.info(f'{Model[0]} train NMSE:')
            NMSE = cal.nmse(y_train[max(M)+max(L) + 11:], y_pred[max(M)+max(L)  + 11:], logger, 1)
            logger.info(f'{Model[0]} coef num {len(coef)}')
            y_pred = GMP.model_v(x, coef)
            _export_kernel('GMP', GMP, coef)

        if Model[0] == 'DDR':
            r = ast.literal_eval(Model[1])
            K = ast.literal_eval(Model[2])  # [int(num) for num in re.findall(r'\d+', Model[1])]
            M = ast.literal_eval(Model[3])  # [int(num) for num in re.findall(r'\d+', Model[3])]
            ddr = DDR.DDR(r, K, M)

            filename = f"DDR_R{r}_K{K}_M{M}_{time.strftime('%Y%m%d%H%M')}"
            logger.info(f'----------------{Model[0]}_R{r}_K{K}_M{M}--------------------')
            start_time = time.time()  # 记录开始时间
            coef = ddr.model_e(x_train, y_train,alpha=1e-9)
            end_time = time.time()  # 记录结束时间
            elapsed_time = end_time - start_time
            # logger.info(f"model train time: {elapsed_time:.6f} s")
            y_pred = ddr.model_v(x_train)
            logger.info(f'{Model[0]} train NMSE:')
            NMSE = cal.nmse(y_train[M + 11:], y_pred[M + 11:], logger, 1)
            logger.info(f'{Model[0]} coef num {len(coef)}')
            y_pred = ddr.model_v(x)

        if Model[0] == 'AKPTDNN':
            # AKPTDNN: M_taps, L, P  (P * L = 24 for complexity control)
            # Config: 'AKPTDNN_10_24_1' -> M_taps=10, L=24, P=1
            #         'AKPTDNN_10_12_2' -> M_taps=10, L=12, P=2
            #         'AKPTDNN_10_8_3'  -> M_taps=10, L=8,  P=3
            #         'AKPTDNN_10_6_4'  -> M_taps=10, L=6,  P=4
            activation = Model[1]
            M_taps = ast.literal_eval(Model[2])
            L = ast.literal_eval(Model[3])
            P = ast.literal_eval(Model[4])

            model_path = f"{file_path}save/{Model[0]}_M{M_taps}_L{L}_P{P}_{time.strftime('%Y%m%d%H%M')}.pt"
            logger.info(f'------signal BW{BW / 1e6}M fs{fs / 1e6}MHz------')
            logger.info(f'------------------------{Model[0]}_M{M_taps}_L{L}_P{P}-------------------------------')

            # Initialize model
            model = AKPTDNN.AKPTDNN(M_taps=M_taps, L=L, P=P, activation=activation).to(device)
            fun.model_structure(model, logger)

            # Compute FLOPs and parameters
            flops, n_params = model.get_FLOPs_and_params()
            logger.info(f'AKPTDNN FLOPs: {flops}, Parameters: {n_params}')

            if total_train == 1:
                # Train from scratch (paper: lr=1e-4, epochs=2000, batch_size=2000)
                model.model_train(
                    x_train, y_train, model_path, logger, 1,
                    para=[0.001,1000,512]
                )
                model.load_state_dict(torch.load(model_path))
                logger.info(f"-------------------load model: {model_path}---------------------")

                start_time = time.time()
                y_pred = model.apply_dpd(x)
                end_time = time.time()
                elapsed_time = end_time - start_time
                logger.info(f"model prediction time: {elapsed_time:.6f} s")
            else:
                # Load pretrained model
                model.load_state_dict(torch.load(model_path))
                logger.info(f"-------------------load model: {model_path}---------------------")
                start_time = time.time()
                y_pred = model.apply_dpd(x)
                end_time = time.time()
                elapsed_time = end_time - start_time
                logger.info(f"model prediction time: {elapsed_time:.6f} s")

        if Model[0] == 'KFCNNVP':
            # 参数设置
            activation = Model[1]
            K = ast.literal_eval(Model[2])
            M = ast.literal_eval(Model[3])
            M2 = ast.literal_eval(Model[4])
            phase_layer = ast.literal_eval(Model[5])

            power = False       # True 输入 [|x|, |x|²]，False 只输入 |x|
            whiten = False      # 仅用训练子集计算白化，训练后合并到首层
            input_size = 2 * (M + 1) if power else M + 1
            output_size = (M2 + 1) * K
            layer_dims = [input_size]
            for size_str in Model[6:]:
                layer_dims.append(ast.literal_eval(size_str))
            layer_dims.append(output_size)
            layer_dims_phase = [2 * (M + 1), phase_layer, 2 * output_size]

            model_name = f'{Model[0]}_M{M}_M2{M2}_K{K}_layer{layer_dims}_Phase{layer_dims_phase}_{activation}'
            model_path = f"{file_path}save/{model_name}_{time.strftime('%Y%m%d%H%M%S')}.pt"
            logger.info(f'------signal BW{BW / 1e6}M fs{fs / 1e6}MHz------')

            trained_model = args.kfcnn_vp or ''  # total_train=0 时填写 KFCNNVP 权重路径
            if total_train == 1:
                logger.info(f'------------------------{model_name}------------------------')
                seed = 0
                # 只固定本模型的初始化，避免改变后续 KFCNN 的随机状态。
                with torch.random.fork_rng(devices=[]):
                    torch.random.default_generator.manual_seed(seed)
                    model = KFCNNVP(layer_dims, layer_dims_phase, K, M, M2, activation,
                                    power=power, linear_memory=False).to(device)
                fun.model_structure(model, logger)
                os.makedirs(f'{file_path}save', exist_ok=True)
                model.model_train(x_train, y_train, model_path, logger, 1, para=[0.0025, 3000],
                                  whiten=whiten, signal=signal, seed=seed)
            else:
                if not trained_model:
                    raise ValueError('KFCNNVP: total_train=0 时请在 trained_model 中填写 .pt 路径')
                model_path = trained_model
                model = KFCNNVP.load_checkpoint(model_path, signal).to(device)
                fun.model_structure(model, logger)
                logger.info(f"load model: {model_path}")

            model.eval()
            M = model.M
            coef = model.coef
            with torch.no_grad():
                x_coef_window = model.windows(x_train)
                y_pred_train = model.DVR_NN_v(x_coef_window, coef).cpu().numpy()
                logger.info(f'{Model[0]} train NMSE:')
                cal.nmse(y_train[M + 11:], y_pred_train[11:], logger, 1)

                # 正向建模。完整窗口的首行对应 y[M]，统一从第 80 个延时起评估
                start_time = time.time()
                eval_start = max(80, M)
                x_val_window = model.windows(x)[eval_start - M:]
                y_pred = model.DVR_NN_v(x_val_window, coef).cpu().numpy()
            logger.info(f"model prediction time: {time.time() - start_time:.6f} s")
            logger.info(f'COEF number: {len(coef)}')

            # 导出核函数矩阵与系数
            filename = f"{Model[0]}_M{M}_M2{model.M2}_K{model.K}_{model.activation}_{time.strftime('%Y%m%d%H%M%S')}"
            _export_kernel('KFCNN', model, coef, row_start=eval_start,
                           source_file=model_path, dtype='double',
                           extra_info=dict(power=int(model.power), linear_memory=int(model.linear_memory)))

            NMSE, ACLR, NMSE_pred, ACLR_pred = fun.calculate_CRZ(
                x[eval_start:], y[eval_start:], y_pred, fs, BW, figure_path, Model[0], 1, logger, type='model')
            continue

        if Model[0] == 'KFCNN':
            # 参数设置
            # model = ['Tanh', 5, 20, 20]
            activation = Model[1]
            K = ast.literal_eval(Model[2])  # 分段数，可修改
            M = ast.literal_eval(Model[3])
            M2 = ast.literal_eval(Model[4])
            phase_layer = ast.literal_eval(Model[5])

            layer_dims = []

            input_size = M+1  # 输入维度
            output_size = (M2+1)*K  # 输出维度
            layer_dims.append(input_size)
            for size_str in Model[6:]:
                size = ast.literal_eval(size_str)
                layer_dims.append(size)
            layer_dims.append(output_size)
            layer_dims_phase = [2 * (M + 1), phase_layer,phase_layer, (M2 + 1) * K * 2]
            model_path = f"{file_path}save/{Model[0]}_M{M}_M2{M2}_K{K}_layer{layer_dims}_Phase{layer_dims_phase}_{activation}_{time.strftime('%Y%m%d%H%M')}.pt"

            # trained_model = 'results/20250519/save/OB_DVR_NN_M15_K3_Tanh_202507201242.pt'# 好用
            trained_model = 'results/20250519/save/VD_DVR_NN_M30_M231_K3_Tanh_202508051529.pt' #很好
            # trained_model = 'results/20250519/save/VD_DVR_NN_M10_K1_Tanh_202508031410.pt' #LMBA
            logger.info(f'------signal BW{BW / 1e6}M fs{fs / 1e6}MHz------')
            logger.info(f'------------------------{Model[0]}_M{M}_M2{M2}_K{K}_layer{layer_dims}_Phase{layer_dims_phase}_{activation}-------------------------------')
            # 初始化模型
            model = KFCNN.KFC_NN(layer_dims=layer_dims,layer_dims_phase=layer_dims_phase, K=K, M=M,M2=M2, activation=activation).to(device)
            fun.model_structure(model, logger)


            if total_train == 1:
                # model.load_state_dict(torch.load(trained_model))
                model.model_train(x_train,y_train,model_path, logger,1,para=[0.001,1000,512,1e-5,0])
                model.load_state_dict(torch.load(model_path))
                logger.info(f"-------------------load model: {model_path}---------------------")
                start_time = time.time()  # 记录开始时间
                # 提取参数
                x_coef = x_train[:]
                y_coef = y_train[:]
                x_coef_tensor = torch.from_numpy(x_coef).to(device)
                y_coef_tensor = torch.from_numpy(y_coef).to(device)
                sequences = fun.create_memory_seq(x_coef, M)  # [N, M+1]
                x_coef_window = torch.from_numpy(sequences).to(device)
                y_sequences = fun.create_memory_seq(y_coef, M)  # [N, M+1]
                y_coef_window = torch.from_numpy(y_sequences).to(device)
                model.coef = model.DVR_NN_e(x_coef_window,y_coef_tensor,alpha=1e-5,pri=1)

                y_pred = model.DVR_NN_v(x_coef_window,model.coef).cpu().detach().numpy()
                logger.info(f'{Model[0]} train NMSE:')
                NMSE = cal.nmse(y_train[M + 11:], y_pred[M + 11:], logger, 1)

                x_val = x[:]
                sequences = fun.create_memory_seq(x_val, M)  # [N, M+1]
                x_val_window = torch.from_numpy(sequences).to(device)
                # y_pred = torch.view_as_complex(model(x_val_window).cpu().detach()).numpy()
                y_pred = model.DVR_NN_v(x_val_window,model.coef).cpu().detach().numpy()
                end_time = time.time()  # 记录结束时间
                elapsed_time = end_time - start_time
                logger.info(f"model prediction time: {elapsed_time:.6f} s")
                logger.info(f'COEF number: {len(model.coef)} ')
                # NMSE, ACLR, NMSE_pred, ACLR_pred = fun.calculate_CRZ(x, y, y_pred, fs, BW, figure_path, Model[0], 1,logger, type='model')
            else:
                N_train = min(50000,len(x_train))
                model.load_state_dict(torch.load(trained_model))
                # 提取参数
                x_coef = x_train[0:N_train - 1]
                y_coef = y_train[0:N_train - 1]
                x_coef_tensor = torch.from_numpy(x_coef).to(device)
                y_coef_tensor = torch.from_numpy(y_coef).to(device)
                sequences = fun.create_memory_seq(x_coef, M)  # [N, M+1]
                x_coef_window = torch.from_numpy(sequences).to(device)
                y_sequences = fun.create_memory_seq(y_coef, M)  # [N, M+1]
                y_coef_window = torch.from_numpy(y_sequences).to(device)
                coef = model.DVR_NN_e(x_coef_window,y_coef_tensor,alpha=5e-3,pri=1)
                logger.info(f"model coef number: {len(coef)} ")
                # 建模
                sequences = fun.create_memory_seq(x, M)  # [N, M+1]
                x_window = torch.from_numpy(sequences).to(device)
                y_pred = model.DVR_NN_v(x_window,coef).cpu().detach().numpy()
                X = model.get_basis(x_window)
            # ===== 导出 KFCNN 核函数矩阵与系数 =====
            filename = f"KFCNN_M{M}_M2{M2}_K{K}_{activation}_{time.strftime('%Y%m%d%H%M')}"
            _export_kernel('KFCNN', model, getattr(model, 'coef', None))

        if Model[0] == 'AKFCNN':
            # 参数设置
            # model = ['Tanh', 5, 20, 20]
            activation = Model[1]
            K = ast.literal_eval(Model[2])  # 分段数，可修改
            M = ast.literal_eval(Model[3])
            M2 = ast.literal_eval(Model[4])
            phase_layer = ast.literal_eval(Model[5])

            layer_dims = []

            input_size = M2+1  # 输入维度
            output_size = (M2+1)*K  # 输出维度
            layer_dims.append(input_size)
            for size_str in Model[6:]:
                size = ast.literal_eval(size_str)
                layer_dims.append(size)
            layer_dims.append(output_size)
            layer_dims_phase = [2 * (M2 + 1), phase_layer, (M2 + 1) * K * 2]
            model_path = f"{file_path}save/{Model[0]}_M{M}_M2{M2}_K{K}_layer{layer_dims}_Phase{layer_dims_phase}_{activation}_{time.strftime('%Y%m%d%H%M')}.pt"

            trained_model = 'results/modeling/save/AKFCNN_M40_M25_K5_layer[6, 8, 8, 30]_Phase[12, 12, 60]_Tanh_202612222132.pt' # 相位归一化->BO->幅度/相位核, 复系数输出
            logger.info(f'------signal BW{BW / 1e6}M fs{fs / 1e6}MHz------')
            logger.info(f'------------------------{Model[0]}_M{M}_M2{M2}_K{K}_layer{layer_dims}_Phase{layer_dims_phase}_{activation}-------------------------------')
            # 初始化模型
            model = KFCNN.AKFCNN(layer_dims=layer_dims,layer_dims_phase=layer_dims_phase, K=K, M=M,M2=M2, activation=activation).to(device)
            fun.model_structure(model, logger)


            if total_train == 1:
                # model.load_state_dict(torch.load(trained_model))
                # 复系数输出层与 DVR_NN_e 已完全一致，不再需要 LS_step 的折中训练
                model.model_train(x_train,y_train,model_path, logger,1,para=[0.001,1000,512,1e-5,0])
                model.load_state_dict(torch.load(model_path))
                logger.info(f"-------------------load model: {model_path}---------------------")
                start_time = time.time()  # 记录开始时间
                # 提取参数
                x_coef = x_train[:]
                y_coef = y_train[:]
                x_coef_tensor = torch.from_numpy(x_coef).to(device)
                y_coef_tensor = torch.from_numpy(y_coef).to(device)
                sequences = fun.create_memory_seq(x_coef, M)  # [N, M+1]
                x_coef_window = torch.from_numpy(sequences).to(device)
                y_sequences = fun.create_memory_seq(y_coef, M)  # [N, M+1]
                y_coef_window = torch.from_numpy(y_sequences).to(device)
                model.coef = model.DVR_NN_e(x_coef_window,y_coef_tensor,alpha=1e-5,pri=1)

                y_pred = model.DVR_NN_v(x_coef_window,model.coef).cpu().detach().numpy()
                logger.info(f'{Model[0]} train NMSE:')
                NMSE = cal.nmse(y_train[M + 11:], y_pred[M + 11:], logger, 1)

                x_val = x[:]
                sequences = fun.create_memory_seq(x_val, M)  # [N, M+1]
                x_val_window = torch.from_numpy(sequences).to(device)
                # y_pred = torch.view_as_complex(model(x_val_window).cpu().detach()).numpy()
                y_pred = model.DVR_NN_v(x_val_window,model.coef).cpu().detach().numpy()
                end_time = time.time()  # 记录结束时间
                elapsed_time = end_time - start_time
                logger.info(f"model prediction time: {elapsed_time:.6f} s")
                logger.info(f'COEF number: {len(model.coef)} ')
                # NMSE, ACLR, NMSE_pred, ACLR_pred = fun.calculate_CRZ(x, y, y_pred, fs, BW, figure_path, Model[0], 1,logger, type='model')
            else:
                N_train = min(50000,len(x_train))
                model.load_state_dict(torch.load(trained_model))
                # 提取参数
                x_coef = x_train[0:N_train - 1]
                y_coef = y_train[0:N_train - 1]
                x_coef_tensor = torch.from_numpy(x_coef).to(device)
                y_coef_tensor = torch.from_numpy(y_coef).to(device)
                sequences = fun.create_memory_seq(x_coef, M)  # [N, M+1]
                x_coef_window = torch.from_numpy(sequences).to(device)
                y_sequences = fun.create_memory_seq(y_coef, M)  # [N, M+1]
                y_coef_window = torch.from_numpy(y_sequences).to(device)
                coef = model.DVR_NN_e(x_coef_window,y_coef_tensor,alpha=5e-3,pri=1)
                logger.info(f"model coef number: {len(coef)} ")
                # 建模
                sequences = fun.create_memory_seq(x, M)  # [N, M+1]
                x_window = torch.from_numpy(sequences).to(device)
                y_pred = model.DVR_NN_v(x_window,coef).cpu().detach().numpy()
                X = model.get_basis(x_window)
            # ===== 导出 KFCNN 核函数矩阵与系数 =====
            filename = f"KFCNN_M{M}_M2{M2}_K{K}_{activation}_{time.strftime('%Y%m%d%H%M')}"
            _export_kernel('KFCNN', model, getattr(model, 'coef', None))


        if Model[0] == 'DVRNN':
            # 参数设置
            activation = Model[1]
            K = ast.literal_eval(Model[2])
            M = ast.literal_eval(Model[3])
            term = ast.literal_eval(Model[4])
            layer_dims = []

            P = 1
            input_size = (M+1)   # 输入维度
            output_size = (M+1)*K*P  # 输出维度
            layer_dims.append(input_size)
            for size_str in Model[5:]:
                size = ast.literal_eval(size_str)
                layer_dims.append(size)
            layer_dims.append(output_size)

            model_path = f"{file_path}save/{Model[0]}_M{M}_K{K}_layer_{layer_dims}_{activation}_{time.strftime('%Y%m%d%H%M')}.pt"
            trained_model = 'tests/20250826/model/OB_DVR_NN_M30_K3_Tanh_202508261803.pt'  # LMBA
            logger.info(f'------signal BW{BW / 1e6}M fs{fs / 1e6}MHz------')
            logger.info(f'------------------------{Model[0]}_M{M}_K{K}_term{term}_layer{layer_dims}_{activation}-------------------------------')

            # 初始化模型
            model = DVR_NN.DVR_NN(layer_dims, K=K, M=M, activation=activation,term=term).to(device)
            fun.model_structure(model, logger)

            if total_train == 1:
                # model.load_state_dict(torch.load(trained_model))
                # 训练前的模型参数
                model.model_train(x_train,y_train,model_path, logger,1,para = [0.001,1000,512,1e-2,0])
                # 训练后的模型参数
                model.load_state_dict(torch.load(model_path))
                logger.info(f"-------------------load model: {model_path}--------------------  -")
                # 提取参数
                x_coef = x_train[:]
                y_coef = y_train[:]
                x_coef_tensor = torch.from_numpy(x_coef).to(device)
                y_coef_tensor = torch.from_numpy(y_coef).to(device)
                sequences = fun.create_memory_seq(x_coef, M)  # [N, M+1]
                x_coef_window = torch.from_numpy(sequences).to(device)
                y_sequences = fun.create_memory_seq(y_coef, M)  # [N, M+1]
                y_coef_window = torch.from_numpy(y_sequences).to(device)
                model.coef = model.DVR_NN_e(x_coef_window,y_coef_tensor,alpha=1e-5,pri=1)
                # coef = model.DVR_NN_e(x_train, y_train,alpha=5e-2)
                # y_pred = model.DVR_NN_v(x_train,coef)
                y_pred = model.DVR_NN_v(x_coef_window,model.coef).cpu().detach().numpy()
                # y_pred = torch.view_as_complex(model(x_coef_window).cpu().detach()).numpy()
                # y_pred = model.apply_dpd(x_train,model.coef)
                logger.info(f'{Model[0]} train NMSE:')
                NMSE = cal.nmse(y_train[M + 11:], y_pred[M + 11:], logger, 1)

                start_time = time.time()  # 记录开始时间
                # y_pred = model.apply_dpd(x)
                # y_pred = model.DVR_NN_v(x,coef)
                x_val = x[:]
                sequences = fun.create_memory_seq(x_val, M)  # [N, M+1]
                x_val_window = torch.from_numpy(sequences).to(device)

                # y_pred = torch.view_as_complex(model(x_val_window).cpu().detach()).numpy()
                y_pred = model.DVR_NN_v(x_val_window,model.coef).cpu().detach().numpy()
                end_time = time.time()  # 记录结束时间
                elapsed_time = end_time - start_time
                logger.info(f"model prediction time: {elapsed_time:.6f} s")
                logger.info(f'COEF number: {len(model.coef)} ')
            else:
                N_train = min(5000,len(x_train))
                model.load_state_dict(torch.load(trained_model))
                coef = model.DVR_NN_e(x_train[0:N_train-1],y_train[0:N_train-1])
                y_pred = model.DVR_NN_v(x,coef)
                sequences = fun.create_memory_seq(x, M)  # [N, M+1]
                x_window = torch.from_numpy(sequences).to(device)
                X = model.get_basis(x_window)
            # ===== 导出 DVRNN 核函数矩阵与系数 =====
            filename = f"DVRNN_M{M}_K{K}_term{term}_{activation}_{time.strftime('%Y%m%d%H%M')}"
            _export_kernel('DVRNN', model, getattr(model, 'coef', None))

        if Model[0] == 'VDTDNNKFC':
            # 参数设置：'VDTDNN_KFC_<activation>_<K>_<M>[_hidden...]'
            #   前馈网络：|x(n-i)|^1..K -> 每个抽头一个幅度函数 A_i
            #   核函数：phi_i = A_i * (cos(theta)+j sin(theta)) = A_i e^{j theta(n-i)}
            #   输出：y = sum_i coef_i * phi_i，coef 用复数 LS 求解
            activation = Model[1]
            K = ast.literal_eval(Model[2])
            M = ast.literal_eval(Model[3])
            layer_dims = [K * (M + 1)]          # 输入：K 个幂次的记忆包络
            for size_str in Model[4:]:
                layer_dims.append(ast.literal_eval(size_str))
            layer_dims.append(M + 1)            # 每个抽头一个幅度函数 -> P=M+1

            model_path = f"{file_path}save/{Model[0]}_M{M}_K{K}_layer_{layer_dims}_{activation}_{time.strftime('%Y%m%d%H%M')}.pt"
            trained_model = ''                  # total_train=0 时在这里填已有 .pt 路径
            logger.info(f'------signal BW{BW / 1e6}M fs{fs / 1e6}MHz------')
            logger.info(f'------------------------{Model[0]}_M{M}_K{K}_layer{layer_dims}_{activation}-------------------------------')

            model = VDTDNN_KFC.VDTDNN_KFC(layer_dims, M=M, K=K, activation=activation).to(device)
            fun.model_structure(model, logger)

            if total_train == 1:
                model.model_train(x_train, y_train, model_path, logger, 1, para=[0.001, 1000, 512, 1e-5, 0])
                model.load_state_dict(torch.load(model_path))
                logger.info(f"-------------------load model: {model_path}---------------------")
            else:
                assert trained_model, 'VDTDNN_KFC: total_train=0 时请在 trained_model 中填写 .pt 路径'
                model.load_state_dict(torch.load(trained_model))

            # 冻结核函数网络，用复数 LS 提取 LIP 系数
            sequences = fun.create_memory_seq(x_train, M)  # [N, M+1]
            x_coef_window = torch.from_numpy(sequences).to(device)
            y_coef_tensor = torch.from_numpy(y_train).to(device)
            model.coef = model.DVR_NN_e(x_coef_window, y_coef_tensor, alpha=1e-5, pri=1)
            y_pred = model.DVR_NN_v(x_coef_window, model.coef).cpu().detach().numpy()
            logger.info(f'{Model[0]} train NMSE:')
            NMSE = cal.nmse(y_train[M + 11:], y_pred[M + 11:], logger, 1)

            start_time = time.time()
            sequences = fun.create_memory_seq(x, M)        # [N, M+1]
            x_val_window = torch.from_numpy(sequences).to(device)
            y_pred = model.DVR_NN_v(x_val_window, model.coef).cpu().detach().numpy()
            elapsed_time = time.time() - start_time
            logger.info(f"model prediction time: {elapsed_time:.6f} s")
            logger.info(f'COEF number: {len(model.coef)} ')
            # ===== 导出 VDTDNN_KFC 核函数矩阵与系数 =====
            filename = f"VDTDNN_KFC_M{M}_K{K}_layer{layer_dims}_{activation}_{time.strftime('%Y%m%d%H%M')}"
            _export_kernel('VDTDNN_KFC', model, getattr(model, 'coef', None))

        if Model[0] == 'PNTDNNKFC':
            # 参数设置：'PNTDNN_KFC_<activation>_<K>_<M>_<P>[_hidden...]'
            #   相位归一化后，前馈网络输出 P 个核函数的实部/虚部（2P 个实数）
            #   线性组合得到归一化域输出，再乘 conj(r) 做输出相位恢复
            activation = Model[1]
            K = ast.literal_eval(Model[2])
            M = ast.literal_eval(Model[3])
            # P = ast.literal_eval(Model[4])
            input_size = 2 * (M + 1) + K * (M + 1) - 1   # [Re(X_norm), Im 去掉当前, |x|^1..K]
            layer_dims = [input_size]
            for size_str in Model[4:]:
                layer_dims.append(ast.literal_eval(size_str))
            # layer_dims.append(2 * P)            # 实部 + 虚部

            model_path = f"{file_path}save/{Model[0]}_M{M}_K{K}_layer_{layer_dims}_{activation}_{time.strftime('%Y%m%d%H%M')}.pt"
            trained_model = 'results/modeling/save/PNTDNNKFC_M40_K3_P4_layer_[204, 16, 12, 8]_Tanh_202612201502.pt'                  # total_train=0 时在这里填已有 .pt 路径
            logger.info(f'------signal BW{BW / 1e6}M fs{fs / 1e6}MHz------')
            logger.info(f'------------------------{Model[0]}_M{M}_K{K}_layer{layer_dims}_{activation}-------------------------------')

            model = PNTDNN_KFC.PNTDNN_KFC(layer_dims, M=M, K=K, activation=activation).to(device)
            fun.model_structure(model, logger)

            if total_train == 1:
                model.model_train(x_train, y_train, model_path, logger, 1, para=[0.001, 1000, 512, 1e-5, 0])
                model.load_state_dict(torch.load(model_path))
                logger.info(f"-------------------load model: {model_path}---------------------")
            else:
                assert trained_model, 'PNTDNN_KFC: total_train=0 时请在 trained_model 中填写 .pt 路径'
                model.load_state_dict(torch.load(trained_model))

            # 冻结核函数网络，用复数 LS 提取 LIP 系数（get_basis 已含输出相位恢复）
            sequences = fun.create_memory_seq(x_train, M)  # [N, M+1]
            x_coef_window = torch.from_numpy(sequences).to(device)
            y_coef_tensor = torch.from_numpy(y_train).to(device)
            model.coef = model.DVR_NN_e(x_coef_window, y_coef_tensor, alpha=1e-5, pri=1)
            y_pred = model.DVR_NN_v(x_coef_window, model.coef).cpu().detach().numpy()
            logger.info(f'{Model[0]} train NMSE:')
            NMSE = cal.nmse(y_train[M + 11:], y_pred[M + 11:], logger, 1)

            start_time = time.time()
            sequences = fun.create_memory_seq(x, M)        # [N, M+1]
            x_val_window = torch.from_numpy(sequences).to(device)
            y_pred = model.DVR_NN_v(x_val_window, model.coef).cpu().detach().numpy()
            elapsed_time = time.time() - start_time
            logger.info(f"model prediction time: {elapsed_time:.6f} s")
            logger.info(f'COEF number: {len(model.coef)} ')
            # ===== 导出 PNTDNN_KFC 核函数矩阵与系数 =====
            filename = f"PNTDNN_KFC_M{M}_K{K}_layer{layer_dims}_{activation}_{time.strftime('%Y%m%d%H%M')}"
            _export_kernel('PNTDNN_KFC', model, getattr(model, 'coef', None))

        if Model[0] == 'PNTDNN':
            activation = Model[1]
            K = ast.literal_eval(Model[2])
            M = ast.literal_eval(Model[3])
            layer_dims = []

            input_size = 2 * (M + 1) + K * (M + 1)-1  # 输入维度
            output_size = 2  # 输出维度
            layer_dims.append(input_size)
            for size_str in Model[4:]:
                size = ast.literal_eval(size_str)
                layer_dims.append(size)
            layer_dims.append(output_size)
            model_path = f"{file_path}save/{Model[0]}_M{M}_K{K}_Layer_{layer_dims}_{activation}_{time.strftime('%Y%m%d%H%M')}.pt"

            trained_model = 'results/20250519/save/VDTDNN_M15_Tanh_202507292246.pt'  # 400M
            logger.info(f'------signal BW{BW / 1e6}M fs{fs / 1e6}MHz------')
            logger.info(f'------------------------{Model[0]}_M{M}_K{K}_layer{layer_dims}_{activation}-------------------------------')
            # 初始化模型
            model = PNRVTDNN.PNRVTDNN(layer_dims, M=M, K=K, activation=activation).double().to(device)
            fun.model_structure(model, logger)

            if total_train == 1:
                # model.load_state_dict(torch.load(trained_model))
                model.model_train(x_train, y_train, model_path, logger, para=nn_train_para)
                model.load_state_dict(torch.load(model_path))
                logger.info(f"-------------------load model: {model_path}---------------------")
                start_time = time.time()  # 记录开始时间
                y_pred = model.apply_dpd(x)#, model.coef)
                end_time = time.time()  # 记录结束时间
                elapsed_time = end_time - start_time
                logger.info(f"model prediction time: {elapsed_time:.6f} s")
            else:
                # N_train = min(50000, len(x_train))
                model.load_state_dict(torch.load(trained_model))
                logger.info(f"-------------------load model: {model_path}---------------------")
                start_time = time.time()  # 记录开始时间
                y_pred = model.apply_dpd(x)#, model.coef)
                end_time = time.time()  # 记录结束时间
                elapsed_time = end_time - start_time
                logger.info(f"model prediction time: {elapsed_time:.6f} s")

        if Model[0] == 'VDTDNN':
            activation = Model[1]
            K = ast.literal_eval(Model[2])
            M = ast.literal_eval(Model[3])
            layer_dims = []

            input_size = K * (M + 1)  # 输入维度
            output_size = 1 * (M + 1)  # 输出维度
            layer_dims.append(input_size)
            for size_str in Model[4:]:
                size = ast.literal_eval(size_str)
                layer_dims.append(size)
            layer_dims.append(output_size)

            model_path = f"{file_path}save/{Model[0]}_M{M}_K{K}_Layer_{layer_dims}_{activation}_{time.strftime('%Y%m%d%H%M')}.pt"

            # trained_model = 'results/20250519/save/OB_DVR_NN_M15_K3_Tanh_202507201242.pt'# 好用
            # trained_model = 'results/20250519/save/OB_DVR_NN_M30_K1_Tanh_202507262149.pt' #很好
            trained_model = 'results/20250519/save/VDTDNN_M15_Tanh_202507292246.pt'  # 400M
            logger.info(f'------signal BW{BW / 1e6}M fs{fs / 1e6}MHz------')
            logger.info(f'------------------------{Model[0]}_M{M}_K{K}_layer{layer_dims}_{activation}-------------------------------')
            # 初始化模型
            model = VDTDNN.VDTDNN(layer_dims, M=M, K=K, activation=activation).to(device)
            fun.model_structure(model, logger)

            if total_train == 1:
                # model.load_state_dict(torch.load(trained_model))
                model.model_train(x_train, y_train, model_path, logger, 1, para=nn_train_para)
                model.load_state_dict(torch.load(model_path))
                logger.info(f"-------------------load model: {model_path}---------------------")
                start_time = time.time()  # 记录开始时间
                y_pred = model.apply_dpd(x)#, model.coef)
                end_time = time.time()  # 记录结束时间
                elapsed_time = end_time - start_time
                logger.info(f"model prediction time: {elapsed_time:.6f} s")
            else:
                # N_train = min(50000, len(x_train))
                model.load_state_dict(torch.load(trained_model))
                logger.info(f"-------------------load model: {model_path}---------------------")
                start_time = time.time()  # 记录开始时间
                y_pred = model.apply_dpd(x)#, model.coef)
                end_time = time.time()  # 记录结束时间
                elapsed_time = end_time - start_time
                logger.info(f"model prediction time: {elapsed_time:.6f} s")


        if Model[0] == 'RVTDNN':
            activation = Model[1]
            M = ast.literal_eval(Model[2])
            K = ast.literal_eval(Model[3])
            layer_dims = []

            input_size = 2 * (M + 1) + K * (M + 1)  # 输入维度
            output_size = 2  # 输出维度
            layer_dims.append(input_size)
            for size_str in Model[4:]:
                size = ast.literal_eval(size_str)
                layer_dims.append(size)
            layer_dims.append(output_size)

            model_path = f"{file_path}save/{Model[0]}_M{M}_Layer_{layer_dims}_{activation}_{time.strftime('%Y%m%d%H%M')}.pt"

            trained_model = 'results/20250519/save/VDTDNN_M15_Tanh_202507292246.pt'  # 400M
            logger.info(f'------signal BW{BW / 1e6}M fs{fs / 1e6}MHz------')
            logger.info(f'------------------------{Model[0]}_M{M}_K{K}_layer{layer_dims}_{activation}-------------------------------')
            # 初始化模型
            model = RVTDNN.RVTDNN(layer_dims, M=M, K=K,activation=activation).double().to(device)
            fun.model_structure(model, logger)

            if total_train == 1:
                # model.load_state_dict(torch.load(trained_model))
                model.model_train(x_train, y_train, model_path, logger,para = [0.003,300,512])
                model.load_state_dict(torch.load(model_path))
                logger.info(f"-------------------load model: {model_path}---------------------")
                start_time = time.time()  # 记录开始时间
                y_pred = model.apply_dpd(x)#, model.coef)
                end_time = time.time()  # 记录结束时间
                elapsed_time = end_time - start_time
                logger.info(f"model prediction time: {elapsed_time:.6f} s")
            else:
                # N_train = min(50000, len(x_train))
                model.load_state_dict(torch.load(trained_model))
                logger.info(f"-------------------load model: {model_path}---------------------")
                start_time = time.time()  # 记录开始时间
                y_pred = model.apply_dpd(x)#, model.coef)
                end_time = time.time()  # 记录结束时间
                elapsed_time = end_time - start_time
                logger.info(f"model prediction time: {elapsed_time:.6f} s")


        NMSE, ACLR, NMSE_pred, ACLR_pred = fun.calculate_CRZ(x, y, y_pred, fs, BW, figure_path, Model[0], 1, logger,type='model')
        # x_norm = x/max(abs(x))
        # y_norm = y/max(abs(y))
        # y_pred_norm = y_pred/max(abs(y_pred))
        #
        # # 评估结果（示例）
        # # NMSE_pred = 10 * np.log10(sum(abs(y_pred_norm - y_norm)**2) / sum(abs(y_norm)**2))
        # logger.info(f"signal {signal}")
        # NMSE = cal.nmse(x,y,logger,1)
        # ACLR = cal.acpr(y,fs,BW,BW,logger)
        #
        #
        #
        # logger.info(f"{Model[0]} modeling:")
        # NMSE_pred = cal.nmse(y_norm,y_pred_norm,logger,1)
        # ACLR_pred = cal.acpr(y_pred,fs,BW,BW,logger)
        # NMSE_list.append(NMSE_pred)
        # NMSE_state_list.append(NMSE_pred)
        # if plot_swich:
        #     plot.psd({"input": x,"pred_output":y_pred,"output":y},fs=fs,filename=f'figures/MCP_NN/{Model[0]}_spec.png')
        #     plot.amam(x, {"out":y,"pred":y_pred}, norm=0, filename=f"figures/MCP_NN/{Model[0]}_amam.png")
        #     plot.ampm(x, {"out": y, "pred": y_pred}, norm=0, filename=f"figures/MCP_NN/{Model[0]}_ampm.png")
        #     plot.waveform({"y":y,"y_pred":y_pred},200,offset=200,norm=0,filename=f"figures/MCP_NN/{Model[0]}_waveform.png")


# for para,nmse in zip(model[0],NMSE_list):
#     logger.info(f"{para[0]}_M{para[1]}_L{para[2]}_{para[3:]}_nmse{nmse}dB")
#
# best = min(NMSE_list)
# key = NMSE_list.index(best)
#
# logger.info(f"best NMSE {best} | best para{model[key]}")




# 计算X^H X
B = 1



# 假设你已经训练好模型
# model = ADVR_NN(K=7, M=5, activation="ReLU")
# model.load_state_dict(torch.load('trained_model.pth'))
# model.eval()
#
# # 创建分析器
# analyzer = analyzer.BasisFunctionAnalyzer(model, M=5, K=7)
#
# # 生成测试信号
# test_signals = analyzer.generate_test_signals(num_samples=5000)
#
# # 分析基函数
# analysis_results = analyzer.analyze_basis_functions(test_signals)
#
# # 可视化结果
# analyzer.visualize_basis_functions(analysis_results, top_n=12)
#
# # 分析相位恢复项
# analyzer.analyze_phase_recovery_terms()



# if __name__ == "__main__":
#     analysis_results = main()
# X = model.get_basis_amp(x_window)
# X = X.cpu().detach().numpy()
# lambda_reg = 0
# A = X.conj().T @ X + lambda_reg * np.eye(X.shape[1])
#
# # 计算2-范数条件数
# cond_number = np.linalg.cond(A)
#
# print(f'cond_number: {cond_number}')


# DPD_with_GMPNN = model.apply_dpd(xorg)
# print(max(abs(DPD_with_GMPNN)))
# # 保存数据到MAT文件
# file_name = 'data/GMPNN.mat'
# savemat(file_name, {'DPD': DPD_with_GMPNN.T, 'ILC': yorg, 'X': xorg})
