# -*- coding: utf-8 -*-
"""
export_kernels.py
=================

独立脚本：对 DVR / GMP / DVRNN / KFCNN / VDTDNN_KFC / PNTDNN_KFC 六类正向 PA 模型
做与 ``test_model.py`` 相同口径的建模，并把 **核函数矩阵 X** 与 **系数 coef** 导出为
MATLAB 分析用 ``kernel_*.mat``（格式见 ``docs/kernel_export_contract.md``）。

典型用法（在 PyRFDPD 目录下）::

    # 默认四个原有模型（NN 模型没有 ckpt 时会随机初始化并告警，仅用于走通流程）
    python export_kernels.py --signal ILC_OFDM_array_100M_16384 \
        --n-export 16384

    # 新增的两类 KFC 模型（无 ckpt 时同样会告警；有 ckpt 时自动反推架构）
    python export_kernels.py --models VDTDNN_KFC,PNTDNN_KFC \
        --vdtdnn-kfc-spec "VDTDNN_KFC_Tanh_3_10_8_8" \
        --pntdnn-kfc-spec "PNTDNN_KFC_Tanh_3_10_22_16" \
        --vdtdnn-kfc-ckpt  "results/modeling/save/VDTDNN_KFC_xxx.pt" \
        --pntdnn-kfc-ckpt "results/modeling/save/PNTDNN_KFC_xxx.pt"

    # 加载已有 DVRNN/KFCNN 权重（推荐，核函数才有物理意义）
    python export_kernels.py --dvnn-ckpt "tests/20261013/100M/model/DVRNN_M50_K2_Tanh_202610171600.pt" \
        --kfcnn-ckpt "tests/20260721/100M/model/KFCNN_M7_M27_K2_layer[8, 8, 8, 16]_Phase[16, 16, 32]_Tanh_202607212249.pt"

    # 只导出 DVR + GMP，并指定更小的配置
    python export_kernels.py --models DVR,GMP \
        --dvr-spec "DVR_9_10_[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]_1e-7" \
        --gmp-spec "GMP_[5, 3, 3]_[5, 3, 3]_[2, 2]"

``test_model.py`` 中已内置导出钩子（``EXPORT_KERNEL=1``）；本脚本用于不跑完整
``test_model.py`` 时快速复现 / 批量导出，或加载已有 .pt 权重补做核分析。

Author: DPD kernel-analysis task (Lead)
"""
from __future__ import annotations

import argparse
import ast
import os
import re
import sys
import time

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)  # fun.get_data 使用 'data/...' 相对路径

import torch  # noqa: E402

from function import Function_Lib as fun  # noqa: E402
from function import KernelExport as kexp  # noqa: E402
import Model.DVR as DVR  # noqa: E402
import Model.gmp as gmp  # noqa: E402
import Model.DVR_NN as DVR_NN  # noqa: E402
import Model.KFC_NN as KFCNN  # noqa: E402
import Model.VDTDNN_KFC as VDTDNN_KFC  # noqa: E402
import Model.PNTDNN_KFC as PNTDNN_KFC  # noqa: E402

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

DEFAULT_SPECS = {
    'DVR': 'DVR_9_10_[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]_1e-7',
    'GMP': 'GMP_[5, 3, 3]_[5, 3, 3]_[2, 2]',
    'DVRNN': 'DVRNN_Tanh_3_10_6_8_8',
    'KFCNN': 'KFCNN_Tanh_2_10_10_8_8',
    'VDTDNN_KFC': 'VDTDNN_KFC_Tanh_3_10_8_8',
    'PNTDNN_KFC': 'PNTDNN_KFC_Tanh_3_10_22_16',
}


# =====================================================================
# 配置字符串解析 / 模型构建（与 test_model.py 分支口径一致）
# =====================================================================

def parse_dvr_spec(spec):
    parts = spec.split('_')
    if len(parts) < 4 or parts[0] != 'DVR':
        raise ValueError(f'非法 DVR spec: {spec}（示例 "DVR_9_10_[0.1,...]_1e-7"）')
    M = ast.literal_eval(parts[2])
    threshold = ast.literal_eval(parts[3])
    return DVR.DVR(M=int(M), threshold=list(threshold))


def parse_gmp_spec(spec):
    parts = spec.split('_')
    if len(parts) < 4 or parts[0] != 'GMP':
        raise ValueError(f'非法 GMP spec: {spec}（示例 "GMP_[5, 3, 3]_[5, 3, 3]_[2, 2]"）')
    K = [int(v) for v in ast.literal_eval(parts[1])]
    L = [int(v) for v in ast.literal_eval(parts[2])]
    M = [int(v) for v in ast.literal_eval(parts[3])]
    return gmp.GMP(K, L, M)


def parse_dvrnn_spec(spec):
    """DVRNN_<act>_<K>_<M>_<term>[_hidden...] -> dict。"""
    parts = spec.split('_')
    if len(parts) < 5 or parts[0] != 'DVRNN':
        raise ValueError(f'非法 DVRNN spec: {spec}（示例 "DVRNN_Tanh_3_10_6_8_8"）')
    activation = parts[1]
    K = int(ast.literal_eval(parts[2]))
    M = int(ast.literal_eval(parts[3]))
    term = int(ast.literal_eval(parts[4]))
    hidden = [int(ast.literal_eval(tok)) for tok in parts[5:]]
    layer_dims = [M + 1] + hidden + [(M + 1) * K]
    return dict(activation=activation, K=K, M=M, term=term,
                layer_dims=layer_dims, spec=spec)


def parse_kfcnn_spec(spec):
    """KFCNN_<act>_<K>_<M>_<M2>[_hidden...] -> dict。"""
    parts = spec.split('_')
    if len(parts) < 5 or parts[0] != 'KFCNN':
        raise ValueError(f'非法 KFCNN spec: {spec}（示例 "KFCNN_Tanh_2_10_10_8_8"）')
    activation = parts[1]
    K = int(ast.literal_eval(parts[2]))
    M = int(ast.literal_eval(parts[3]))
    M2 = int(ast.literal_eval(parts[4]))
    hidden = [int(ast.literal_eval(tok)) for tok in parts[5:]]
    layer_dims = [M + 1] + hidden + [(M2 + 1) * K]
    # 与 test_model.py 一致：phase 网络固定 1 个隐层 8
    layer_dims_phase = [2 * (M + 1), 8, (M2 + 1) * K * 2]
    return dict(activation=activation, K=K, M=M, M2=M2,
                layer_dims=layer_dims, layer_dims_phase=layer_dims_phase, spec=spec)


def parse_vdtdnn_kfc_spec(spec):
    """VDTDNN_KFC_<act>_<K>_<M>[_hidden...] -> dict。"""
    prefix = 'VDTDNN_KFC_'
    if not spec.startswith(prefix):
        raise ValueError(f'非法 VDTDNN_KFC spec: {spec}（示例 "VDTDNN_KFC_Tanh_3_10_8_8"）')
    parts = spec[len(prefix):].split('_')
    if len(parts) < 3:
        raise ValueError(f'非法 VDTDNN_KFC spec: {spec}（示例 "VDTDNN_KFC_Tanh_3_10_8_8"）')
    activation = parts[0]
    K = int(ast.literal_eval(parts[1]))
    M = int(ast.literal_eval(parts[2]))
    hidden = [int(ast.literal_eval(tok)) for tok in parts[3:] if tok != '']
    layer_dims = [K * (M + 1)] + hidden + [M + 1]
    return dict(activation=activation, K=K, M=M,
                layer_dims=layer_dims, spec=spec)


def parse_pntdnn_kfc_spec(spec):
    """PNTDNN_KFC_<act>_<K>_<M>_<P>[_hidden...] -> dict。"""
    prefix = 'PNTDNN_KFC_'
    if not spec.startswith(prefix):
        raise ValueError(f'非法 PNTDNN_KFC spec: {spec}（示例 "PNTDNN_KFC_Tanh_3_10_22_16"）')
    parts = spec[len(prefix):].split('_')
    if len(parts) < 4:
        raise ValueError(f'非法 PNTDNN_KFC spec: {spec}（示例 "PNTDNN_KFC_Tanh_3_10_22_16"）')
    activation = parts[0]
    K = int(ast.literal_eval(parts[1]))
    M = int(ast.literal_eval(parts[2]))
    P = int(ast.literal_eval(parts[3]))
    hidden = [int(ast.literal_eval(tok)) for tok in parts[4:] if tok != '']
    input_size = 2 * (M + 1) + K * (M + 1) - 1
    layer_dims = [input_size] + hidden + [2 * P]
    return dict(activation=activation, K=K, M=M, P=P,
                input_size=input_size, layer_dims=layer_dims, spec=spec)


# ---------------------------------------------------------------------
# 从 state_dict 反推 NN 架构（用于 ckpt 与 spec 不一致时自动纠正）
# ---------------------------------------------------------------------

def _linear_dims_from_state(sd, prefix):
    """从 state_dict 反推 nn.Sequential 的 [in, hidden..., out]。

    兼容两种 add_module 命名：'linear 0'（本项目 Model/*.py 实际使用，
    key 形如 `DVR_layers.linear 0.weight`）与 '0'（部分早期 checkpoint）。
    """
    idx = []
    for key in sd.keys():
        m = re.match(rf'^{re.escape(prefix)}\.(?:linear )?(\d+)\.weight$', key)
        if m:
            idx.append(int(m.group(1)))
    idx = sorted(idx)
    dims = []
    for i in idx:
        w = sd[f'{prefix}.linear {i}.weight'] if f'{prefix}.linear {i}.weight' in sd \
            else sd[f'{prefix}.{i}.weight']
        if not dims:
            dims.append(int(w.shape[1]))
        dims.append(int(w.shape[0]))
    return dims


def infer_dvrnn_arch(sd):
    dims = _linear_dims_from_state(sd, 'DVR_layers')
    if not dims or 'linear.weight' not in sd:
        raise ValueError('ckpt 中找不到 DVR_layers/linear 权重，无法反推 DVRNN 架构')
    M = dims[0] - 1
    hidden = dims[1:-1]
    out_dim = dims[-1]
    if (M + 1) <= 0 or out_dim % (M + 1) != 0:
        raise ValueError(f'无法由 layer dims {dims} 反推 K')
    K = out_dim // (M + 1)
    P = int(sd['linear.weight'].shape[1]) // 2
    if K * (M + 1) == 0:
        raise ValueError('K*(M+1)=0')
    if P == M + 1:
        term = 0
    else:
        term_f = (P - (M + 1)) / (K * (M + 1))
        term = int(round(term_f))
        if abs(term_f - term) > 1e-6:
            raise ValueError(f'无法由 P={P}, M={M}, K={K} 反推 term')
    layer_dims = [M + 1] + hidden + [(M + 1) * K]
    return dict(M=M, K=K, term=term, layer_dims=layer_dims)


def infer_kfcnn_arch(sd, K=None):
    dims = _linear_dims_from_state(sd, 'DVR_layers')
    dims_phase = _linear_dims_from_state(sd, 'phase_layers')
    if not dims or not dims_phase or 'linear.weight' not in sd:
        raise ValueError('ckpt 中找不到 DVR_layers/phase_layers/linear 权重')
    win_len = dims[0]
    out_dim = dims[-1]
    M = win_len - 1
    candidates = [K] if K else []
    candidates += [k for k in range(1, 17) if out_dim % k == 0 and (out_dim // k - 1) >= 0]
    chosen = None
    for k in candidates:
        if k is None or k <= 0:
            continue
        if out_dim % k != 0:
            continue
        M2 = out_dim // k - 1
        layer_dims = [win_len] + dims[1:-1] + [out_dim]
        layer_dims_phase = list(dims_phase)
        expected_in = 2 * ((M2 + 1) * k + (M + 1))
        if int(sd['linear.weight'].shape[1]) == expected_in and \
                layer_dims_phase[0] == 2 * (M + 1) and layer_dims_phase[-1] == 2 * (M2 + 1) * k:
            chosen = (k, M2, layer_dims, layer_dims_phase)
            break
    if chosen is None:
        raise ValueError(f'无法反推 KFCNN 架构（dims={dims}, phase={dims_phase}, '
                         f'linear={tuple(sd["linear.weight"].shape)}），请显式给 --kfcnn-spec')
    K_eff, M2, layer_dims, layer_dims_phase = chosen
    return dict(K=K_eff, M=M, M2=M2, layer_dims=layer_dims,
                layer_dims_phase=layer_dims_phase)


def infer_vdtdnn_kfc_arch(sd):
    """从 state_dict 反推 VDTDNN_KFC：layer_dims = [K(M+1), hidden..., M+1]。"""
    dims = _linear_dims_from_state(sd, 'amp_layers')
    if not dims or 'linear.weight' not in sd:
        raise ValueError('ckpt 中找不到 amp_layers/linear 权重，无法反推 VDTDNN_KFC 架构')
    M = dims[-1] - 1
    if M < 0 or dims[0] % (M + 1) != 0:
        raise ValueError(f'无法由 layer dims {dims} 反推 M/K')
    K = dims[0] // (M + 1)
    P = int(sd['linear.weight'].shape[1]) // 2
    if P != M + 1:
        raise ValueError(f'linear.in_features/2={P} 与 P=M+1={M + 1} 不一致')
    return dict(M=M, K=K, layer_dims=dims)


def infer_pntdnn_kfc_arch(sd, M=None, K=None, P=None):
    """从 state_dict 反推 PNTDNN_KFC：layer_dims = [input_size, hidden..., 2P]。

    注意最后一层名为 ``layers.linear re/im``（带空格/斜杠），不被
    ``_linear_dims_from_state`` 的数字正则匹配，需要单独取。
    """
    dims = _linear_dims_from_state(sd, 'layers')
    final_key = 'layers.linear re/im.weight'
    if final_key in sd:
        if not dims:
            dims = [int(sd[final_key].shape[1])]
        dims = dims + [int(sd[final_key].shape[0])]
    if not dims or 'linear.weight' not in sd:
        raise ValueError('ckpt 中找不到 layers/linear 权重，无法反推 PNTDNN_KFC 架构')
    if dims[-1] % 2 != 0:
        raise ValueError(f'layers 最后一维 {dims[-1]} 不是偶数（应为 2P）')
    P_eff = dims[-1] // 2
    if int(sd['linear.weight'].shape[1]) != 2 * P_eff:
        raise ValueError(
            f'linear.in_features={int(sd["linear.weight"].shape[1])} 与 2P={2 * P_eff} 不一致')
    if M is not None and K is not None:
        input_expected = 2 * (M + 1) + K * (M + 1) - 1
        if dims[0] != input_expected:
            raise ValueError(
                f'PNTDNN_KFC ckpt 输入维度 {dims[0]} 与 spec 的 (K={K},M={M}) 推导值 '
                f'{input_expected} 不一致；请提供匹配的 --pntdnn-kfc-spec')
    return dict(P=P_eff, M=M, K=K, layer_dims=dims)


def _load_state_dict(path):
    try:
        sd = torch.load(path, map_location='cpu')
    except Exception:
        sd = torch.load(path, map_location='cpu', weights_only=False)
    if isinstance(sd, dict) and 'state_dict' in sd:
        sd = sd['state_dict']
    return sd


def build_dvrnn(spec, ckpt='', train_epochs=0, x_train=None, y_train=None,
                logger=None, save_dir='results/modeling/save'):
    cfg = parse_dvrnn_spec(spec)
    if ckpt:
        sd = _load_state_dict(ckpt)
        try:
            arch = infer_dvrnn_arch(sd)
        except Exception as exc:
            print(f'[warn] ckpt 架构反推失败({exc})，按 spec 构建并严格加载')
            arch = dict(M=cfg['M'], K=cfg['K'], term=cfg['term'], layer_dims=cfg['layer_dims'])
        mism = {k: (arch[k], cfg[k]) for k in ('M', 'K', 'term', 'layer_dims')
                if arch[k] != cfg[k]}
        if mism:
            print(f'[warn] ckpt 架构与 spec 不一致，采用 ckpt 反推架构: {mism}')
        model = DVR_NN.DVR_NN(arch['layer_dims'], K=arch['K'], M=arch['M'],
                              activation=cfg['activation'], term=arch['term']).to(DEVICE)
        model.load_state_dict(sd, strict=True)
        print(f'[ok] DVRNN ckpt loaded: {ckpt}  M={arch["M"]} K={arch["K"]} '
              f'term={arch["term"]} layer={arch["layer_dims"]}')
        return model
    model = DVR_NN.DVR_NN(cfg['layer_dims'], K=cfg['K'], M=cfg['M'],
                          activation=cfg['activation'], term=cfg['term']).to(DEVICE)
    if train_epochs and train_epochs > 0:
        os.makedirs(save_dir, exist_ok=True)
        path = os.path.join(save_dir, f'DVRNN_M{cfg["M"]}_K{cfg["K"]}_T{cfg["term"]}_'
                                      f'{time.strftime("%Y%m%d%H%M")}.pt')
        model.model_train(x_train, y_train, path, logger, 1,
                          para=[0.001, int(train_epochs), 512, 1e-2, 1000])
        model.load_state_dict(torch.load(path, map_location='cpu'))
        print(f'[ok] DVRNN trained {train_epochs} epochs -> {path}')
    else:
        print('[warn] DVRNN 未提供 ckpt 且 train_epochs=0：使用**随机初始化**权重！'
              '这样导出的核函数仅用于走通流程，没有物理意义。')
    return model


def build_kfcnn(spec, ckpt='', train_epochs=0, x_train=None, y_train=None,
                logger=None, save_dir='results/modeling/save'):
    cfg = parse_kfcnn_spec(spec)
    if ckpt:
        sd = _load_state_dict(ckpt)
        try:
            arch = infer_kfcnn_arch(sd, K=cfg['K'])
            mism = {k: (arch[k], cfg[k]) for k in ('K', 'M', 'M2') if arch[k] != cfg[k]}
            if mism:
                print(f'[warn] KFCNN ckpt 架构与 spec 不一致，采用 ckpt 反推架构: {mism}')
        except Exception as exc:
            print(f'[warn] KFCNN ckpt 架构反推失败({exc})，按 spec 构建并严格加载')
            arch = dict(K=cfg['K'], M=cfg['M'], M2=cfg['M2'],
                        layer_dims=cfg['layer_dims'],
                        layer_dims_phase=cfg['layer_dims_phase'])
        model = KFCNN.KFC_NN(layer_dims=arch['layer_dims'],
                             layer_dims_phase=arch['layer_dims_phase'],
                             K=arch['K'], M=arch['M'], M2=arch['M2'],
                             activation=cfg['activation']).to(DEVICE)
        model.load_state_dict(sd, strict=True)
        print(f'[ok] KFCNN ckpt loaded: {ckpt}  M={arch["M"]} M2={arch["M2"]} K={arch["K"]} '
              f'layer={arch["layer_dims"]}')
        return model
    model = KFCNN.KFC_NN(layer_dims=cfg['layer_dims'],
                         layer_dims_phase=cfg['layer_dims_phase'],
                         K=cfg['K'], M=cfg['M'], M2=cfg['M2'],
                         activation=cfg['activation']).to(DEVICE)
    if train_epochs and train_epochs > 0:
        os.makedirs(save_dir, exist_ok=True)
        path = os.path.join(save_dir, f'KFCNN_M{cfg["M"]}_M2{cfg["M2"]}_K{cfg["K"]}_'
                                      f'{time.strftime("%Y%m%d%H%M")}.pt')
        model.model_train(x_train, y_train, path, logger, 1,
                          para=[0.001, int(train_epochs), 512, 1e-2, 1000])
        model.load_state_dict(torch.load(path, map_location='cpu'))
        print(f'[ok] KFCNN trained {train_epochs} epochs -> {path}')
    else:
        print('[warn] KFCNN 未提供 ckpt 且 train_epochs=0：使用**随机初始化**权重！')
    return model


def build_vdtdnn_kfc(spec, ckpt='', train_epochs=0, x_train=None, y_train=None,
                     logger=None, save_dir='results/modeling/save'):
    cfg = parse_vdtdnn_kfc_spec(spec)
    if ckpt:
        sd = _load_state_dict(ckpt)
        try:
            arch = infer_vdtdnn_kfc_arch(sd)
            mism = {k: (arch[k], cfg[k]) for k in ('M', 'K', 'layer_dims')
                    if arch[k] != cfg[k]}
            if mism:
                print(f'[warn] VDTDNN_KFC ckpt 架构与 spec 不一致，采用 ckpt 反推架构: {mism}')
        except Exception as exc:
            print(f'[warn] VDTDNN_KFC ckpt 架构反推失败({exc})，按 spec 构建并严格加载')
            arch = dict(M=cfg['M'], K=cfg['K'], layer_dims=cfg['layer_dims'])
        model = VDTDNN_KFC.VDTDNN_KFC(arch['layer_dims'], M=arch['M'], K=arch['K'],
                                      activation=cfg['activation']).to(DEVICE)
        model.load_state_dict(sd, strict=True)
        print(f'[ok] VDTDNN_KFC ckpt loaded: {ckpt}  M={arch["M"]} K={arch["K"]} '
              f'layer={arch["layer_dims"]}')
        return model
    model = VDTDNN_KFC.VDTDNN_KFC(cfg['layer_dims'], M=cfg['M'], K=cfg['K'],
                                  activation=cfg['activation']).to(DEVICE)
    if train_epochs and train_epochs > 0:
        os.makedirs(save_dir, exist_ok=True)
        path = os.path.join(save_dir, f'VDTDNN_KFC_M{cfg["M"]}_K{cfg["K"]}_'
                                      f'{time.strftime("%Y%m%d%H%M")}.pt')
        model.model_train(x_train, y_train, path, logger, 1,
                          para=[0.001, int(train_epochs), 512, 1e-5, 1000])
        model.load_state_dict(torch.load(path, map_location='cpu'))
        print(f'[ok] VDTDNN_KFC trained {train_epochs} epochs -> {path}')
    else:
        print('[warn] VDTDNN_KFC 未提供 ckpt 且 train_epochs=0：使用**随机初始化**权重！'
              '这样导出的核函数仅用于走通流程，没有物理意义。')
    return model


def build_pntdnn_kfc(spec, ckpt='', train_epochs=0, x_train=None, y_train=None,
                     logger=None, save_dir='results/modeling/save'):
    cfg = parse_pntdnn_kfc_spec(spec)
    if ckpt:
        sd = _load_state_dict(ckpt)
        M, K, P = cfg['M'], cfg['K'], cfg['P']
        try:
            arch = infer_pntdnn_kfc_arch(sd, M=M, K=K)
            P = arch['P']
            mism = {'P': (arch['P'], cfg['P'])} if arch['P'] != cfg['P'] else {}
            if mism:
                print(f'[warn] PNTDNN_KFC ckpt 架构与 spec 不一致，采用 ckpt 反推架构: {mism}')
        except Exception as exc:
            print(f'[warn] PNTDNN_KFC ckpt 架构反推失败({exc})，尝试从文件名解析 M/K/P 或按 spec 加载')
            mm = re.search(r'PNTDNN_KFC_M(\d+)_K(\d+)_P(\d+)', str(ckpt))
            if mm:
                M, K, P = int(mm.group(1)), int(mm.group(2)), int(mm.group(3))
                print(f'[info] 从 ckpt 文件名解析: M={M} K={K} P={P}')
            cfg = parse_pntdnn_kfc_spec(f'PNTDNN_KFC_{cfg["activation"]}_{K}_{M}_{P}')
            arch = dict(P=P, M=M, K=K, layer_dims=cfg['layer_dims'])
        model = PNTDNN_KFC.PNTDNN_KFC(arch['layer_dims'], M=M, K=K,
                                      activation=cfg['activation']).to(DEVICE)
        model.load_state_dict(sd, strict=True)
        print(f'[ok] PNTDNN_KFC ckpt loaded: {ckpt}  M={M} K={K} P={P} '
              f'layer={arch["layer_dims"]}')
        return model
    model = PNTDNN_KFC.PNTDNN_KFC(cfg['layer_dims'], M=cfg['M'], K=cfg['K'],
                                  activation=cfg['activation']).to(DEVICE)
    if train_epochs and train_epochs > 0:
        os.makedirs(save_dir, exist_ok=True)
        path = os.path.join(save_dir, f'PNTDNN_KFC_M{cfg["M"]}_K{cfg["K"]}_P{cfg["P"]}_'
                                      f'{time.strftime("%Y%m%d%H%M")}.pt')
        model.model_train(x_train, y_train, path, logger, 1,
                          para=[0.001, int(train_epochs), 512, 1e-5, 1000])
        model.load_state_dict(torch.load(path, map_location='cpu'))
        print(f'[ok] PNTDNN_KFC trained {train_epochs} epochs -> {path}')
    else:
        print('[warn] PNTDNN_KFC 未提供 ckpt 且 train_epochs=0：使用**随机初始化**权重！')
    return model


# =====================================================================
# 主流程
# =====================================================================

def _tag_for(kind, spec):
    """生成紧凑的文件名 tag（详细 spec 写入 .mat 的 model_tag）。"""
    try:
        if kind == 'DVR':
            m = parse_dvr_spec(spec)
            return f'DVR_K{len(m.threshold)}_M{m.M}'
        if kind == 'GMP':
            m = parse_gmp_spec(spec)
            kk = '-'.join(str(int(v)) for v in m.K)
            ll = '-'.join(str(int(v)) for v in m.L)
            mm = '-'.join(str(int(v)) for v in m.M)
            return f'GMP_K{kk}_L{ll}_M{mm}'
        if kind == 'DVRNN':
            c = parse_dvrnn_spec(spec)
            return f'DVRNN_K{c["K"]}_M{c["M"]}_T{c["term"]}'
        if kind == 'KFCNN':
            c = parse_kfcnn_spec(spec)
            return f'KFCNN_K{c["K"]}_M{c["M"]}_M2{c["M2"]}'
        if kind == 'VDTDNN_KFC':
            c = parse_vdtdnn_kfc_spec(spec)
            return f'VDTDNN_KFC_K{c["K"]}_M{c["M"]}'
        if kind == 'PNTDNN_KFC':
            c = parse_pntdnn_kfc_spec(spec)
            return f'PNTDNN_KFC_K{c["K"]}_M{c["M"]}_P{c["P"]}'
    except Exception:
        pass
    return kexp._sanitize_tag(f'{kind}_{spec}')


def _tag_for_model(kind, model, spec):
    """优先按**实际模型属性**生成文件名 tag（ckpt 反推架构可能与 spec 不同）。"""
    try:
        if kind == 'DVR':
            return f'DVR_K{len(np.atleast_1d(model.threshold))}_M{int(model.M)}'
        if kind == 'GMP':
            kk = '-'.join(str(int(v)) for v in model.K)
            ll = '-'.join(str(int(v)) for v in model.L)
            mm = '-'.join(str(int(v)) for v in model.M)
            return f'GMP_K{kk}_L{ll}_M{mm}'
        if kind == 'DVRNN':
            return f'DVRNN_K{int(model.K)}_M{int(model.M)}_T{int(getattr(model, "term", 6))}'
        if kind == 'KFCNN':
            return (f'KFCNN_K{int(model.K)}_M{int(model.M)}_M2{int(model.M2)}')
        if kind == 'VDTDNN_KFC':
            return f'VDTDNN_KFC_K{int(model.K)}_M{int(model.M)}'
        if kind == 'PNTDNN_KFC':
            return f'PNTDNN_KFC_K{int(model.K)}_M{int(model.M)}_P{int(model.P)}'
    except Exception:
        pass
    return _tag_for(kind, spec)


def build_parser():
    p = argparse.ArgumentParser(
        description='导出 DVR/GMP/DVRNN/KFCNN/VDTDNN_KFC/PNTDNN_KFC 的核函数矩阵与系数矩阵（MATLAB 分析用）',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--signal', type=str, default='ILC_OFDM_array_100M_16384',
                   help='fun.get_data() 的信号名')
    p.add_argument('--models', type=str, default='DVR,GMP,DVRNN,KFCNN',
                   help='要导出的模型，逗号分隔；可选 DVR,GMP,DVRNN,KFCNN,VDTDNN_KFC,PNTDNN_KFC')
    p.add_argument('--out-dir', type=str, default='results/modeling/kernel_data')
    p.add_argument('--n-export', type=int, default=16384, help='导出样本数 N')
    p.add_argument('--dtype', type=str, default='single', choices=['single', 'double'])
    p.add_argument('--row-start', type=int, default=-1,
                   help='导出段起始行（-1 = 自动按选中模型的最大记忆边界+11）')
    p.add_argument('--coef-samples', type=int, default=20000,
                   help='提取系数时使用的训练样本数（0=全部；大模型调小省内存）')
    p.add_argument('--coef-alpha', type=float, default=None,
                   help='LS 正则系数（None -> DVR/GMP 1e-7，NN 1e-5）')
    p.add_argument('--dvr-spec', type=str, default=DEFAULT_SPECS['DVR'])
    p.add_argument('--gmp-spec', type=str, default=DEFAULT_SPECS['GMP'])
    p.add_argument('--dvnn-spec', type=str, default=DEFAULT_SPECS['DVRNN'])
    p.add_argument('--kfcnn-spec', type=str, default=DEFAULT_SPECS['KFCNN'])
    p.add_argument('--vdtdnn-kfc-spec', type=str, default=DEFAULT_SPECS['VDTDNN_KFC'])
    p.add_argument('--pntdnn-kfc-spec', type=str, default=DEFAULT_SPECS['PNTDNN_KFC'])
    p.add_argument('--dvnn-ckpt', type=str, default='')
    p.add_argument('--kfcnn-ckpt', type=str, default='')
    p.add_argument('--vdtdnn-kfc-ckpt', type=str, default='')
    p.add_argument('--pntdnn-kfc-ckpt', type=str, default='')
    p.add_argument('--train-nn-epochs', type=int, default=0,
                   help='>0 时先用训练样本训练 NN（无 ckpt 时）')
    p.add_argument('--compress', action='store_true', help='.mat 压缩（较慢）')
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    kinds = [k.strip().upper() for k in args.models.split(',') if k.strip()]
    unknown = [k for k in kinds if k not in
               ('DVR', 'GMP', 'DVRNN', 'KFCNN', 'VDTDNN_KFC', 'PNTDNN_KFC')]
    if unknown:
        raise SystemExit(f'未知模型: {unknown}')

    ts = time.strftime('%Y%m%d_%H%M%S')
    os.makedirs(args.out_dir, exist_ok=True)
    logger = fun.create_logger('results/modeling/log/', f'KernelExport_{ts}')

    logger.info(f'==== Kernel export start: signal={args.signal} models={kinds} ====')
    x_train, y_train, x, y, fs, BW = fun.get_data(args.signal)
    logger.info(f'data: len(x_train)={len(x_train)} len(x)={len(x)} fs={fs / 1e6:.3f}MHz '
                f'BW={BW / 1e6:.3f}MHz')
    if args.coef_samples and args.coef_samples > 0:
        x_train = x_train[:int(args.coef_samples)]
        y_train = y_train[:int(args.coef_samples)]
        logger.info(f'coef extraction uses first {len(x_train)} training samples')

    # ---- 构建模型（单个模型失败不影响其它模型） ----
    models = {}
    specs = {}
    build_errors = []
    build_steps = []
    if 'DVR' in kinds:
        build_steps.append(('DVR', lambda: parse_dvr_spec(args.dvr_spec), args.dvr_spec))
    if 'GMP' in kinds:
        build_steps.append(('GMP', lambda: parse_gmp_spec(args.gmp_spec), args.gmp_spec))
    if 'DVRNN' in kinds:
        build_steps.append(('DVRNN', lambda: build_dvrnn(
            args.dvnn_spec, ckpt=args.dvnn_ckpt, train_epochs=args.train_nn_epochs,
            x_train=x_train, y_train=y_train, logger=logger), args.dvnn_spec))
    if 'KFCNN' in kinds:
        build_steps.append(('KFCNN', lambda: build_kfcnn(
            args.kfcnn_spec, ckpt=args.kfcnn_ckpt, train_epochs=args.train_nn_epochs,
            x_train=x_train, y_train=y_train, logger=logger), args.kfcnn_spec))
    if 'VDTDNN_KFC' in kinds:
        build_steps.append(('VDTDNN_KFC', lambda: build_vdtdnn_kfc(
            args.vdtdnn_kfc_spec, ckpt=args.vdtdnn_kfc_ckpt,
            train_epochs=args.train_nn_epochs,
            x_train=x_train, y_train=y_train, logger=logger), args.vdtdnn_kfc_spec))
    if 'PNTDNN_KFC' in kinds:
        build_steps.append(('PNTDNN_KFC', lambda: build_pntdnn_kfc(
            args.pntdnn_kfc_spec, ckpt=args.pntdnn_kfc_ckpt,
            train_epochs=args.train_nn_epochs,
            x_train=x_train, y_train=y_train, logger=logger), args.pntdnn_kfc_spec))
    for kind, builder, spec in build_steps:
        try:
            models[kind] = builder()
            specs[kind] = spec
        except Exception as exc:
            logger.exception(f'[{kind}] 模型构建失败，跳过该模型')
            print(f'[error] {kind} 构建失败: {exc!r}')
            build_errors.append((kind, repr(exc)))
    if not models:
        raise SystemExit(f'没有成功构建任何模型: {build_errors}')

    # ---- 统一起始行（取四个模型最大记忆边界，便于跨模型对比） ----
    boundaries = {}
    for kind, model in models.items():
        boundaries[kind] = int(kexp.describe_model(kind, model)['boundary'])
    if args.row_start is not None and args.row_start >= 0:
        row_start = int(args.row_start)
    else:
        row_start = max(boundaries.values()) + 11
    logger.info(f'boundaries={boundaries}  common row_start={row_start}  '
                f'n_export={args.n_export}  dtype={args.dtype}')

    # ---- 导出 ----
    actual_tags = {}
    for kind, model in models.items():
        actual_tags[kind] = _tag_for_model(kind, model, specs[kind])
        logger.info(f'[{kind}] file_tag={actual_tags[kind]}  spec={specs[kind]}')
    results = []
    for kind, model in models.items():
        t0 = time.time()
        src_map = {
            'DVRNN': args.dvnn_ckpt,
            'KFCNN': args.kfcnn_ckpt,
            'VDTDNN_KFC': args.vdtdnn_kfc_ckpt,
            'PNTDNN_KFC': args.pntdnn_kfc_ckpt,
        }
        res = kexp.export_model_kernel_safe(
            kind, model,
            x=x, y=y, coef=None,
            fs=fs, bw=BW, out_dir=args.out_dir,
            signal_name=args.signal,
            model_tag=actual_tags[kind],
            file_tag=actual_tags[kind],
            x_train=x_train, y_train=y_train,
            n_export=args.n_export, row_start=row_start,
            dtype=args.dtype, alpha=args.coef_alpha,
            source_file=src_map.get(kind, ''),
            logger=logger, compress=args.compress,
            extra_info={'spec': specs[kind], 'file_tag': actual_tags[kind]},
        )
        dt = time.time() - t0
        if res is not None:
            res['elapsed_s'] = dt
            results.append(res)

    # ---- 汇总 ----
    lines = []
    header = f'{"model":8s} {"file_tag":22s} {"P":>6s} {"N":>7s} {"row_start":>9s} ' \
             f'{"NMSE(dB)":>9s} {"time(s)":>8s}'
    lines.append(header)
    lines.append('-' * len(header))
    for res in results:
        lines.append(f'{res["model_name"]:8s} {actual_tags.get(res["model_name"], ""):22s} '
                     f'{res["P"]:6d} {res["N"]:7d} {res["row_start"]:9d} '
                     f'{res["nmse_db"]:9.2f} {res.get("elapsed_s", 0.0):8.1f}')
    txt = '\n'.join(lines)
    logger.info('export summary:\n' + txt)
    with open(os.path.join(args.out_dir, 'export_summary.txt'), 'w', encoding='utf-8') as f:
        f.write(txt + '\n')
    print('\n' + txt + f'\n\n输出目录: {os.path.abspath(args.out_dir)}')
    return results


if __name__ == '__main__':
    main()
