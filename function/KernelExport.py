# -*- coding: utf-8 -*-
"""
KernelExport.py
===============

把 DVR / GMP / DVRNN / KFCNN / VDTDNN_KFC / PNTDNN_KFC 六类 DPD（正向 PA）模型的
**核函数矩阵 X** 与 **系数向量 coef** 导出为 MATLAB 可读的 `.mat`，供
`matlab/kernel_analysis/` 做时域 / 频域对比分析。

所有模型都写成线性参数（LIP）形式::

    y_pred(n) = sum_p coef(p) * X(n, p)

- 对闭式模型（DVR、GMP）：`X = model.get_basis()`；
- 对 NN 生成核的模型（DVRNN、KFCNN、VDTDNN_KFC、PNTDNN_KFC）：
  `X = model.get_basis(记忆窗口)`，再用复数最小二乘 `model.DVR_NN_e()` 提取 `coef`
  （与 test_model.py 一致）。

数据格式严格遵守 `docs/kernel_export_contract.md`（latest revision，2026-11）。

只依赖 numpy 即可 import / 构造标签（scipy、torch 为惰性导入），因此该模块也可以
在没有 torch 的环境里单独运行自检::

    python function/KernelExport.py            # 元数据/列数自检

Author: DPD kernel-analysis task (Lead)
"""
from __future__ import annotations

import os
import re
import time
import numpy as np

# torch 只在 NN 模型相关函数里用到；惰性导入以便无 torch 环境自检
try:  # pragma: no cover - 环境相关
    import torch
except Exception:  # pragma: no cover
    torch = None

FILE_VERSION = '1.0'

# =====================================================================
# 1. 元数据构造（列顺序必须与各模型 get_basis() 的 concatenate 顺序一致）
# =====================================================================

_DVRNN_GROUP_TABLE = {
    0: ['NL1'],
    1: ['NL1', 'LIN'],
    2: ['NL1', 'LIN', 'NL21'],
    3: ['NL1', 'LIN', 'NL21', 'NL22'],
    4: ['NL1', 'LIN', 'NL21', 'NL22', 'NL23'],
    5: ['NL1', 'LIN', 'NL21', 'NL22', 'NL23', 'NL24'],
    6: ['NL1', 'LIN', 'NL21', 'NL22', 'NL23', 'NL24', 'DDR2'],
    7: ['NL1', 'LIN', 'NL21', 'NL22', 'NL23', 'NL24', 'DDR2', 'DDR51'],
}

_DVRNN_ENV_DELAY = {
    'NL1': 'm', 'NL21': 'm', 'NL22': 'm', 'NL23': 'm', 'NL24': 'm',
    'DDR2': 'm', 'DDR51': 'm', 'LIN': 0,
}


def _empty_meta():
    return dict(group_id=[], group_names=[], mem_delay=[], env_delay=[],
                nlin=[], labels=[], col_index=[])


def _finalize_meta(meta_):
    m = dict(meta_)
    for k in ('group_id', 'mem_delay', 'env_delay', 'nlin', 'col_index'):
        m[k] = np.asarray(m[k], dtype=np.int32).reshape(-1, 1)
    m['labels'] = np.asarray(m['labels'], dtype=object).reshape(-1, 1)
    m['group_names'] = np.asarray(m['group_names'], dtype=object).reshape(-1, 1)
    return m


def build_dvr_meta(M, threshold):
    """DVR (Model/DVR.py: DVR_get_basis) 的组/列元数据。

    列顺序：LIN, NL1, NL21, NL22, NL23, DDR1
    - LIN : (M+1)    m=0..M            φ=x(n-m)
    - NL1 : K(M+1)   m=0..M, k=0..K-1  φ=(||x(n-m)|-β_{k+1}|)e^{jθ(n-m)}
    - NL21: K(M+1)   m,k                φ=NL1·|x(n)|
    - NL22: K·M      m=1..M, k          φ=(||x(n-m)|-β|)x(n)
    - NL23: K·M      m=1..M, k          φ=(||x(n-m)|-β|)x(n-m)
    - DDR1: K·M      m=1..M, k          φ=(||x(n)|-β|)x(n-m)
    """
    M = int(M)
    th = np.asarray(threshold, dtype=float).ravel()
    K = int(th.size)
    m = _empty_meta()
    m['group_names'] = ['LIN', 'NL1', 'NL21', 'NL22', 'NL23', 'DDR1']
    c = 0
    # 1) LIN（无额外包络因子 -> env_delay=0；mem_delay 为抽头 m）
    for mm in range(M + 1):
        m['group_id'].append(1); m['mem_delay'].append(mm); m['env_delay'].append(0)
        m['nlin'].append(0); m['labels'].append(f'LIN m={mm}'); m['col_index'].append(c); c += 1
    # 2) NL1
    for mm in range(M + 1):
        for k in range(K):
            m['group_id'].append(2); m['mem_delay'].append(mm); m['env_delay'].append(mm)
            m['nlin'].append(k + 1)
            m['labels'].append(f'NL1 m={mm} k={k + 1} b={th[k]:.3g}')
            m['col_index'].append(c); c += 1
    # 3) NL21（core 的包络 |x(n-m)| 延迟 m，另乘 |x(n)|）
    for mm in range(M + 1):
        for k in range(K):
            m['group_id'].append(3); m['mem_delay'].append(mm); m['env_delay'].append(mm)
            m['nlin'].append(k + 1)
            m['labels'].append(f'NL21 m={mm} k={k + 1}')
            m['col_index'].append(c); c += 1
    # 4) NL22（core 的包络 |x(n-m)| 延迟 m，另乘 x(n)）
    for mm in range(1, M + 1):
        for k in range(K):
            m['group_id'].append(4); m['mem_delay'].append(mm); m['env_delay'].append(mm)
            m['nlin'].append(k + 1)
            m['labels'].append(f'NL22 m={mm} k={k + 1}')
            m['col_index'].append(c); c += 1
    # 5) NL23
    for mm in range(1, M + 1):
        for k in range(K):
            m['group_id'].append(5); m['mem_delay'].append(mm); m['env_delay'].append(mm)
            m['nlin'].append(k + 1)
            m['labels'].append(f'NL23 m={mm} k={k + 1}')
            m['col_index'].append(c); c += 1
    # 6) DDR1
    for mm in range(1, M + 1):
        for k in range(K):
            m['group_id'].append(6); m['mem_delay'].append(mm); m['env_delay'].append(0)
            m['nlin'].append(k + 1)
            m['labels'].append(f'DDR1 m={mm} k={k + 1}')
            m['col_index'].append(c); c += 1
    meta_ = _finalize_meta(m)
    expected = (M + 1) + 2 * K * (M + 1) + 3 * K * M
    if meta_['labels'].size != expected:
        raise AssertionError(f'DVR meta cols {meta_["labels"].size} != {expected}')
    return meta_


def build_gmp_meta(K, L, M):
    """GMP (Model/gmp.py: get_basis after index fix) 的组/列元数据。

    列顺序：
    - ALIGN: Ka·La              k=0..Ka-1, l=0..La-1，φ=x(n-l)|x(n-l)|^k，阶=2k+1
    - LAG  : Kb·Lb·Mb           k,l,m，φ=x(n-l)|x(n-l-m-1)|^{k+1}，阶=2k+3
    - LEAD : Kc·Lc·Mc           k,l,m，φ=x(n-l)|x(n-l+m+1)|^{k+1}，阶=2k+3
    """
    K = [int(v) for v in K]
    L = [int(v) for v in L]
    M = [int(v) for v in M]
    Ka, Kb, Kc = K
    La, Lb, Lc = L
    Mb, Mc = M
    m = _empty_meta()
    m['group_names'] = ['ALIGN', 'LAG', 'LEAD']
    c = 0
    for k in range(Ka):
        for l in range(La):
            m['group_id'].append(1); m['mem_delay'].append(l); m['env_delay'].append(l)
            m['nlin'].append(2 * k + 1)
            m['labels'].append(f'ALIGN k={k} ord={2 * k + 1} l={l}')
            m['col_index'].append(c); c += 1
    for k in range(Kb):
        for l in range(Lb):
            for mm in range(Mb):
                m['group_id'].append(2); m['mem_delay'].append(l)
                m['env_delay'].append(l + mm + 1)
                # 多项式阶：x·|x_env|^{k+1} -> 1 + 2(k+1) = 2k+3
                m['nlin'].append(2 * k + 3)
                m['labels'].append(f'LAG k={k} ord={2 * k + 3} l={l} m={mm}')
                m['col_index'].append(c); c += 1
    for k in range(Kc):
        for l in range(Lc):
            for mm in range(Mc):
                m['group_id'].append(3); m['mem_delay'].append(l)
                m['env_delay'].append(l - mm - 1)
                m['nlin'].append(2 * k + 3)
                m['labels'].append(f'LEAD k={k} ord={2 * k + 3} l={l} m={mm}')
                m['col_index'].append(c); c += 1
    meta_ = _finalize_meta(m)
    expected = Ka * La + Kb * Lb * Mb + Kc * Lc * Mc
    if meta_['labels'].size != expected:
        raise AssertionError(f'GMP meta cols {meta_["labels"].size} != {expected}')
    return meta_


def build_dvrnn_meta(M, K, term):
    """DVRNN (Model/DVR_NN.py: get_basis, term=t) 的组/列元数据。

    组顺序由 term 决定（见 `_DVRNN_GROUP_TABLE`）。
    `LIN` 有 M+1 列；其余组各 K(M+1) 列，张量 (M+1,K) flatten（窗口列外层、k 内层）。
    核结构::

        NL1  : core·e^{jθ(n-m)}          NL21: NL1·|x(n)|
        NL22 : core·x(n)                 NL23: core·x(n-m)
        NL24 : core·e^{jθ(n)}·|x(n-m)|   DDR2: core·x(n)²·conj(x(n-m))
        DDR51: core·x(n)³·conj(x(n-m))²

    **窗口列序与物理延迟**：`get_basis` 的输入 x_window 由
    ``volterra_nn.create_memory_seq`` 生成，列顺序是
    ``[x(n-M), x(n-M+1), ..., x(n)]``（最老 → 最新）。因此第 q 列对应的
    **物理延迟是 d = M - q**。导出元数据 ``mem_delay``/``env_delay``/``labels``
    统一记录物理延迟 d（这样 MATLAB 端按 mem_delay 对齐 AM/AM 才正确）。
    """
    M = int(M)
    K = int(K)
    term = int(term)
    if term not in _DVRNN_GROUP_TABLE:
        raise ValueError(f'DVRNN term 必须在 0..7，收到 {term}')
    groups = _DVRNN_GROUP_TABLE[term]
    m = _empty_meta()
    m['group_names'] = list(groups)
    c = 0
    for gi, name in enumerate(groups, start=1):
        if name == 'LIN':
            for q in range(M + 1):
                d = M - q                      # 窗口列 q -> 物理延迟 d
                m['group_id'].append(gi); m['mem_delay'].append(d)
                m['env_delay'].append(0)       # LIN 无包络因子
                m['nlin'].append(0)
                m['labels'].append(f'LIN m={d}'); m['col_index'].append(c); c += 1
        else:
            ed = _DVRNN_ENV_DELAY[name]
            for q in range(M + 1):
                d = M - q
                for k in range(K):
                    m['group_id'].append(gi); m['mem_delay'].append(d)
                    m['env_delay'].append(d if ed == 'm' else int(ed))
                    m['nlin'].append(k + 1)
                    m['labels'].append(f'{name} m={d} k={k + 1}')
                    m['col_index'].append(c); c += 1
    meta_ = _finalize_meta(m)
    if term == 0:
        expected = K * (M + 1)
    else:
        expected = (M + 1) * (1 + term * K)
    if meta_['labels'].size != expected:
        raise AssertionError(f'DVRNN meta cols {meta_["labels"].size} != {expected}')
    return meta_


def build_kfcnn_meta(win_len, M2, K, include_linear=True):
    """KFCNN (Model/KFC_NN.py: get_basis) 的组/列元数据。

    - KFC: K(M2+1) 列，由全连接幅度网络 + 相位网络生成，**无固定物理延迟索引**，
          约定 mem_delay=-1，nlin=(组内列号 % K)+1；
    - LIN: 可选的 win_len 列（win_len = model.DVR_layers[0].in_features = M+1）。
      `get_basis` 的 LIN 列直接取记忆窗口 ``[x(n-M),...,x(n)]``（最老 → 最新），
      窗口第 q 列的**物理延迟是 d = win_len-1-q**，因此元数据记录 d（而非 q）。
    - AKFCNN 的基函数只包含 KFC 部分（BO 层已经压缩记忆），应传
      include_linear=False；此时 P=(M2+1)*K。
    """
    win_len = int(win_len)
    M2 = int(M2)
    K = int(K)
    include_linear = bool(include_linear)
    m = _empty_meta()
    m['group_names'] = ['KFC', 'LIN'] if include_linear else ['KFC']
    c = 0
    n_kfc = (M2 + 1) * K
    for p in range(n_kfc):
        m['group_id'].append(1); m['mem_delay'].append(-1); m['env_delay'].append(-1)
        m['nlin'].append(p % K + 1)
        m['labels'].append(f'KFC p={p} branch={p % K + 1}')
        m['col_index'].append(c); c += 1
    if include_linear:
        for q in range(win_len):
            d = win_len - 1 - q                       # 窗口列 q -> 物理延迟 d
            m['group_id'].append(2); m['mem_delay'].append(d); m['env_delay'].append(0)
            m['nlin'].append(0); m['labels'].append(f'LIN m={d}')
            m['col_index'].append(c); c += 1
    meta_ = _finalize_meta(m)
    expected = (M2 + 1) * K + (win_len if include_linear else 0)
    if meta_['labels'].size != expected:
        raise AssertionError(f'KFCNN meta cols {meta_["labels"].size} != {expected}')
    return meta_


def build_vdtdnn_kfc_meta(P):
    """VDTDNN_KFC (Model/VDTDNN_KFC.py: get_basis) 的组/列元数据。

    该模型的 P 个核函数与记忆抽头一一对应（P = M+1）::

        phi_m(n) = A_m(n) * exp(j*theta(n-m)),  m = 0..M

    其中 A_m(n) 由前馈网络从包络特征生成、theta 为 x(n-m) 的相位。
    因此 ``mem_delay = env_delay = m``，单组 ``KFC_TAP``。
    """
    P = int(P)
    m = _empty_meta()
    m['group_names'] = ['KFC_TAP']
    for i in range(P):
        m['group_id'].append(1)
        m['mem_delay'].append(i)
        m['env_delay'].append(i)
        m['nlin'].append(0)
        m['labels'].append(f'KFC_TAP m={i}')
        m['col_index'].append(i)
    meta_ = _finalize_meta(m)
    if meta_['labels'].size != P:
        raise AssertionError(f'VDTDNN_KFC meta cols {meta_["labels"].size} != {P}')
    return meta_


def build_pntdnn_kfc_meta(P):
    """PNTDNN_KFC (Model/PNTDNN_KFC.py: get_basis) 的组/列元数据。

    该模型的 P 个核函数由前馈网络直接生成实部/虚部（相位归一化域），再乘
    ``conj(r)`` 做输出相位恢复；核函数**没有固定的物理延迟索引**，单组 ``PNKFC``：
    ``mem_delay = env_delay = -1``，``nlin = 列号+1``（分支序号，1 基）。
    """
    P = int(P)
    m = _empty_meta()
    m['group_names'] = ['PNKFC']
    for p in range(P):
        m['group_id'].append(1)
        m['mem_delay'].append(-1)
        m['env_delay'].append(-1)
        m['nlin'].append(p + 1)
        m['labels'].append(f'PNKFC p={p + 1}')
        m['col_index'].append(p)
    meta_ = _finalize_meta(m)
    if meta_['labels'].size != P:
        raise AssertionError(f'PNTDNN_KFC meta cols {meta_["labels"].size} != {P}')
    return meta_


# =====================================================================
# 2. 通用小工具
# =====================================================================

def _to_numpy(a):
    """torch.Tensor / list / ndarray -> ndarray（尽量不复制 dtype）。"""
    if torch is not None and isinstance(a, torch.Tensor):
        return a.detach().cpu().numpy()
    return np.asarray(a)


def _as_complex_1d(a, name='array'):
    a = np.asarray(_to_numpy(a)).ravel()
    if a.dtype != np.complex128:
        a = a.astype(np.complex128)
    return a


def _create_memory_seq(data, M):
    """与 Model/volterra_nn.py:create_memory_seq 完全一致的内存窗口构造。

    返回 (len(data), M+1)，第 i 行是 [x(i-M), ..., x(i)]（前面用信号尾部循环填充）。
    """
    data = np.asarray(data).ravel()
    L = len(data)
    if int(M) <= 0:
        return data.reshape(-1, 1)
    data_new = np.concatenate((data[L - int(M):L], data), axis=0)
    seq = np.empty((L, int(M) + 1), dtype=data.dtype)
    for i in range(int(M), len(data_new)):
        seq[i - int(M)] = data_new[i - int(M):i + 1]
    return seq


def _nmse_db(y, y_pred):
    """与 function.Function_Calculate.nmse 相同的 rms 归一化 NMSE（dB）。"""
    y = np.asarray(y).ravel()
    y_pred = np.asarray(y_pred).ravel()
    ry = y / (np.sqrt(np.mean(np.abs(y) ** 2)) + 1e-30)
    rp = y_pred / (np.sqrt(np.mean(np.abs(y_pred) ** 2)) + 1e-30)
    mse_err = np.mean(np.abs(ry - rp) ** 2)
    mse_x = np.mean(np.abs(ry) ** 2)
    return float(10.0 * np.log10(mse_err / (mse_x + 1e-30) + 1e-30))


def _sanitize_tag(tag):
    tag = str(tag).strip()
    tag = re.sub(r'[<>:"/\\|?*]', '_', tag)
    tag = re.sub(r'\s+', ' ', tag).strip()
    tag = tag.strip('. ')
    if len(tag) > 120:
        tag = tag[:120]
    return tag or 'model'


def _seq_layer_dims(seq):
    """从 nn.Sequential(Linear+act...) 反推 [in, hidden..., out]。"""
    dims = []
    for module in seq:
        if module.__class__.__name__ == 'Linear':
            if not dims:
                dims.append(int(module.in_features))
            dims.append(int(module.out_features))
    return dims


def _model_device(model):
    if torch is None:
        return 'cpu'
    try:
        return next(model.parameters()).device
    except Exception:
        return torch.device('cpu')


def _output_weight(model):
    """NN 模型输出层实权重（2×2P）；闭式模型返回空数组。"""
    if hasattr(model, 'linear') and model.linear is not None and hasattr(model.linear, 'weight'):
        try:
            w = model.linear.weight.detach().cpu().numpy()
            return np.asarray(w, dtype=np.float64)
        except Exception:
            return np.zeros((0, 0), dtype=np.float64)
    return np.zeros((0, 0), dtype=np.float64)


def _log(logger, level, msg):
    if logger is not None:
        try:
            getattr(logger, level)(msg)
            return
        except Exception:
            pass
    print(f'[KernelExport] {msg}')


def _slice_roll_basis(basis_fn, x, row_start, n, pad, tail=0):
    """对 np.roll 构造的基函数：用前后 pad/tail 保护样本，取中间 n 行。"""
    x = np.asarray(x).ravel()
    L = len(x)
    row_start = int(row_start)
    n = int(n)
    if row_start < int(pad):
        raise ValueError(f'row_start={row_start} < 边界保护 pad={pad}，'
                         f'np.roll 循环边界会污染导出段；请增大 row_start')
    if row_start + n + int(tail) > L:
        raise ValueError(f'导出段 [row_start, row_start+n+tail)={row_start}+{n}+{tail} '
                         f'超出信号长度 {L}')
    lo = row_start - int(pad)
    hi = row_start + n + int(tail)
    X = np.asarray(basis_fn(x[lo:hi]))
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    off = row_start - lo
    if off + n > X.shape[0]:
        raise ValueError(f'基函数行数不足: 需要 {off + n}, 实际 {X.shape[0]}')
    return X[off:off + n]


def _roll_padding(kind, model):
    """np.roll 类基函数（DVR/GMP）需要的头/尾保护样本数。"""
    if kind == 'DVR':
        return int(model.M) + 1, 0
    if kind == 'GMP':
        p = int(max(model.L)) + int(max(model.M)) + 1
        return p, p
    return 0, 0


# =====================================================================
# 3. 各模型 info：列数、边界、基函数构造、系数提取
# =====================================================================

def describe_model(model_name, model):
    """返回 dict(kind, P, boundary, win_len, meta, params, source_file)。

    供集成端 / 独立脚本在导出前统一计算 row_start。
    """
    kind = str(model_name).upper()
    if kind == 'DVR':
        M = int(model.M)
        meta = build_dvr_meta(M, model.threshold)
        return dict(kind=kind, P=int(meta['labels'].size), boundary=M + 1, win_len=None,
                    meta=meta, params=_dvr_params(model), source_file='')
    if kind == 'GMP':
        K = [int(v) for v in model.K]
        L = [int(v) for v in model.L]
        Mm = [int(v) for v in model.M]
        meta = build_gmp_meta(K, L, Mm)
        return dict(kind=kind, P=int(meta['labels'].size),
                    boundary=int(max(L) + max(Mm) + 1), win_len=None,
                    meta=meta, params=_gmp_params(model), source_file='')
    if kind == 'DVRNN':
        M = int(model.M)
        K = int(model.K)
        term = int(getattr(model, 'term', 6))
        if term == 0:
            raise ValueError(
                'DVRNN term=0 时 get_basis 只输出 NL1 组（P=K(M+1)），缺少 LIN 组，'
                '与模型 linear 层 (P=M+1+K(M+1)*term) 不一致，属于原模型未定义状态；'
                '请使用 term>=1 的配置导出。')
        meta = build_dvrnn_meta(M, K, term)
        win_len = M + 1
        P = int(meta['labels'].size)
        lin_in = int(model.linear.in_features) // 2 if hasattr(model, 'linear') else P
        if term >= 1 and lin_in != P:
            raise AssertionError(
                f'DVRNN 基函数列数 {P} 与 linear.in_features/2 {lin_in} 不一致；'
                f'请检查 layer_dims=(M+1)*K*P_out 的构造')
        return dict(kind=kind, P=P, boundary=win_len, win_len=win_len,
                    meta=meta, params=_dvrnn_params(model), source_file='')
    if kind == 'KFCNN':
        dims = _seq_layer_dims(model.DVR_layers)
        if not dims:
            raise ValueError('KFCNN: 无法从 DVR_layers 推断层结构')
        # AKFCNN 的 DVR_layers 输入是 BO 压缩后的 M2+1，但模型的真实输入窗口仍是 M+1。
        # 这里统一用 model.M+1 作为窗口长度；BO 的压缩维度不改变外部窗口长度。
        win_len = int(getattr(model, 'M', dims[0] - 1)) + 1
        M2 = int(model.M2)
        K = int(model.K)
        base_p = (M2 + 1) * K
        lin_in = int(model.linear.in_features) // 2 if hasattr(model, 'linear') else base_p
        if lin_in == base_p:
            include_linear = False
        elif lin_in == base_p + win_len:
            include_linear = True
        else:
            raise AssertionError(
                f'KFCNN: linear.in_features/2={lin_in} 与 KFC 基函数列数 {base_p} '
                f'或 KFC+LIN 列数 {base_p + win_len} 都不一致；'
                f'M={win_len - 1}，M2={M2}，K={K}')
        meta = build_kfcnn_meta(win_len, M2, K, include_linear=include_linear)
        P = int(meta['labels'].size)
        if lin_in != P:
            raise AssertionError(
                f'KFCNN 基函数列数 {P} 与 linear.in_features/2 {lin_in} 不一致；'
                f'get_basis 的窗口长度应为 M+1={win_len}，M2={M2}，K={K}')
        return dict(kind=kind, P=P, boundary=win_len, win_len=win_len,
                    meta=meta, params=_kfcnn_params(model), source_file='')
    if kind == 'VDTDNN_KFC':
        M = int(model.M)
        P = int(getattr(model, 'P', M + 1))
        meta = build_vdtdnn_kfc_meta(P)
        win_len = M + 1
        lin_in = int(model.linear.in_features) // 2 if hasattr(model, 'linear') else P
        if lin_in != P:
            raise AssertionError(
                f'VDTDNN_KFC 基函数列数 {P} 与 linear.in_features/2 {lin_in} 不一致；'
                f'请检查 layer_dims 最后一维是否为 M+1={M + 1}')
        return dict(kind=kind, P=P, boundary=win_len, win_len=win_len,
                    meta=meta, params=_vdtdnn_kfc_params(model), source_file='')
    if kind == 'PNTDNN_KFC':
        M = int(model.M)
        P = int(getattr(model, 'P', 0))
        if P <= 0:
            raise ValueError('PNTDNN_KFC: 无法从模型推断核函数个数 P')
        meta = build_pntdnn_kfc_meta(P)
        win_len = M + 1
        lin_in = int(model.linear.in_features) // 2 if hasattr(model, 'linear') else P
        if lin_in != P:
            raise AssertionError(
                f'PNTDNN_KFC 基函数列数 {P} 与 linear.in_features/2 {lin_in} 不一致；'
                f'请检查 layer_dims 最后一维是否为 2P={2 * P}')
        return dict(kind=kind, P=P, boundary=win_len, win_len=win_len,
                    meta=meta, params=_pntdnn_kfc_params(model), source_file='')
    raise ValueError(f'不支持的 model_name: {model_name}')


def _dvr_params(model):
    th = np.asarray(model.threshold, dtype=np.float64).ravel()
    return dict(M=np.int32(int(model.M)), K=np.int32(int(th.size)),
                threshold=th.reshape(1, -1))


def _gmp_params(model):
    return dict(K=np.asarray(model.K, dtype=np.float64).reshape(1, -1),
                L=np.asarray(model.L, dtype=np.float64).reshape(1, -1),
                M=np.asarray(model.M, dtype=np.float64).reshape(1, -1))


def _dvrnn_params(model):
    dims = _seq_layer_dims(model.DVR_layers) if hasattr(model, 'DVR_layers') else []
    return dict(M=np.int32(int(model.M)), K=np.int32(int(model.K)),
                term=np.int32(int(getattr(model, 'term', 6))),
                layer_dims=np.asarray(dims, dtype=np.int32).reshape(1, -1),
                activation=str(getattr(model, 'activation', '')))


def _kfcnn_params(model):
    dims = _seq_layer_dims(model.DVR_layers)
    dims_phase = _seq_layer_dims(model.phase_layers)
    M = int(getattr(model, 'M', dims[0] - 1))
    return dict(M=np.int32(M), M2=np.int32(int(model.M2)),
                K=np.int32(int(model.K)),
                layer_dims=np.asarray(dims, dtype=np.int32).reshape(1, -1),
                layer_dims_phase=np.asarray(dims_phase, dtype=np.int32).reshape(1, -1),
                activation=str(getattr(model, 'activation', '')))


def _vdtdnn_kfc_params(model):
    dims = _seq_layer_dims(model.amp_layers) if hasattr(model, 'amp_layers') else []
    return dict(M=np.int32(int(model.M)), K=np.int32(int(model.K)),
                P=np.int32(int(getattr(model, 'P', model.M + 1))),
                layer_dims=np.asarray(dims, dtype=np.int32).reshape(1, -1),
                activation=str(getattr(model, 'activation', '')))


def _pntdnn_kfc_params(model):
    dims = _seq_layer_dims(model.layers) if hasattr(model, 'layers') else []
    return dict(M=np.int32(int(model.M)), K=np.int32(int(model.K)),
                P=np.int32(int(getattr(model, 'P', 0))),
                layer_dims=np.asarray(dims, dtype=np.int32).reshape(1, -1),
                activation=str(getattr(model, 'activation', '')))


def _nn_forward_basis(model, x, row_start, n, win_len):
    """NN 模型基函数：窗口 -> model.get_basis，返回 (n,P) complex128。"""
    if torch is None:
        raise RuntimeError('需要 PyTorch 才能导出 DVRNN/KFCNN/VDTDNN_KFC/PNTDNN_KFC 核函数')
    seq = _create_memory_seq(np.asarray(x).ravel(), win_len - 1)
    if row_start < 0 or row_start + n > seq.shape[0]:
        n = seq.shape[0] - row_start
        if n <= 0:
            raise ValueError('row_start 超出信号长度')
    device = _model_device(model)
    x_win = torch.from_numpy(np.ascontiguousarray(seq[row_start:row_start + n])).to(device)
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            basis = model.get_basis(x_win)
    finally:
        if was_training:
            model.train()
    if isinstance(basis, torch.Tensor):
        basis = basis.detach().cpu().numpy()
    return np.asarray(basis)


def _extract_nn_coef(model, win_len, x_train, y_train, alpha):
    if torch is None:
        raise RuntimeError('需要 PyTorch 才能提取 DVRNN/KFCNN/VDTDNN_KFC/PNTDNN_KFC 系数')
    x_train = np.asarray(x_train).ravel()
    y_train = np.asarray(y_train).ravel()
    seq = _create_memory_seq(x_train, win_len - 1)
    device = _model_device(model)
    x_win = torch.from_numpy(np.ascontiguousarray(seq)).to(device)
    y_t = torch.from_numpy(np.ascontiguousarray(y_train)).to(device)
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            coef = model.DVR_NN_e(x_win, y_t, alpha=alpha)
    finally:
        if was_training:
            model.train()
    return _as_complex_1d(coef)


def _build_basis(kind, model, x, row_start, n, win_len, padding=(0, 0)):
    """按模型类型构造导出段核函数矩阵（complex128, n×P）。"""
    if kind == 'DVR':
        pad, tail = padding
        return _slice_roll_basis(lambda xw: model.DVR_get_basis(xw), x, row_start, n, pad, tail)
    if kind == 'GMP':
        pad, tail = padding
        return _slice_roll_basis(lambda xw: model.get_basis(xw), x, row_start, n, pad, tail)
    if kind in ('DVRNN', 'KFCNN', 'VDTDNN_KFC', 'PNTDNN_KFC'):
        return _nn_forward_basis(model, x, row_start, n, win_len)
    raise ValueError(kind)


def _extract_coef(kind, model, x_train, y_train, alpha, win_len):
    """按模型类型提取系数（complex128, P）。alpha 为 None 时用该模型的默认值。"""
    if kind == 'DVR':
        a = 1e-7 if alpha is None else float(alpha)
        return _as_complex_1d(model.DVR_e(x_train, y_train, alpha=a))
    if kind == 'GMP':
        a = 1e-7 if alpha is None else float(alpha)
        return _as_complex_1d(model.model_e(x_train, y_train, alpha=a))
    if kind in ('DVRNN', 'KFCNN', 'VDTDNN_KFC', 'PNTDNN_KFC'):
        a = 1e-5 if alpha is None else float(alpha)
        return _extract_nn_coef(model, win_len, x_train, y_train, a)
    raise ValueError(kind)


# =====================================================================
# 4. 导出主函数
# =====================================================================

def export_model_kernel(model_name, model, x, y, coef=None, fs=1.0, bw=1.0,
                        out_dir='results/modeling/kernel_data', signal_name='',
                        model_tag=None, file_tag=None, x_train=None, y_train=None,
                        n_export=8192, row_start=None, dtype='single',
                        alpha=None, source_file='', logger=None,
                        compress=False, extra_info=None):
    """导出一个模型的核函数矩阵与系数矩阵到 `.mat`（契约 v1.0）。

    Parameters
    ----------
    model_name : 'DVR' | 'GMP' | 'DVRNN' | 'KFCNN' | 'VDTDNN_KFC' | 'PNTDNN_KFC'
    model : 对应模型对象（已训练/已提参）
    x, y : 完整验证段信号（复数基带）；导出其中 [row_start, row_start+n)
    coef : 若已提取则直接使用；None 时用 x_train/y_train 重新提取
    x_train, y_train : 系数提取（重新提取时必需）
    n_export : 导出行数（受信号长度限制）
    row_start : 导出段 0 基起始行；None 时取 boundary+11（跳过 roll 边界）
    dtype : 'single'（默认，X/coef/x/y/y_pred 均 complex single）或 'double'
    alpha : 正则化系数（None -> DVR/GMP 1e-7，NN 1e-5）
    source_file : NN 权重路径（写入 .mat 记录）
    extra_info : dict，合并进 model_params 的额外字段（可选）

    Returns
    -------
    dict : mat_path / P / N / row_start / nmse_db / model_name / model_tag
    """
    kind = str(model_name).upper()
    info = describe_model(kind, model)
    P = info['P']
    meta = info['meta']
    if info.get('source_file'):
        source_file = info['source_file']

    x_all = _as_complex_1d(x, 'x')
    y_all = _as_complex_1d(y, 'y')
    if len(x_all) != len(y_all):
        raise ValueError(f'x 与 y 长度不一致: {len(x_all)} vs {len(y_all)}')

    boundary = int(info['boundary'])
    pad, tail = _roll_padding(kind, model)
    if row_start is None:
        row_start = int(pad) + 11
    row_start = int(row_start)
    if row_start < int(pad):
        raise ValueError(f'row_start={row_start} 小于核函数循环边界 pad={pad}，'
                         f'请设为 >= {pad}（默认 pad+11）')
    n = int(min(int(n_export), len(x_all) - row_start - int(tail)))
    if n < 64:
        raise ValueError(f'可导出样本太少: n={n} (row_start={row_start}, '
                         f'tail={tail}, len(x)={len(x_all)})')

    X = _build_basis(kind, model, x_all, row_start, n, info['win_len'],
                     padding=(pad, tail))
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    if X.shape[0] != n:
        raise AssertionError(f'基函数行数 {X.shape[0]} != 需求 {n}')
    if X.shape[1] != P:
        raise AssertionError(f'基函数列数 {X.shape[1]} != 元数据列数 {P}')
    n = X.shape[0]

    if coef is None:
        if x_train is None or y_train is None:
            raise ValueError('coef=None 时需要提供 x_train/y_train 以重新提取系数')
        coef = _extract_coef(kind, model, x_train, y_train, alpha, info['win_len'])
    coef = _as_complex_1d(coef, 'coef').reshape(-1, 1)
    if coef.shape[0] != P:
        raise AssertionError(f'coef 长度 {coef.shape[0]} != 核函数列数 {P}')

    x_seg = x_all[row_start:row_start + n]
    y_seg = y_all[row_start:row_start + n]
    y_pred = (X @ coef).ravel()
    nmse = _nmse_db(y_seg, y_pred)

    dt = np.complex64 if str(dtype).lower() == 'single' else np.complex128

    params = dict(info['params'])
    if extra_info:
        for k, v in extra_info.items():
            params[str(k)] = v
    params = {k: v for k, v in params.items() if v is not None}

    mat = dict(
        file_version=FILE_VERSION,
        model_name=kind,
        model_tag=str(model_tag) if model_tag else kind,
        signal_name=str(signal_name),
        source_file=str(source_file),
        fs=np.float64(fs),
        bw=np.float64(bw),
        N=np.int32(n),
        P=np.int32(P),
        X=np.asarray(X, dtype=dt),
        coef=np.asarray(coef, dtype=dt),
        x=np.asarray(x_seg, dtype=dt).reshape(-1, 1),
        y=np.asarray(y_seg, dtype=dt).reshape(-1, 1),
        y_pred=np.asarray(y_pred, dtype=dt).reshape(-1, 1),
        group_id=meta['group_id'],
        group_names=meta['group_names'],
        mem_delay=meta['mem_delay'],
        env_delay=meta['env_delay'],
        nlin=meta['nlin'],
        labels=meta['labels'],
        row_start=np.int32(row_start),
        nmse_db=np.float64(nmse),
        model_params=params,
        W_out=_output_weight(model),
        export_time=time.strftime('%Y-%m-%d %H:%M:%S'),
    )

    os.makedirs(out_dir, exist_ok=True)
    tag = _sanitize_tag(file_tag if file_tag else (model_tag if model_tag else kind))
    mat_path = os.path.join(out_dir, f'kernel_{tag}.mat')
    from scipy.io import savemat  # 惰性导入，便于无 scipy 环境执行元数据自检
    savemat(mat_path, mat, do_compression=bool(compress), oned_as='column')

    _log(logger, 'info',
         f'[{kind}] kernel exported: {mat_path}  N={n} P={P} '
         f'row_start={row_start} NMSE={nmse:.2f} dB groups={list(meta["group_names"].ravel())}')
    return dict(mat_path=mat_path, P=P, N=int(n), row_start=row_start,
                nmse_db=nmse, model_name=kind,
                model_tag=str(model_tag) if model_tag else kind, dtype=str(dtype))


def export_model_kernel_safe(model_name, model, **kwargs):
    """`export_model_kernel` 的容错包装：失败只记录、不抛异常（供 test_model.py 调用）。"""
    logger = kwargs.get('logger', None)
    out_dir = kwargs.get('out_dir', 'results/modeling/kernel_data')
    try:
        return export_model_kernel(model_name, model, **kwargs)
    except Exception as exc:  # pragma: no cover - 运行期保护
        msg = f'[{model_name}] kernel export FAILED: {exc!r}'
        try:
            if logger is not None:
                logger.error(msg)
            else:
                print('[KernelExport] ' + msg)
        except Exception:
            pass
        try:
            os.makedirs(out_dir, exist_ok=True)
            with open(os.path.join(out_dir, 'export_errors.txt'), 'a', encoding='utf-8') as f:
                f.write(f'{time.strftime("%Y-%m-%d %H:%M:%S")} {msg}\n')
        except Exception:
            pass
        return None


# =====================================================================
# 5. 自检（无 torch/scipy 也可运行）
# =====================================================================

def _self_test():
    ok = 0

    # DVR
    for M in (0, 5, 40):
        for K in (1, 3, 9):
            th = np.linspace(0.1, 0.9, K)
            meta = build_dvr_meta(M, th)
            expect = (M + 1) + 2 * K * (M + 1) + 3 * K * M
            assert meta['labels'].size == expect, (M, K)
            # 组计数
            counts = [int(np.sum(meta['group_id'] == g)) for g in range(1, 7)]
            assert counts == [M + 1, K * (M + 1), K * (M + 1), K * M, K * M, K * M]
            # 契约 v1.1：LIN/DDR1 env_delay=0，其余组 env_delay=m
            gid_d = meta['group_id'].ravel()
            zero_g = np.isin(gid_d, (1, 6))
            assert np.all(meta['env_delay'].ravel()[zero_g] == 0)
            assert np.all(meta['env_delay'].ravel()[~zero_g] == meta['mem_delay'].ravel()[~zero_g])
            ok += 1

    # GMP
    for K, L, M in [([5, 3, 3], [5, 3, 3], [2, 2]),
                    ([7, 7, 7], [40, 30, 30], [20, 20]),
                    ([9, 7, 7], [3, 3, 3], [2, 2]),
                    ([11, 9, 9], [3, 3, 3], [4, 4])]:
        meta = build_gmp_meta(K, L, M)
        expect = K[0] * L[0] + K[1] * L[1] * M[0] + K[2] * L[2] * M[1]
        assert meta['labels'].size == expect, (K, L, M)
        # 契约 v1.1：ALIGN nlin=2k+1（奇数），LAG/LEAD nlin=2k+3（奇数）
        gid = meta['group_id'].ravel()
        assert np.all(meta['nlin'].ravel()[gid == 1] % 2 == 1)
        assert np.all(meta['nlin'].ravel()[gid == 2] % 2 == 1)
        assert np.all(meta['nlin'].ravel()[gid == 3] % 2 == 1)
        ok += 1

    # DVRNN
    for term in range(8):
        for M in (0, 5, 10, 40):
            for K in (1, 3):
                meta = build_dvrnn_meta(M, K, term)
                expect = K * (M + 1) if term == 0 else (M + 1) * (1 + term * K)
                assert meta['labels'].size == expect, (term, M, K)
                # LIN env_delay=0，其它组 env_delay=m（均为物理延迟）
                names = list(meta['group_names'].ravel())
                mem = meta['mem_delay'].ravel()
                for gi, gname in enumerate(names, start=1):
                    sel = meta['group_id'].ravel() == gi
                    want = np.zeros(int(sel.sum()), dtype=int) if gname == 'LIN' \
                        else mem[sel]
                    assert np.array_equal(meta['env_delay'].ravel()[sel], want), (term, gname)
                    # create_memory_seq 窗口最老在前：列 q 的物理延迟 = M-q
                    if gname == 'LIN':
                        assert np.array_equal(mem[sel], np.arange(M, -1, -1)), (term, gname)
                    else:
                        assert np.array_equal(
                            mem[sel], np.repeat(np.arange(M, -1, -1), K)), (term, gname)
        ok += 1

    # KFCNN
    for win_len, K, M2 in [(11, 2, 10), (8, 2, 7), (6, 1, 5), (21, 3, 20)]:
        meta = build_kfcnn_meta(win_len, M2, K)
        assert meta['labels'].size == (M2 + 1) * K + win_len
        # KFC 组 mem_delay 必须为 -1、env_delay 必须为 -1；LIN 组 env_delay=0
        n_kfc = (M2 + 1) * K
        assert np.all(meta['mem_delay'][:n_kfc] == -1)
        assert np.all(meta['env_delay'][:n_kfc] == -1)
        assert np.all(meta['env_delay'][n_kfc:] == 0)
        # LIN 列是 create_memory_seq 窗口 [x(n-M),...,x(n)] -> 物理延迟 M..0
        assert np.array_equal(meta['mem_delay'][n_kfc:].ravel(),
                              np.arange(win_len - 1, -1, -1))
        ok += 1

    # VDTDNN_KFC：P 个核 = P 个记忆抽头（P=M+1），mem/env = m
    for P in (1, 8, 11, 41):
        meta = build_vdtdnn_kfc_meta(P)
        assert meta['labels'].size == P
        assert np.all(meta['group_id'] == 1)
        assert np.array_equal(meta['mem_delay'].ravel(), np.arange(P))
        assert np.array_equal(meta['env_delay'].ravel(), np.arange(P))
        assert list(meta['group_names'].ravel()) == ['KFC_TAP']
        ok += 1

    # PNTDNN_KFC：P 个学习核，无固定物理延迟（mem/env = -1），nlin=列号+1
    for P in (2, 22, 44):
        meta = build_pntdnn_kfc_meta(P)
        assert meta['labels'].size == P
        assert np.all(meta['group_id'] == 1)
        assert np.all(meta['mem_delay'] == -1)
        assert np.all(meta['env_delay'] == -1)
        assert np.array_equal(meta['nlin'].ravel(), np.arange(1, P + 1))
        assert list(meta['group_names'].ravel()) == ['PNKFC']
        ok += 1

    # _create_memory_seq 与 Model/volterra_nn 定义一致性（纯 numpy 复刻验证）
    rng = np.random.default_rng(0)
    xx = rng.standard_normal(37) + 1j * rng.standard_normal(37)
    seq = _create_memory_seq(xx, 3)
    assert seq.shape == (37, 4)
    assert np.allclose(seq[0], np.array([xx[34], xx[35], xx[36], xx[0]]))
    assert np.allclose(seq[5], xx[2:6])
    ok += 1

    # NMSE 自检：y_pred=y 时应为很小的负数
    assert _nmse_db(xx, xx) < -50
    print(f'[KernelExport] self-test PASS ({ok} cases)')


if __name__ == '__main__':
    _self_test()
