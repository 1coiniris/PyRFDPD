# -*- coding: utf-8 -*-
"""PyRFDPD 环境自检。

用法（必须在项目根目录执行）：

    .\\.venv\\Scripts\\python.exe tools\\check_env.py

检查项：
    1. 解释器与关键包版本
    2. Model/ function/ Instrument/ pyrfdpd/ 全模块能否导入
    3. numpy / scipy 数值链路
    4. 项目自有模型（Model.gmp）能否正常提取与评估
    5. PyTorch 是否真的能用 GPU（会跑一次矩阵乘和一个小网络训练）
    6. matplotlib 无界面出图
    7. 仪表驱动（只导入，不连设备）

全部通过退出码 0，否则 1。
"""
from __future__ import annotations

import os
import pathlib
import sys
import tempfile
import time
import traceback

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

ROOT = pathlib.Path(__file__).resolve().parent.parent

# 项目代码用的是以仓库根目录为基准的导入（import Model.gmp / from function import ...）。
# 从 tools/ 里运行脚本时 Python 只会把 tools/ 放进 sys.path，所以这里手动补上根目录。
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

FAILED: list[tuple[str, BaseException]] = []


def section(title: str) -> None:
    print()
    print("=" * 68)
    print(title)
    print("=" * 68)


def check(label: str, fn) -> object | None:
    try:
        result = fn()
        print(f"  [通过] {label}: {result}")
        return result
    except Exception as exc:  # noqa: BLE001
        FAILED.append((label, exc))
        print(f"  [失败] {label}: {type(exc).__name__}: {exc}")
        return None


# --------------------------------------------------------------- 1. 版本信息
section("1. 解释器与关键包")


def versions() -> str:
    import numpy
    import scipy
    import matplotlib
    import torch
    import sklearn
    import pyvisa

    rows = [
        f"Python   {sys.version.split()[0]} ({sys.executable})",
        f"numpy    {numpy.__version__}",
        f"scipy    {scipy.__version__}",
        f"matplotlib {matplotlib.__version__}",
        f"torch    {torch.__version__}",
        f"sklearn  {sklearn.__version__}",
        f"pyvisa   {pyvisa.__version__}",
    ]
    return "\n      " + "\n      ".join(rows)


check("版本", versions)


# ------------------------------------------------------------ 2. 全模块导入
section("2. 项目模块导入")


# 已知的代码问题（不是环境问题），导入时单独列出、不算失败。
# 详见 ENVIRONMENT.md 第 5 节。
KNOWN_BROKEN = {
    "Model.RVTDNn_single_state": "缺 nmse_zte.py（仓库里没有这个源文件）",
}


def import_all() -> str:
    import importlib

    targets: list[str] = []
    for pkg in ("Model", "function", "Instrument", "pyrfdpd"):
        base = ROOT / pkg
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*.py")):
            if "__pycache__" in path.parts or "DPD_PRO_0607" in path.parts:
                continue
            if path.name == "__init__.py":
                continue
            targets.append(".".join(path.relative_to(ROOT).with_suffix("").parts))

    broken: list[str] = []
    skipped: list[str] = []
    for name in targets:
        try:
            importlib.import_module(name)
        except Exception as exc:  # noqa: BLE001
            if name in KNOWN_BROKEN:
                skipped.append(f"{name}: {KNOWN_BROKEN[name]}")
            else:
                broken.append(f"{name} -> {type(exc).__name__}: {exc}")

    if broken:
        raise RuntimeError(
            f"{len(broken)}/{len(targets)} 个模块导入失败:\n        "
            + "\n        ".join(broken)
        )
    message = f"{len(targets) - len(skipped)}/{len(targets)} 个模块导入成功"
    if skipped:
        message += "\n      已知跳过（代码问题，非环境问题）:\n        " + "\n        ".join(skipped)
    return message


check("Model/function/Instrument/pyrfdpd", import_all)


# --------------------------------------------------------- 3. numpy / scipy
section("3. numpy / scipy 数值链路")


def numpy_scipy() -> str:
    import numpy as np
    from scipy.linalg import pinv
    from scipy.io import loadmat, savemat

    rng = np.random.default_rng(0)
    x = (rng.standard_normal(4096) + 1j * rng.standard_normal(4096)).astype(np.complex128)
    a = pinv(np.outer(x[:64].conj(), x[:64]))
    assert a.shape == (64, 64)
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "t.mat")
        savemat(path, {"x": x[:16]})
        back = loadmat(path)["x"]
        assert back.size == 16
    return "pinv / savemat / loadmat 正常"


check("复数矩阵与 mat 读写", numpy_scipy)


# ------------------------------------------------------------ 4. 项目模型
section("4. 项目自有模型 (Model.gmp)")


def project_gmp() -> str:
    import numpy as np

    import Model.gmp as gmp_model
    from function import Function_Calculate as cal
    from function import Function_Lib as fun  # noqa: F401  验证 sklearn 导入链

    rng = np.random.default_rng(1)
    x = rng.standard_normal(8192) + 1j * rng.standard_normal(8192)
    x /= np.sqrt(np.mean(np.abs(x) ** 2))
    y = x * (1 - 0.08 * np.abs(x) ** 2) + 0.005 * rng.standard_normal(8192)

    model = gmp_model.GMP(K=[5, 3, 3], L=[4, 2, 2], M=[2, 2])
    coef = model.model_e(x, y)
    nmse = cal.nmse(y, model.model_v(x, coef))
    return f"GMP 提取成功，NMSE = {nmse:.2f} dB"


check("GMP 提取 + 评估", project_gmp)


# ---------------------------------------------------------------- 5. torch
section("5. PyTorch / CUDA")


def torch_info() -> str:
    import torch

    rows = [f"torch {torch.__version__}", f"cuda_available = {torch.cuda.is_available()}"]
    if torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability(0)
        rows += [
            f"device     = {torch.cuda.get_device_name(0)}",
            f"capability = sm_{major}{minor}",
            f"cuda_runtime = {torch.version.cuda}",
            f"cudnn      = {torch.backends.cudnn.version()}",
            f"device_count = {torch.cuda.device_count()}",
        ]
    return "\n      " + "\n      ".join(rows)


check("torch 与 GPU 信息", torch_info)


def torch_compute() -> str:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA 不可用，训练会静默退化到 CPU")
    device = torch.device("cuda")
    a = torch.randn(2048, 2048, device=device)
    for _ in range(3):
        _ = a @ a
    torch.cuda.synchronize()
    n = 20
    t0 = time.perf_counter()
    for _ in range(n):
        c = a @ a
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / n
    assert torch.isfinite(c).all()
    return f"2048x2048 fp32 矩阵乘 {dt * 1e3:.2f} ms/次，约 {2 * 2048**3 / dt / 1e12:.1f} TFLOPS"


check("GPU 矩阵乘", torch_compute)


def torch_train() -> str:
    import torch
    import torch.nn as nn

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = nn.Sequential(nn.Linear(16, 64), nn.Tanh(), nn.Linear(64, 2)).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    x = torch.randn(256, 16, device=device)
    y = torch.randn(256, 2, device=device)
    first = None
    for _ in range(30):
        opt.zero_grad()
        loss = nn.functional.mse_loss(net(x), y)
        loss.backward()
        opt.step()
        if first is None:
            first = loss.item()
    if device.type != "cuda":
        raise RuntimeError("没跑在 GPU 上")
    return f"device={device.type}，loss {first:.4f} -> {loss.item():.4f}"


check("小网络训练 (autograd + Adam)", torch_train)


# ------------------------------------------------------------ 6. matplotlib
section("6. matplotlib 无界面出图")


def matplotlib_agg() -> str:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    fig, ax = plt.subplots(figsize=(4, 2.5), dpi=80)
    ax.plot(np.linspace(0, 1, 50), np.sin(np.linspace(0, 6, 50)))
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "t.png")
        fig.savefig(path)
        size = os.path.getsize(path)
    plt.close(fig)
    return f"PNG {size} bytes"


check("Agg 后端", matplotlib_agg)


# --------------------------------------------------------------- 7. 仪表
section("7. 仪表驱动（只导入，不连设备）")


def instrument() -> str:
    import pyvisa

    import Instrument.VSA  # noqa: F401
    import Instrument.VSG  # noqa: F401
    import RsSmw  # noqa: F401
    import pyrfdpd.visa.collect_signal  # noqa: F401
    import pyrfdpd.visa.down_signal  # noqa: F401
    import pyrfdpd.visa.generate_wv  # noqa: F401

    manager = pyvisa.ResourceManager()  # 与 Instrument/*.py 的调用方式一致
    return f"pyvisa {pyvisa.__version__}，当前可见 VISA 资源 {len(manager.list_resources())} 个"


check("pyvisa / RsSmw / Instrument", instrument)


# ----------------------------------------------------------------- 汇总
section("汇总")
if FAILED:
    print(f"{len(FAILED)} 项未通过：")
    for label, exc in FAILED:
        print(f"  - {label}: {type(exc).__name__}: {exc}")
    print()
    print("详细堆栈：")
    for label, exc in FAILED:
        print(f"\n--- {label} ---")
        traceback.print_exception(type(exc), exc, exc.__traceback__)
    sys.exit(1)

print("全部检查通过，环境可用。")
sys.exit(0)
