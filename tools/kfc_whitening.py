"""用 KFCNNVP 的训练子集复现幅度输入的相关性图。"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import torch

from Model.KFCNN_VP import KFCNNVP
from function import Function_Lib as fun


def main():
    torch.set_num_threads(4)
    torch.manual_seed(0)
    x, y, *_ = fun.get_data("OFDM_array_100M_16384QAM", state=0)
    model = KFCNNVP(M=40, M2=10, K=5, amp_hidden=(12, 8), phase_hidden=12, power=True)
    train, val, *_ = model.create_dataset(x, y)
    model.init_whitening(train)
    amplitude = model.amplitude_input(train.abs())
    transformed = (amplitude - model.amp_mean) @ model.amp_whitener
    with torch.no_grad():
        before = model.get_basis(val)
        model.merge_whitening()
        print("Maximum kernel difference after folding", (model.get_basis(val) - before).abs().max().item())

    plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "DejaVu Sans"],
                         "axes.unicode_minus": False})
    cmap = LinearSegmentedColormap.from_list("heat", ["#f6fafb", "#9adaca", "#309b97", "#1d6084", "#102842"])
    fig = plt.figure(figsize=(11.4, 6.15), facecolor="white")
    fig.text(.045, .92, "幅度网络输入的相关性", fontsize=19, weight="bold", color="#102842")
    fig.text(.046, .862, f"每个格子是两列特征的绝对相关系数。颜色越深，线性相关性越强。训练窗口共 {len(train):,} 个。",
             fontsize=10.8, color="#36536b")
    for i, (label, matrix) in enumerate([("白化前", amplitude), ("正则化白化后", transformed)]):
        corr = torch.corrcoef(matrix.T).abs()
        adjacent = corr[:41, :41].diagonal(1).mean().item()
        print(label, "adjacent", adjacent, "absolute correlation of last corresponding columns", corr[40, 81].item())
        left = .084 + i * .431
        ax = fig.add_axes([left, .18, .302, .56])
        im = ax.imshow(corr.numpy(), vmin=0, vmax=1, cmap=cmap, interpolation="nearest")
        ax.set_title(label, color="#102842", weight="bold", fontsize=13, pad=9)
        ax.axhline(40.5, color="#647d8b", lw=.55)
        ax.axvline(40.5, color="#647d8b", lw=.55)
        ax.set_xticks([20, 61], ["前 41 列", "后 41 列"])
        ax.set_yticks([20, 61], ["前 41 列", "后 41 列"], rotation=90, va="center")
        ax.tick_params(length=0, labelsize=10, pad=6, colors="#36536b")
        for spine in ax.spines.values():
            spine.set_color("#c6d4dd")
        fig.text(left+.151, .074, f"前 41 列相邻列的平均绝对相关系数为 {adjacent:.3f}", ha="center",
                 fontsize=10.4, weight="bold", color="#126b65")
    cax = fig.add_axes([.878, .18, .015, .56])
    fig.colorbar(im, cax=cax)
    cax.tick_params(labelsize=10, colors="#36536b", length=3)
    fig.text(.045, .016, "白化前，前 41 列为包络，后 41 列为包络平方。白化后，各列是原始 82 列的线性组合。", fontsize=9, color="#486579")
    fig.savefig(Path("docs") / "kfc_whitening.png", dpi=128)
    plt.close(fig)


if __name__ == "__main__":
    main()
