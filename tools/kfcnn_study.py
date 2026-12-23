"""Run from the project root with python -m tools.kfcnn_study."""

import argparse
import csv
import logging
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from Model.KFC_NN import AKFCNN, KFC_NN
from Model.KFCNN_VP import KFCNNVP, ridge
from Model.PNTDNN_KFC import PNTDNN_KFC
from function import Function_Calculate as cal, Function_Lib as fun


SIGNAL = "OFDM_array_100M_16384QAM"
START = 80  # Identical test samples for every model, with complete past inputs.
ALPHA = 1e-5
CONFIGS = {
    "vp40": dict(M=40),
    "vp80": dict(M=80),
    "vp80_amp": dict(M=80, power=False),
    "vp40_k5": dict(M=40, M2=10, K=5, amp_hidden=(12, 8), phase_hidden=12),
}


def baselines():
    yield "KFCNN", "202612212053", KFC_NN(
        [41, 12, 8, 105], [82, 16, 210], 5, 40, 20, "Tanh")
    yield "AKFCNN", "202612222132", AKFCNN(
        [6, 8, 8, 30], [12, 12, 60], 5, 40, 5, "Tanh")
    yield "PNTDNNKFC", "202612211817", PNTDNN_KFC(
        [204, 32, 32, 24], M=40, K=3, activation="Tanh")


@torch.no_grad()
def evaluate(model, data, *, refit):
    x_train, y_train, x, y, fs, bw = data
    device = next(model.parameters()).device

    def basis(signal, start):
        z = torch.as_tensor(signal, device=device, dtype=torch.complex128)
        return model.get_basis(z.unfold(0, model.M + 1, 1)[start - model.M:].contiguous())

    if refit:
        target = torch.as_tensor(y_train[model.M:], device=device, dtype=torch.complex128)
        coef = ridge(basis(x_train, model.M), target, ALPHA)
    else:
        coef = model.coef
    pred = (basis(x, START) @ coef).cpu().numpy()
    target = y[START:]
    logger = logging.getLogger(__name__)
    ref = cal.acpr(target, fs, bw, 0.98 * bw, logger)
    acpr = cal.acpr(pred, fs, bw, 0.98 * bw, logger)
    # Count deployed real scalars. Replace the training head with complex c.
    params = sum(p.numel() for p in model.parameters()) - model.linear.weight.numel() + 2 * len(coef)
    return dict(params=params, coefficients=len(coef), samples=len(pred),
                nmse_db=cal.nmse(target, pred),
                raw_db=10 * np.log10(np.sum(abs(pred - target)**2) / np.sum(abs(target)**2)),
                acpr_l_dbc=acpr[0], acpr_u_dbc=acpr[1],
                abs_err_l_db=abs(acpr[0] - ref[0]), abs_err_u_db=abs(acpr[1] - ref[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--epochs", "--steps", type=int, default=1000)
    parser.add_argument("--lr", type=float, default=0.001, help="full-batch Adam learning rate")
    parser.add_argument("--configs", choices=CONFIGS, nargs="+", default=["vp40", "vp80", "vp80_amp"])
    parser.add_argument("--refine-only", action="store_true",
                        help="fine-tune the original 105-kernel checkpoint without changing its architecture")
    args = parser.parse_args()
    para = [args.lr, args.epochs]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    data = fun.get_data(SIGNAL, state=0)
    out = Path("results/modeling/kfcnn_vp") / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    print(device, SIGNAL, out, "para", para, flush=True)
    with (out / "metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = None

        def record(name, model, checkpoint, seed=None, **stats):
            nonlocal writer
            row = dict(model=name, seed=seed, best_step=None, val_db=None, checkpoint=checkpoint)
            row.update(epochs=None, batch_size=None, lr=None)
            if isinstance(model, KFCNNVP):
                row.update(epochs=args.epochs, batch_size=int(len(data[0]) * 0.8) - model.M, lr=args.lr)
            row.update(stats)
            row.update(evaluate(model, data, refit=not isinstance(model, KFCNNVP)))
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=row.keys())
                writer.writeheader()
            writer.writerow(row)
            stream.flush()
            print(name, seed, f"NMSE {row['nmse_db']:.4f} dB", stats, flush=True)

        original = None
        for name, stamp, model in baselines():
            path = next(Path("results/modeling/save").glob(f"{name}_*_{stamp}.pt"), None)
            if path is None:
                print(f"Skipping missing {name} checkpoint {stamp}")
                continue
            model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
            record(name, model.to(device).eval(), path)
            if name == "KFCNN":
                original = model

        if args.refine_only:
            if original is None:
                raise FileNotFoundError("The original KFCNN checkpoint is required for refinement")
            config = dict(M=40, M2=20, K=5, amp_hidden=(12, 8), phase_hidden=16,
                          linear_memory=False, power=False)
            model = KFCNNVP(**config, alpha=ALPHA).to(device)
            model.DVR_layers.load_state_dict(original.DVR_layers.state_dict())
            model.phase_layers.load_state_dict(original.phase_layers.state_dict())
            path = out / "refine40.pt"
            stats = model.model_train(*data[:2], path, para=para, signal=SIGNAL, whiten=False)
            record("refine40", model, path, **stats)
            return

        for seed in args.seeds:
            for name in args.configs:
                torch.manual_seed(seed)
                config = CONFIGS[name]
                model = KFCNNVP(**config, alpha=ALPHA).to(device)
                path = out / f"{name}_seed{seed}.pt"
                stats = model.model_train(*data[:2], path, para=para, signal=SIGNAL, seed=seed)
                record(name, model, path, seed, **stats)


if __name__ == "__main__":
    main()
