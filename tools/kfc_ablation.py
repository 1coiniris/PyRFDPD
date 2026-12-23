"""对照幅相乘积、输入白化及包络功率增强。只使用离线正向建模数据。"""

import argparse
import csv
from datetime import datetime
from pathlib import Path

import torch

from Model.KFCNN_VP import KFCNNVP
from function import Function_Calculate as cal, Function_Lib as fun


class AdditiveControl(KFCNNVP):
    """保持两路网络、相位恢复与复系数数量一致，用相加替换逐元素相乘。"""

    def get_basis(self, x_window):
        amplitude, phase, r = self.get_factors(x_window)
        return (amplitude + phase) * torch.conj(r).reshape(-1, 1)


def run(seed, power, whiten, product, data, device, epochs):
    x_train, y_train, x, y, *_ = data
    torch.manual_seed(seed)
    network = KFCNNVP if product else AdditiveControl
    model = network(M=40, M2=10, K=5, amp_hidden=(12, 8), phase_hidden=12,
                    power=power, linear_memory=False, activation='Tanh').to(device)
    stats = model.model_train(x_train, y_train, None, para=[0.001, epochs], whiten=whiten)
    pred = model.predict(x, start=80)
    return dict(seed=seed, fusion='product' if product else 'sum', power=power, whiten=whiten,
                epochs=epochs, trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
                coefficients=len(model.coef), **stats, samples=len(pred),
                test_nmse_db=cal.nmse(y[80:], pred))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds', type=int, nargs='+', default=[0])
    parser.add_argument('--epochs', type=int, default=1000)
    args = parser.parse_args()
    torch.set_num_threads(4)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    data = fun.get_data('OFDM_array_100M_16384QAM', state=0)
    out = Path('results/modeling/kfcnn_vp') / datetime.now().strftime('ablation_%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True)
    print(out, device, flush=True)
    with (out / 'metrics.csv').open('w', newline='', encoding='utf-8') as file:
        writer = None
        for seed in args.seeds:
            for power, whiten in [(True, True), (False, False), (False, True), (True, False)]:
                for product in (True, False):
                    row = run(seed, power, whiten, product, data, device, args.epochs)
                    if writer is None:
                        writer = csv.DictWriter(file, fieldnames=row.keys())
                        writer.writeheader()
                    writer.writerow(row)
                    file.flush()
                    print(row, flush=True)


if __name__ == '__main__':
    main()
