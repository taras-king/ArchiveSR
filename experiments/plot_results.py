from argparse import ArgumentParser
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


parser = ArgumentParser(description="Побудувати графіки за summary.csv.")
parser.add_argument(
    "output", nargs="?", type=Path, default=Path("results"),
    help="Каталог із CSV-файлами (типово results).",
)
output = parser.parse_args().output

df = pd.read_csv(output / "summary.csv").sort_values("Noise")
folder = output / "charts"
folder.mkdir(parents=True, exist_ok=True)

metrics = {
    "MSE": "MSE",
    "PSNR": "PSNR (dB)",
    "SSIM": "SSIM",
    "Time": "Processing time (s)",
}
methods = ["Bilinear", "Bicubic", "SRGAN"]
noise_levels = sorted(df["Noise"].unique())

for metric, label in metrics.items():
    plt.figure(figsize=(8, 5))

    for method in methods:
        data = df[df["Method"] == method]
        plt.plot(data["Noise"], data[metric], marker="o", label=method)

    plt.xlabel("Noise level (sigma)")
    plt.ylabel(label)
    plt.title(f"{label} vs noise level")
    plt.xticks(noise_levels)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()

    filename = f"{metric.lower()}.png"
    plt.savefig(folder / filename, dpi=300)
    plt.close()
    print(f"Created: {filename}")
