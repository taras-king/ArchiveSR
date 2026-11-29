
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path


df = pd.read_csv("results/summary.csv")

folder = Path("results/charts")
folder.mkdir(parents=True, exist_ok=True)

metrics = {
    "MSE": "MSE",
    "PSNR": "PSNR (dB)",
    "SSIM": "SSIM",
    "Time": "Processing time (s)"
}

methods = ["Bilinear", "Bicubic", "SRGAN"]

for metric, label in metrics.items():
    plt.figure(figsize=(8, 5))

    for method in methods:
        data = df[df["Method"] == method]
        data = data.sort_values("Noise")

        plt.plot(
            data["Noise"],
            data[metric],
            marker="o",
            label=method
        )

    plt.xlabel("Noise level (sigma)")
    plt.ylabel(label)
    plt.title(f"{label} vs noise level")

    plt.xticks([0, 5, 15, 25])
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        folder / f"{metric.lower()}.png",
        dpi=300
    )

    plt.close()

    print(f"Created: {metric.lower()}.png")
