from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from PIL import Image

from src.inference import load_model, upscale_srgan
from src.interpolation import upscale_bicubic, upscale_bilinear
from src.metrics import calculate_metrics
from src.preprocessing import downsample, load_image


def add_noise(image, sigma, rng):
    if sigma == 0:
        return image

    pixels = np.asarray(image, dtype=np.float32)
    noise = rng.normal(0, sigma, pixels.shape)
    noisy = np.clip(pixels + noise, 0, 255)
    return Image.fromarray(noisy.round().astype(np.uint8))


parser = ArgumentParser(description="Оцінити три методи масштабування.")
parser.add_argument(
    "output", nargs="?", type=Path, default=Path("results"),
    help="Каталог для нових CSV-файлів (типово results).",
)
output = parser.parse_args().output

test_images = sorted(Path("data/test").glob("*.png"))
if not test_images:
    raise SystemExit("У data/test немає PNG. Спочатку підготуйте датасет.")

metrics_path = output / "metrics.csv"
summary_path = output / "summary.csv"
if metrics_path.exists() or summary_path.exists():
    raise SystemExit(f"У {output} уже є результати. Вкажіть інший каталог.")

rng = np.random.default_rng(42)
model = load_model()
methods = {
    "Bilinear": upscale_bilinear,
    "Bicubic": upscale_bicubic,
    "SRGAN": lambda image: upscale_srgan(image, model),
}
results = []

# Прогрів SRGAN перед вимірюванням часу.
upscale_srgan(Image.new("RGB", (128, 128)), model)

for path in test_images:
    hr = load_image(path)
    lr = downsample(hr)

    for sigma in (0, 5, 15, 25):
        noisy_lr = add_noise(lr, sigma, rng)
        for name, upscale in methods.items():
            start = perf_counter()
            restored = upscale(noisy_lr)
            elapsed = perf_counter() - start

            results.append({
                "Image": path.name,
                "Method": name,
                "Noise": sigma,
                **calculate_metrics(hr, restored),
                "Time": elapsed,
            })

    print(f"Evaluated: {path.name}")

df = pd.DataFrame(results)
summary = df.groupby(["Noise", "Method"])[["MSE", "PSNR", "SSIM", "Time"]].mean()

output.mkdir(parents=True, exist_ok=True)
df.to_csv(metrics_path, index=False, mode="x")
summary.to_csv(summary_path, mode="x")

print("\nAverage results:")
print(summary.round(4))
