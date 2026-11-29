from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from PIL import Image

from src.preprocessing import load_image, downsample
from src.interpolation import upscale_bilinear, upscale_bicubic
from src.inference import load_model, upscale_srgan
from src.metrics import calculate_metrics


def add_noise(image, sigma):
    if sigma == 0:
        return image

    pixels = np.array(image, dtype=np.float32)
    noise = rng.normal(0, sigma, pixels.shape)

    noisy = np.clip(pixels + noise, 0, 255)

    return Image.fromarray(noisy.round().astype(np.uint8))


rng = np.random.default_rng(42)

model = load_model()

methods = {
    "Bilinear": upscale_bilinear,
    "Bicubic": upscale_bicubic,
    "SRGAN": lambda image: upscale_srgan(image, model)
}

noise_levels = [0, 5, 15, 25]

results = []

# GPU warm-up
upscale_srgan(Image.new("RGB", (128, 128)), model)

for path in sorted(Path("data/test").glob("*.png")):
    hr = load_image(path)
    lr = downsample(hr)

    for sigma in noise_levels:
        noisy_lr = add_noise(lr, sigma)

        for name, method in methods.items():
            start = perf_counter()

            restored = method(noisy_lr)

            elapsed = perf_counter() - start

            metrics = calculate_metrics(hr, restored)

            results.append({
                "Image": path.name,
                "Method": name,
                "Noise": sigma,
                "MSE": metrics["MSE"],
                "PSNR": metrics["PSNR"],
                "SSIM": metrics["SSIM"],
                "Time": elapsed
            })

    print(f"Evaluated: {path.name}")

df = pd.DataFrame(results)

df.to_csv("results/metrics.csv", index=False)

summary = df.groupby(["Noise", "Method"])[
    ["MSE", "PSNR", "SSIM", "Time"]
].mean()

summary.to_csv("results/summary.csv")

print("\nAverage results:")
print(summary.round(4))
