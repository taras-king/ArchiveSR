import numpy as np

from skimage.metrics import (
    mean_squared_error,
    peak_signal_noise_ratio,
    structural_similarity
)


def calculate_metrics(original, restored):
    original = np.array(original)
    restored = np.array(restored)

    mse = mean_squared_error(original, restored)

    psnr = peak_signal_noise_ratio(
        original, restored, data_range=255
    )

    ssim = structural_similarity(
        original, restored,
        data_range=255,
        channel_axis=2
    )

    return {
        "MSE": mse,
        "PSNR": psnr,
        "SSIM": ssim
    }
