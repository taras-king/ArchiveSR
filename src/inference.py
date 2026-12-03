import torch
import numpy as np
from PIL import Image

from src.model import build_generator, forward


def load_model():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = build_generator()

    weights = torch.load("weights/SRGAN.pt", map_location="cpu", weights_only=True)

    model.load_state_dict(weights)
    model.to(device)
    model.eval()

    return model


def upscale_srgan(image, model):
    device = next(model.parameters()).device

    # Prepare input image
    pixels = np.array(image, dtype=np.float32)
    pixels = pixels / 127.5 - 1

    tensor = torch.from_numpy(pixels)
    tensor = tensor.permute(2, 0, 1)
    tensor = tensor.unsqueeze(0).to(device)

    # Run neural network
    with torch.inference_mode():
        output = forward(model, tensor)

    # Convert tensor to image
    output = output.squeeze(0)
    output = output.permute(1, 2, 0)
    output = output.cpu().numpy()

    output = (output + 1) * 127.5
    output = np.clip(output.round(), 0, 255)
    output = output.astype(np.uint8)

    return Image.fromarray(output)
