import torch.nn as nn


def block(*layers):
    container = nn.Sequential()
    container.add_module("body", nn.Sequential(*layers))
    return container


def build_generator():
    model = nn.ModuleDict()
    activation = nn.PReLU()

    # Initial convolution
    model["conv01"] = block(nn.Conv2d(3, 64, 9, padding=4), activation)

    # 16 residual blocks
    model["body"] = nn.Sequential()

    for _ in range(16):
        model["body"].append(block(block(nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), activation), block(nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64))))

    model["conv02"] = block(nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64))

    # Upscaling x4
    model["tail"] = nn.Sequential()

    for _ in range(2):
        model["tail"].append(block(block(nn.Conv2d(64, 256, 3, padding=1)), nn.PixelShuffle(2), activation))

    # Output image
    model["last_conv"] = block(nn.Conv2d(64, 3, 3, padding=1), nn.Tanh())

    return model


def forward(model, x):
    features = model["conv01"](x)
    x = features

    for residual in model["body"]:
        x = x + residual(x)

    x = features + model["conv02"](x)
    x = model["tail"](x)

    return model["last_conv"](x)
