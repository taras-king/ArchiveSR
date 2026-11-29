import torch.nn as nn
from collections import OrderedDict


def block(*layers):
    return nn.Sequential(
        OrderedDict([("body", nn.Sequential(*layers))])
    )


class Generator(nn.Module):
    def __init__(self):
        super().__init__()

        activation = nn.PReLU()

        # Initial convolution
        self.conv01 = block(
            nn.Conv2d(3, 64, 9, padding=4),
            activation
        )

        # 16 residual blocks
        self.body = nn.Sequential(*[
            block(
                block(
                    nn.Conv2d(64, 64, 3, padding=1),
                    nn.BatchNorm2d(64),
                    activation
                ),
                block(
                    nn.Conv2d(64, 64, 3, padding=1),
                    nn.BatchNorm2d(64)
                )
            )
            for _ in range(16)
        ])

        self.conv02 = block(
            nn.Conv2d(64, 64, 3, padding=1),
            nn.BatchNorm2d(64)
        )

        # Upscaling x4
        self.tail = nn.Sequential(*[
            block(
                block(nn.Conv2d(64, 256, 3, padding=1)),
                nn.PixelShuffle(2),
                activation
            )
            for _ in range(2)
        ])

        # Output image
        self.last_conv = block(
            nn.Conv2d(64, 3, 3, padding=1),
            nn.Tanh()
        )

    def forward(self, x):
        features = self.conv01(x)
        x = features

        for residual in self.body:
            x = x + residual(x)

        x = features + self.conv02(x)
        x = self.tail(x)

        return self.last_conv(x)
