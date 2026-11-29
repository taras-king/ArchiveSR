from PIL import Image


def upscale_bilinear(image, scale=4):
    width, height = image.size

    return image.resize(
        (width * scale, height * scale),
        Image.Resampling.BILINEAR
    )

def upscale_bicubic(image, scale=4):
    width, height = image.size

    return image.resize(
        (width * scale, height * scale),
        Image.Resampling.BICUBIC
    )
