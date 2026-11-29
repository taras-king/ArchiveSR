from PIL import Image, ImageOps


def load_image(file):
    with Image.open(file) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def downsample(image, scale=4):
    width, height = image.size

    return image.resize(
        (width // scale, height // scale),
        Image.Resampling.BICUBIC
    )
