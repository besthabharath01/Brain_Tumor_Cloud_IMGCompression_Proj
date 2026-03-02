import os
from PIL import Image

def compress_image(input_path, output_path):
    """
    Compress image using lossless PNG optimization.
    Returns original size, compressed size, reduction percentage.
    """

    original_size = os.path.getsize(input_path) / 1024  # KB

    img = Image.open(input_path)
    img.save(output_path, format="PNG", optimize=True)

    compressed_size = os.path.getsize(output_path) / 1024  # KB

    reduction = ((original_size - compressed_size) / original_size) * 100

    return round(original_size, 2), round(compressed_size, 2), round(reduction, 2)