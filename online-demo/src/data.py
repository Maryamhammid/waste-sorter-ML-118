"""Opens photos. The full project's data.py also downloads and splits the datasets."""
from PIL import Image, ImageOps

BIGGEST = 1024  # pixels on the longest side. The model itself uses 224.


def load_photo(path):
    """Open a photo the right way up, as a normal red-green-blue image."""
    with Image.open(path) as image:
        # Phone photos are huge. Shrink them first, so a small server can cope.
        image.draft("RGB", (BIGGEST, BIGGEST))
        image.thumbnail((BIGGEST, BIGGEST))
        return ImageOps.exif_transpose(image).convert("RGB")
