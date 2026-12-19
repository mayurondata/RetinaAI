
from io import BytesIO

import cv2
import numpy as np

from PIL import Image, ImageOps


MAX_FILE_BYTES = 15 * 1024 * 1024
MAX_PIXELS = 16_000_000
MIN_DIMENSION = 256


def decode_image(data):

    if not data:
        raise ValueError("Empty image file.")

    if len(data) > MAX_FILE_BYTES:
        raise ValueError("Image exceeds the 15 MiB limit.")

    try:

        with Image.open(BytesIO(data)) as image:

            if image.format not in {"JPEG", "PNG"}:
                raise ValueError(
                    "Only JPEG and PNG images are supported."
                )

            width, height = image.size

            if width * height > MAX_PIXELS:
                raise ValueError("Image dimensions are too large.")

            if min(width, height) < MIN_DIMENSION:
                raise ValueError("Image resolution is too low.")

            if getattr(image, "n_frames", 1) != 1:
                raise ValueError("Animated images are unsupported.")

            if image.mode != "RGB":
                raise ValueError("An RGB color image is required.")

            image = ImageOps.exif_transpose(image)

            rgb = np.array(image)

    except ValueError:
        raise

    except Exception as error:
        raise ValueError(
            "Unable to decode the image."
        ) from error

    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    if gray.std() < 2:
        raise ValueError(
            "Image appears blank or nearly uniform."
        )

    return bgr
