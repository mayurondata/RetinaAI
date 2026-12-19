"""RetinaAI preprocessing and inference engine."""

import albumentations as A
import cv2
import numpy as np
import time
import torch

CROP_SIZE = 700
IMAGE_SIZE = 512
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
THRESHOLD = 0.5
CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILE_GRID = (8, 8)
CDR_THRESHOLD = 0.69


normalize_transform = A.Compose([
    A.Normalize(
        mean=MEAN,
        std=STD,
        max_pixel_value=255.0
    )
])


def get_onh_center(img_bgr):

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    h, w = gray.shape

    # Restrict search to central 70% of image
    search_mask = np.zeros_like(gray)

    mx = int(w * 0.15)
    my = int(h * 0.15)

    search_mask[my:h-my, mx:w-mx] = 255

    masked_gray = cv2.bitwise_and(gray, search_mask)

    valid_pixels = masked_gray[masked_gray > 0]

    if valid_pixels.size == 0:
        raise ValueError("No valid pixels for ONH detection.")

    # Adaptive brightness threshold
    threshold = np.percentile(valid_pixels, 99)

    _, binary = cv2.threshold(
        masked_gray,
        threshold,
        255,
        cv2.THRESH_BINARY
    )

    # Morphological noise removal
    kernel = np.ones((15, 15), np.uint8)

    clean = cv2.morphologyEx(
        binary,
        cv2.MORPH_OPEN,
        kernel
    )

    contours, _ = cv2.findContours(
        clean,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    best_score = -1
    best_center = None

    for contour in contours:

        area = cv2.contourArea(contour)

        if area < 100:
            continue

        perimeter = cv2.arcLength(contour, True)

        circularity = (
            4 * np.pi * area /
            (perimeter**2 + 1e-6)
        )

        moments = cv2.moments(contour)

        if moments["m00"] == 0:
            continue

        cx = int(moments["m10"] / moments["m00"])
        cy = int(moments["m01"] / moments["m00"])

        distance = np.hypot(cx - w/2, cy - h/2)
        max_distance = np.hypot(w/2, h/2)

        center_weight = 1 - distance / max_distance

        score = area * circularity * center_weight

        if score > best_score:

            best_score = score
            best_center = (cx, cy)

    # Brightest pixel fallback
    if best_center is None:

        _, _, _, best_center = cv2.minMaxLoc(
            masked_gray
        )

    return best_center


def apply_clahe(img_bgr):

    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)

    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    l = clahe.apply(l)

    enhanced = cv2.merge((l, a, b))

    return cv2.cvtColor(
        enhanced,
        cv2.COLOR_LAB2BGR
    )


def crop_and_pad(image, cx, cy, size=700):

    h, w = image.shape[:2]

    half = size // 2

    # Intended crop coordinates
    x1 = cx - half
    y1 = cy - half

    x2 = x1 + size
    y2 = y1 + size

    # Valid image coordinates
    sx1 = max(0, x1)
    sy1 = max(0, y1)

    sx2 = min(w, x2)
    sy2 = min(h, y2)

    crop = image[sy1:sy2, sx1:sx2]

    # Preserve the intended crop geometry
    crop = cv2.copyMakeBorder(
        crop,
        sy1 - y1,
        y2 - sy2,
        sx1 - x1,
        x2 - sx2,
        cv2.BORDER_CONSTANT,
        value=0
    )

    assert crop.shape[:2] == (size, size)

    return crop, x1, y1


def preprocess_image(img_bgr):

    cx, cy = get_onh_center(img_bgr)

    roi, x1, y1 = crop_and_pad(
        img_bgr,
        cx,
        cy,
        CROP_SIZE
    )

    enhanced = apply_clahe(roi)

    processed = cv2.resize(
        enhanced,
        (IMAGE_SIZE, IMAGE_SIZE),
        interpolation=cv2.INTER_AREA
    )

    metadata = {
        "center_x": cx,
        "center_y": cy,
        "crop_x1": x1,
        "crop_y1": y1,
        "crop_size": CROP_SIZE,
        "output_size": IMAGE_SIZE,
        "original_height": img_bgr.shape[0],
        "original_width": img_bgr.shape[1]
    }

    return processed, metadata


def largest_connected_component(mask):

    mask = (mask > 0).astype(np.uint8)

    num_labels, labels, stats, centroids = (
        cv2.connectedComponentsWithStats(
            mask,
            connectivity=8
        )
    )

    # No foreground component
    if num_labels <= 1:
        return mask

    # Ignore label 0, which represents background
    largest_label = 1 + np.argmax(
        stats[1:, cv2.CC_STAT_AREA]
    )

    largest_mask = (
        labels == largest_label
    ).astype(np.uint8)

    return largest_mask


def postprocess_masks(od_mask, oc_mask):

    # Remove disconnected noise
    od_clean = largest_connected_component(
        od_mask
    )

    oc_clean = largest_connected_component(
        oc_mask
    )

    # Enforce anatomical containment
    oc_clean = oc_clean & od_clean

    # Intersection may create disconnected regions
    oc_clean = largest_connected_component(
        oc_clean
    )

    return od_clean, oc_clean


def calculate_cdr(od_mask, oc_mask):

    od = (np.asarray(od_mask) > 0)
    oc = (np.asarray(oc_mask) > 0)

    # Handle invalid segmentation masks
    if not od.any() or not oc.any():

        return {
            "vertical_cdr": np.nan,
            "horizontal_cdr": np.nan,
            "area_ratio": np.nan
        }

    # Obtain foreground pixel coordinates
    od_y, od_x = np.where(od)
    oc_y, oc_x = np.where(oc)

    # Vertical diameters
    od_height = od_y.max() - od_y.min() + 1
    oc_height = oc_y.max() - oc_y.min() + 1

    # Horizontal diameters
    od_width = od_x.max() - od_x.min() + 1
    oc_width = oc_x.max() - oc_x.min() + 1

    # Segmentation areas
    od_area = np.count_nonzero(od)
    oc_area = np.count_nonzero(oc)

    return {
        "vertical_cdr": float(oc_height / od_height),
        "horizontal_cdr": float(oc_width / od_width),
        "area_ratio": float(oc_area / od_area)
    }


def touches_boundary(mask):

    return bool(
        mask[0, :].any()
        or mask[-1, :].any()
        or mask[:, 0].any()
        or mask[:, -1].any()
    )


def restore_original_mask(mask, metadata):

    mask = (np.asarray(mask) > 0).astype(np.uint8)

    crop_size = int(metadata["crop_size"])

    x1 = int(metadata["crop_x1"])
    y1 = int(metadata["crop_y1"])

    h = int(metadata["original_height"])
    w = int(metadata["original_width"])

    # Reverse 512 x 512 resizing
    resized_mask = cv2.resize(
        mask,
        (crop_size, crop_size),
        interpolation=cv2.INTER_NEAREST
    )

    # Intended crop extent
    x2 = x1 + crop_size
    y2 = y1 + crop_size

    # Valid coordinates within the original image
    sx1 = max(0, x1)
    sy1 = max(0, y1)

    sx2 = min(w, x2)
    sy2 = min(h, y2)

    restored = np.zeros((h, w), dtype=np.uint8)

    if sx2 <= sx1 or sy2 <= sy1:
        return restored

    # Remove padded regions before restoring
    restored[sy1:sy2, sx1:sx2] = resized_mask[
        sy1-y1:sy2-y1,
        sx1-x1:sx2-x1
    ]

    return restored


@torch.inference_mode()
def predict_full_image(image_bgr, inference_model):

    # 1. Automatic ONH localization and preprocessing
    processed_image, metadata = preprocess_image(
        image_bgr
    )

    # 2. BGR to RGB
    image_rgb = cv2.cvtColor(
        processed_image,
        cv2.COLOR_BGR2RGB
    )

    # 3. Apply training normalization
    normalized = normalize_transform(
        image=image_rgb
    )["image"]

    # 4. Convert to tensor
    tensor = torch.from_numpy(
        np.ascontiguousarray(
            normalized.transpose(2, 0, 1)
        )
    ).float().unsqueeze(0)

    device = next(
        inference_model.parameters()
    ).device

    tensor = tensor.to(device)

    # 5. Forward propagation
    logits = inference_model(tensor)

    assert logits.shape == (
        1, 2, IMAGE_SIZE, IMAGE_SIZE
    )

    if not torch.isfinite(logits).all():
        raise RuntimeError("Non-finite model output.")

    probabilities = torch.sigmoid(
        logits.float()
    )[0].cpu().numpy()

    # 6. Threshold probabilities
    raw_od = (
        probabilities[0] >= THRESHOLD
    ).astype(np.uint8)

    raw_oc = (
        probabilities[1] >= THRESHOLD
    ).astype(np.uint8)

    # 7. Anatomical postprocessing
    clean_od, clean_oc = postprocess_masks(
        raw_od, raw_oc
    )

    # Check for potentially incomplete predictions
    boundary_touch = (
        touches_boundary(clean_od)
        or touches_boundary(clean_oc)
    )

    # 8. Restore original image coordinates
    original_od = restore_original_mask(
        clean_od, metadata
    )

    original_oc = restore_original_mask(
        clean_oc, metadata
    )

    # 9. Validate segmentation
    empty_prediction = (
        not original_od.any()
        or not original_oc.any()
    )

    valid_cdr = (
        not empty_prediction
        and not boundary_touch
    )

    # 10. Calculate morphological measurements
    if valid_cdr:

        measurements = calculate_cdr(
            original_od, original_oc
        )

    else:

        measurements = {
            "vertical_cdr": np.nan,
            "horizontal_cdr": np.nan,
            "area_ratio": np.nan
        }

    return {

        "processed_image": processed_image,

        "metadata": metadata,

        "roi_od": clean_od,
        "roi_oc": clean_oc,

        "original_od": original_od,
        "original_oc": original_oc,

        "measurements": measurements,

        "boundary_touch": boundary_touch,

        "empty_prediction": empty_prediction,

        "valid_cdr": valid_cdr
    }


class RetinaAnalyzer:

    def __init__(
        self,
        model,
        cdr_threshold=0.69,
        model_name="MobileNetV2 U-Net"
    ):

        self.model = model
        self.model.eval()

        self.device = next(
            self.model.parameters()
        ).device

        self.cdr_threshold = cdr_threshold
        self.model_name = model_name

    # Basic input validation

    @staticmethod
    def validate_image(image):

        if image is None:
            raise ValueError(
                "Image could not be loaded."
            )

        if not isinstance(image, np.ndarray):
            raise ValueError(
                "Input must be a NumPy array."
            )

        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(
                "Expected a three-channel color image."
            )

        if image.dtype != np.uint8:
            raise ValueError(
                "Expected an 8-bit image."
            )

        height, width = image.shape[:2]

        if height < 256 or width < 256:
            raise ValueError(
                "Image resolution is too low."
            )

        if np.std(image) < 2:
            raise ValueError(
                "Image appears blank or nearly uniform."
            )

        return True

    # Generate segmentation contour overlay

    @staticmethod
    def create_overlay(image, od_mask, oc_mask):

        overlay = image.copy()

        thickness = max(
            2, round(min(image.shape[:2]) / 500)
        )

        # OpenCV uses BGR color ordering
        contours_config = [

            (od_mask, (0, 255, 0)),  # Green OD

            (oc_mask, (0, 0, 255))   # Red OC
        ]

        for mask, color in contours_config:

            mask = (
                np.asarray(mask) > 0
            ).astype(np.uint8)

            contours, _ = cv2.findContours(
                mask,
                cv2.RETR_EXTERNAL,
                cv2.CHAIN_APPROX_SIMPLE
            )

            cv2.drawContours(
                overlay,
                contours,
                -1,
                color,
                thickness
            )

        return overlay

    # Complete inference pipeline

    @torch.inference_mode()
    def predict(self, image):

        self.validate_image(image)

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

        start_time = time.perf_counter()

        # Reuse our independently tested inference function
        result = predict_full_image(
            image,
            self.model
        )

        od_mask = result["original_od"]
        oc_mask = result["original_oc"]

        # Anatomical measurements
        measurements = result["measurements"]

        vertical_cdr = measurements["vertical_cdr"]
        horizontal_cdr = measurements["horizontal_cdr"]
        area_ratio = measurements["area_ratio"]

        # Full-resolution visualization
        overlay = self.create_overlay(
            image,
            od_mask,
            oc_mask
        )

        valid_prediction = (
            result["valid_cdr"]
            and np.isfinite(vertical_cdr)
            and np.isfinite(horizontal_cdr)
            and np.isfinite(area_ratio)
        )

        warnings = []

        if result["empty_prediction"]:
            warnings.append(
                "Empty segmentation mask."
            )

        if result["boundary_touch"]:
            warnings.append(
                "Segmentation touches ROI boundary."
            )

        if not valid_prediction:
            warnings.append(
                "Reliable CDR measurement unavailable."
            )

        # Experimental indicator, not a diagnosis
        if valid_prediction and self.cdr_threshold is not None:

            threshold_exceeded = bool(
                vertical_cdr >= self.cdr_threshold
            )

        else:

            threshold_exceeded = None

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

        elapsed_ms = (
            time.perf_counter() - start_time
        ) * 1000

        return {

            "status": (
                "success"
                if valid_prediction
                else "needs_review"
            ),

            "model": self.model_name,

            "vertical_cdr": (
                float(vertical_cdr)
                if valid_prediction else None
            ),

            "horizontal_cdr": (
                float(horizontal_cdr)
                if valid_prediction else None
            ),

            "area_ratio": (
                float(area_ratio)
                if valid_prediction else None
            ),

            "cdr_threshold": self.cdr_threshold,

            "threshold_exceeded": threshold_exceeded,

            "original_image": image,

            "processed_image": result["processed_image"],

            "od_mask": od_mask,

            "oc_mask": oc_mask,

            "roi_od": result["roi_od"],

            "roi_oc": result["roi_oc"],

            "overlay": overlay,

            "metadata": result["metadata"],

            "warnings": warnings,

            "processing_time_ms": elapsed_ms,

            "research_only": True
        }
