"""Weeks 1-3 Lab: Image Pixels, Filters, and Edges.

Run from the repository root:
    python3 weeks01-03_image_lab.py
"""

import os

import matplotlib

matplotlib.use("Agg")  # headless backend: no GUI window is ever opened
import matplotlib.pyplot as plt  # noqa: E402
import cv2  # noqa: E402
import numpy as np  # noqa: E402


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def _load_bgr(image_path: str) -> np.ndarray:
    """Load an image with OpenCV (BGR channel order). Raise if it fails."""
    img = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")
    return img


def _to_gray(bgr: np.ndarray) -> np.ndarray:
    """Convert a BGR uint8 image to grayscale uint8."""
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)


def _save_montage(panels, output_path: str, cols: int, suptitle: str) -> None:
    """Save labeled panels [(title, image, is_gray), ...] as one PNG."""
    rows = int(np.ceil(len(panels) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4.2 * rows))
    axes = np.atleast_1d(axes).ravel()
    for ax, (title, img, is_gray) in zip(axes, panels):
        if is_gray:
            ax.imshow(img, cmap="gray", vmin=0, vmax=255)
        else:
            ax.imshow(img)
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    for ax in axes[len(panels):]:
        ax.axis("off")
    fig.suptitle(suptitle, fontsize=13)
    fig.tight_layout()
    fig.savefig(output_path, dpi=120)
    plt.close(fig)


# --------------------------------------------------------------------------
# Task 1 - Image data
# --------------------------------------------------------------------------
def inspect_image(image_path: str) -> dict:
    """Load the image and return its measured image-data properties."""
    img = _load_bgr(image_path)
    height, width = img.shape[:2]
    channels = img.shape[2] if img.ndim == 3 else 1
    pixel_count = int(width * height)
    # 8 bits per channel = 1 byte per channel value
    estimated_bytes = int(pixel_count * channels)
    return {
        "width": int(width),
        "height": int(height),
        "channels": int(channels),
        "shape": [int(s) for s in img.shape],
        "pixel_count": pixel_count,
        "estimated_bytes": estimated_bytes,
        # cv2.imread returns channels in Blue, Green, Red order
        "color_order": "BGR",
    }


# --------------------------------------------------------------------------
# Task 2 - Color and resolution
# --------------------------------------------------------------------------
def create_pixel_views(image_path: str, output_dir: str) -> dict:
    """Create the labeled channel, grayscale, and downsampled views."""
    os.makedirs(output_dir, exist_ok=True)
    bgr = _load_bgr(image_path)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    height, width = bgr.shape[:2]

    blue, green, red = cv2.split(bgr)
    gray = _to_gray(bgr)

    new_w, new_h = max(1, width // 2), max(1, height // 2)
    half = cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
    half_rgb = cv2.cvtColor(half, cv2.COLOR_BGR2RGB)

    panels = [
        (f"Original RGB ({width}x{height})", rgb, False),
        ("Red channel", red, True),
        ("Green channel", green, True),
        ("Blue channel", blue, True),
        ("Grayscale", gray, True),
        (f"Downsampled 50% ({new_w}x{new_h})", half_rgb, False),
    ]
    output_path = os.path.join(output_dir, "pixel_views.png")
    _save_montage(panels, output_path, cols=3, suptitle="Pixel views")

    return {
        "original_size": [int(width), int(height)],
        "downsampled_size": [int(new_w), int(new_h)],
        "output_path": output_path,
    }


# --------------------------------------------------------------------------
# Task 3 - Adjustments
# --------------------------------------------------------------------------
def adjust_brightness(gray: np.ndarray, delta: int) -> np.ndarray:
    """Add delta to every pixel and clip to 0-255."""
    out = gray.astype(np.int16) + int(delta)
    return np.clip(out, 0, 255).astype(np.uint8)


def adjust_contrast(gray: np.ndarray, factor: float) -> np.ndarray:
    """Multiply every pixel by factor and clip to 0-255."""
    out = gray.astype(np.float32) * float(factor)
    return np.clip(out, 0, 255).astype(np.uint8)


def apply_threshold(gray: np.ndarray, threshold: int) -> np.ndarray:
    """Pixels strictly greater than threshold -> 255 (white), else 0."""
    return np.where(gray > threshold, 255, 0).astype(np.uint8)


def create_adjustments(
    image_path: str,
    output_dir: str,
    brightness_delta: int = 40,
    contrast_factor: float = 1.5,
    threshold: int = 127,
) -> dict:
    """Create labeled brightness, contrast, and threshold results."""
    if not (0 <= threshold <= 255):
        raise ValueError("threshold must be in the range 0-255")
    os.makedirs(output_dir, exist_ok=True)

    gray = _to_gray(_load_bgr(image_path))
    bright = adjust_brightness(gray, brightness_delta)
    contrast = adjust_contrast(gray, contrast_factor)
    binary = apply_threshold(gray, threshold)

    panels = [
        ("Grayscale (reference)", gray, True),
        (f"Brighter (+{brightness_delta}, clipped)", bright, True),
        (f"Higher contrast (x{contrast_factor}, clipped)", contrast, True),
        (f"Threshold (> {threshold} = white)", binary, True),
    ]
    output_path = os.path.join(output_dir, "adjustments.png")
    _save_montage(panels, output_path, cols=2, suptitle="Adjustments")

    return {
        "brightness_delta": brightness_delta,
        "contrast_factor": contrast_factor,
        "threshold": threshold,
        "output_path": output_path,
    }


# --------------------------------------------------------------------------
# Task 4 - Blur and edges
# --------------------------------------------------------------------------
def sobel_magnitude(gray: np.ndarray) -> np.ndarray:
    """Sobel gradient magnitude scaled to uint8 (0-255)."""
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    mag = np.sqrt(gx ** 2 + gy ** 2)
    if mag.max() > 0:
        mag = mag / mag.max() * 255.0
    return mag.astype(np.uint8)


def create_blur_and_edges(
    image_path: str,
    output_dir: str,
    kernel_size: int = 5,
) -> dict:
    """Create labeled grayscale, mean-blur, and Sobel-edge results."""
    if not isinstance(kernel_size, int) or kernel_size <= 0 or kernel_size % 2 == 0:
        raise ValueError("kernel_size must be a positive odd integer")
    os.makedirs(output_dir, exist_ok=True)

    gray = _to_gray(_load_bgr(image_path))
    blurred = cv2.blur(gray, (kernel_size, kernel_size))  # mean (box) blur
    edges_original = sobel_magnitude(gray)
    edges_blurred = sobel_magnitude(blurred)

    panels = [
        ("Grayscale", gray, True),
        (f"Mean blur ({kernel_size}x{kernel_size})", blurred, True),
        ("Sobel edges - original grayscale", edges_original, True),
        ("Sobel edges - blurred grayscale", edges_blurred, True),
    ]
    output_path = os.path.join(output_dir, "blur_and_edges.png")
    _save_montage(panels, output_path, cols=2, suptitle="Blur and Sobel edges")

    return {"kernel_size": kernel_size, "output_path": output_path}


# --------------------------------------------------------------------------
# Task 5 - Reproducible run
# --------------------------------------------------------------------------
def run_lab(image_path: str, output_dir: str) -> dict:
    """Run Tasks 1-4 and return their results together."""
    return {
        "task1": inspect_image(image_path),
        "task2": create_pixel_views(image_path, output_dir),
        "task3": create_adjustments(image_path, output_dir),
        "task4": create_blur_and_edges(image_path, output_dir),
    }


def main() -> None:
    """Run the lab using the required repository paths."""
    image_path = os.path.join("images", "original.jpg")
    output_dir = "outputs"
    os.makedirs(output_dir, exist_ok=True)

    results = run_lab(image_path, output_dir)

    t1 = results["task1"]
    print("Task 1 - image data")
    for key in ("width", "height", "channels", "shape", "pixel_count",
                "estimated_bytes", "color_order"):
        print(f"  {key}: {t1[key]}")
    print("Task 2:", results["task2"])
    print("Task 3:", results["task3"])
    print("Task 4:", results["task4"])


if __name__ == "__main__":
    main()
