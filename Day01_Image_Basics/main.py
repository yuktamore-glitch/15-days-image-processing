"""
Day 01 - Image Basics
=====================
Goal: get comfortable with how images are stored and handled in code.

What this script does:
  1. Loads an image (your own, or a generated sample if none is given)
  2. Prints its properties: shape, dtype, size, min/max pixel values
  3. Converts BGR -> RGB and BGR -> Grayscale
  4. Resizes, crops, rotates and flips it
  5. Edits pixels directly with NumPy (draws a box, blanks a region)
  6. Splits the color channels
  7. Saves every result and builds one comparison grid

Usage:
  python Day01_Image_Basics/main.py                  # uses a generated sample image
  python Day01_Image_Basics/main.py path/to/img.jpg  # uses your own image
"""

import sys
from pathlib import Path

import cv2
import numpy as np
import matplotlib

matplotlib.use("Agg")  # save figures to files; no window needed
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"


def make_sample_image(width: int = 640, height: int = 420) -> np.ndarray:
    """Create a colorful test image so the script works without any downloads."""
    # Horizontal blue->red gradient combined with a vertical green gradient
    x = np.linspace(0, 255, width, dtype=np.float32)
    y = np.linspace(0, 255, height, dtype=np.float32)
    xx, yy = np.meshgrid(x, y)
    img = np.dstack([255 - xx, yy, xx]).astype(np.uint8)  # B, G, R

    # Some shapes to make transforms easy to see
    cv2.circle(img, (160, 210), 90, (255, 255, 255), -1)
    cv2.rectangle(img, (330, 90), (560, 330), (0, 0, 0), 6)
    cv2.putText(img, "Day 01", (360, 230), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (255, 255, 255), 4)
    return img


def load_image(argv: list[str]) -> np.ndarray:
    if len(argv) > 1:
        img = cv2.imread(argv[1])  # OpenCV loads as BGR!
        if img is None:
            sys.exit(f"Could not read image: {argv[1]}")
        return img
    sample = make_sample_image()
    cv2.imwrite(str(HERE / "sample.png"), sample)
    return sample


def describe(name: str, img: np.ndarray) -> None:
    h, w = img.shape[:2]
    channels = 1 if img.ndim == 2 else img.shape[2]
    print(f"{name:<12} shape={str(img.shape):<16} {w}x{h}  channels={channels}  "
          f"dtype={img.dtype}  min={img.min()}  max={img.max()}  mean={img.mean():.1f}")


def rotate(img: np.ndarray, angle: float) -> np.ndarray:
    """Rotate around the center without cropping the corners."""
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    cos, sin = abs(m[0, 0]), abs(m[0, 1])
    new_w, new_h = int(h * sin + w * cos), int(h * cos + w * sin)
    m[0, 2] += new_w / 2 - w / 2
    m[1, 2] += new_h / 2 - h / 2
    return cv2.warpAffine(img, m, (new_w, new_h), borderValue=(40, 40, 40))


def main() -> None:
    OUT.mkdir(exist_ok=True)
    img = load_image(sys.argv)
    h, w = img.shape[:2]

    print("\n--- Image properties ---")
    describe("original", img)
    print(f"Total pixels: {h * w:,}   Memory: {img.nbytes / 1024:.1f} KB")
    cy, cx = h // 2, w // 2
    print(f"Center pixel (B, G, R) = {tuple(int(v) for v in img[cy, cx])}")

    # --- Color conversions ---
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # --- Geometry ---
    small = cv2.resize(img, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
    crop = img[h // 4: 3 * h // 4, w // 4: 3 * w // 4]  # slicing = cropping
    rotated = rotate(img, 30)
    flipped_h = cv2.flip(img, 1)  # 1 = horizontal, 0 = vertical, -1 = both

    # --- Direct pixel editing with NumPy ---
    edited = img.copy()  # always copy, slicing shares memory!
    edited[20:80, 20:200] = (0, 255, 255)        # yellow bar (BGR)
    edited[h - 100:h - 20, w - 180:w - 20] //= 3  # darken a corner region
    inverted = 255 - img                         # image negative

    # --- Channels ---
    b, g, r = cv2.split(img)

    results = {
        "gray": gray, "resized_half": small, "crop_center": crop,
        "rotated_30": rotated, "flipped_horizontal": flipped_h,
        "pixel_edits": edited, "inverted": inverted,
        "channel_blue": b, "channel_green": g, "channel_red": r,
    }

    print("\n--- Results ---")
    for name, res in results.items():
        describe(name, res)
        cv2.imwrite(str(OUT / f"{name}.png"), res)

    # --- Comparison grid (matplotlib expects RGB, so convert) ---
    panels = [("Original", rgb)] + [
        (n.replace("_", " ").title(), r_ if r_.ndim == 2 else cv2.cvtColor(r_, cv2.COLOR_BGR2RGB))
        for n, r_ in results.items()
    ]
    fig, axes = plt.subplots(3, 4, figsize=(16, 10))
    for ax in axes.flat:
        ax.axis("off")
    for ax, (title, im) in zip(axes.flat, panels):
        ax.imshow(im, cmap="gray" if im.ndim == 2 else None)
        ax.set_title(f"{title}\n{im.shape[1]}x{im.shape[0]}", fontsize=10)
    fig.suptitle("Day 01 - Image Basics", fontsize=16)
    fig.tight_layout()
    fig.savefig(OUT / "day01_summary.png", dpi=100)

    print(f"\nSaved {len(results) + 1} images to {OUT}")


if __name__ == "__main__":
    main()
