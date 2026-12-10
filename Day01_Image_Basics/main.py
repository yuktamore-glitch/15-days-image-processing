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


def save_pixel_zoom(img: np.ndarray, gray: np.ndarray, path: Path, size: int = 8) -> None:
    """Zoom into a tiny size x size patch and print every pixel's value on it.

    This shows the 'micro detail' of an image: it is just a grid of numbers.
    """
    h, w = gray.shape
    # Pick a patch on the edge of the white circle so values change inside it
    y0, x0 = h // 2 - size // 2, max(0, int(w * 0.39) - size // 2)
    patch_gray = gray[y0:y0 + size, x0:x0 + size]
    patch_rgb = cv2.cvtColor(img[y0:y0 + size, x0:x0 + size], cv2.COLOR_BGR2RGB)

    fig, axes = plt.subplots(1, 3, figsize=(18, 6.2))

    # 1) Where the patch is in the full image
    full = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).copy()
    cv2.rectangle(full, (x0 - 2, y0 - 2), (x0 + size + 1, y0 + size + 1), (255, 0, 0), 2)
    axes[0].imshow(full)
    axes[0].set_title(f"Full image - red box = {size}x{size} patch at (x={x0}, y={y0})")

    # 2) Color patch with (R, G, B) values
    axes[1].imshow(patch_rgb, interpolation="nearest")
    axes[1].set_title("Color patch zoomed - each square is ONE pixel (R, G, B)")
    for (yy, xx), _ in np.ndenumerate(patch_gray):
        r, g, b = (int(v) for v in patch_rgb[yy, xx])
        txt_color = "black" if patch_gray[yy, xx] > 128 else "white"
        axes[1].text(xx, yy, f"{r}\n{g}\n{b}", ha="center", va="center", fontsize=6.5, color=txt_color)

    # 3) Grayscale patch with single values
    axes[2].imshow(patch_gray, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    axes[2].set_title("Grayscale patch - one number (0-255) per pixel")
    for (yy, xx), v in np.ndenumerate(patch_gray):
        axes[2].text(xx, yy, str(int(v)), ha="center", va="center", fontsize=9,
                     color="black" if v > 128 else "white")

    for ax in axes[1:]:
        ax.set_xticks(range(size))
        ax.set_yticks(range(size))
        ax.set_xlabel("x (column)")
        ax.set_ylabel("y (row)")
    fig.suptitle("Micro detail: an image is just a grid of numbers", fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=110)
    plt.close(fig)


def save_histogram(img: np.ndarray, gray: np.ndarray, path: Path) -> None:
    """How many pixels have each brightness value (0-255), per channel."""
    fig, ax = plt.subplots(figsize=(10, 4.5))
    hists = [cv2.calcHist([img], [i], None, [256], [0, 256]).ravel() for i in range(3)]
    gray_hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel()
    for hist, name, color in zip(hists, ["Blue", "Green", "Red"], ["tab:blue", "tab:green", "tab:red"]):
        ax.plot(hist, color=color, label=name, linewidth=1.3)
    ax.plot(gray_hist, color="black", linestyle="--", linewidth=1.3, label="Gray")
    ax.set_xlim(0, 255)

    # Pure black/white shapes make huge spikes at 0 and 255 that flatten everything
    # else, so cap the y-axis using the middle values and label the spikes instead.
    middle_max = max(h[1:255].max() for h in hists + [gray_hist])
    ax.set_ylim(0, middle_max * 1.6)
    spike = int(gray_hist[255])
    if spike > middle_max * 1.6:
        ax.annotate(f"255 spike: {spike:,} px\n(white circle + text)", xy=(254, middle_max * 1.55),
                    xytext=(190, middle_max * 1.35), arrowprops={"arrowstyle": "->"}, fontsize=9)
    ax.set_xlabel("Pixel value (0 = dark, 255 = bright)")
    ax.set_ylabel("Number of pixels")
    ax.set_title("Pixel value distribution (histogram)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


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
    plt.close(fig)

    # --- Micro details: pixel-level zoom and histogram ---
    save_pixel_zoom(img, gray, OUT / "pixel_zoom.png")
    save_histogram(img, gray, OUT / "histogram.png")

    print(f"\nSaved {len(results) + 3} images to {OUT}")


if __name__ == "__main__":
    main()
