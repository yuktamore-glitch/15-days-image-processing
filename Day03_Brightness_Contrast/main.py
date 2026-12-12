"""
Day 03 - Brightness & Contrast
==============================
Goal: learn "point operations": changing every pixel with the SAME formula,
where each output pixel depends only on the input pixel at the same place.

What this script does:
  1. Loads an image (your own, or a generated dim, low-contrast "photo")
  2. Brightness: adds / subtracts a constant (cv2.add, cv2.subtract)
  3. Shows the uint8 OVERFLOW trap: NumPy `img + 120` wraps around, cv2.add clips
  4. Contrast: multiplies by alpha (out = alpha * in + beta)
  5. Contrast stretching: maps [min, max] to [0, 255]
  6. Gamma correction with a lookup table (gamma 0.5 brightens, 2.0 darkens)
  7. Image negative: out = 255 - in
  8. Re-implements contrast, stretching and gamma with plain NumPy and
     compares them with OpenCV (max pixel difference)
  9. Saves micro-detail images: an 8x8 patch before/after every operation with
     the value written on each pixel, the tone curves (input -> output) and
     before/after histograms

Usage:
  python Day03_Brightness_Contrast/main.py                  # uses a generated sample image
  python Day03_Brightness_Contrast/main.py path/to/img.jpg  # uses your own image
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

BRIGHT_BETA = 60          # brightness shift
WRAP_BETA = 120           # big shift used to show the overflow trap
CONTRAST_ALPHA = 1.8      # contrast gain
CONTRAST_BETA = -70       # pull values back down so the middle stays in range
GAMMAS = (0.5, 2.0)


def make_sample_image(width: int = 640, height: int = 420) -> np.ndarray:
    """A dim, flat-looking 'photo': every value squeezed into roughly 35-160."""
    # Sky (top) -> ground (bottom): a gentle vertical gradient
    y = np.linspace(115, 60, height, dtype=np.float32)[:, None]
    gray = np.repeat(y, width, axis=1)
    img = np.dstack([gray + 8, gray + 2, gray - 4])  # slightly cool tint (B, G, R)

    cv2.circle(img, (520, 95), 48, (120, 150, 160), -1)                 # dull "sun"
    cv2.rectangle(img, (110, 190), (300, 360), (78, 82, 90), -1)        # house wall
    tri = np.array([[95, 190], [205, 120], [315, 190]], np.int32)
    cv2.fillPoly(img, [tri], (60, 60, 80), lineType=cv2.LINE_AA)         # roof
    cv2.rectangle(img, (190, 270), (230, 360), (40, 42, 46), -1)        # dark door
    cv2.rectangle(img, (135, 215), (175, 250), (105, 100, 92), -1)      # window
    cv2.circle(img, (440, 270), 62, (62, 88, 64), -1)                   # tree
    cv2.rectangle(img, (432, 320), (448, 375), (45, 52, 60), -1)        # trunk
    text = np.zeros((height, width), np.uint8)   # putText needs uint8, so draw a mask first
    cv2.putText(text, "Day 03", (420, 405), cv2.FONT_HERSHEY_SIMPLEX, 1.1, 255, 3)
    img[text > 0] = (118, 118, 118)

    rng = np.random.default_rng(3)
    img += rng.normal(0, 3, img.shape)   # a little camera noise
    return np.clip(img, 0, 255).astype(np.uint8)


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
    print(f"{name:<20} min={int(img.min()):>3}  max={int(img.max()):>3}  mean={img.mean():6.1f}  "
          f"std={img.std():5.1f}")


# ---------------------------------------------------------------- from scratch
def contrast_numpy(img: np.ndarray, alpha: float, beta: float) -> np.ndarray:
    """out = alpha * in + beta, rounded and clipped to 0..255."""
    out = img.astype(np.float32) * alpha + beta
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def stretch_numpy(img: np.ndarray) -> np.ndarray:
    """Contrast stretching: darkest pixel -> 0, brightest -> 255, linear in between."""
    f = img.astype(np.float32)
    lo, hi = f.min(), f.max()
    return np.round((f - lo) / (hi - lo) * 255).astype(np.uint8)


def gamma_numpy(img: np.ndarray, gamma: float) -> np.ndarray:
    """out = 255 * (in / 255) ** gamma, computed for every pixel."""
    return np.round(255 * (img.astype(np.float32) / 255) ** gamma).astype(np.uint8)


def gamma_lut(gamma: float) -> np.ndarray:
    """Pre-compute the answer for all 256 possible inputs (a lookup table)."""
    x = np.arange(256, dtype=np.float32)
    return np.round(255 * (x / 255) ** gamma).astype(np.uint8)


# ---------------------------------------------------------------- figures
def to_rgb(img: np.ndarray) -> np.ndarray:
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def save_pixel_zoom(img: np.ndarray, results: dict, path: Path, x0: int, y0: int, size: int = 8) -> None:
    """The same 8x8 gray patch before and after each point operation, values on every pixel."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    panels = [("Original", gray)] + [(t, cv2.cvtColor(r, cv2.COLOR_BGR2GRAY)) for t, r in results.items()]

    fig, axes = plt.subplots(2, 4, figsize=(20, 11.5))
    full = to_rgb(img).copy()
    cv2.rectangle(full, (x0 - 2, y0 - 2), (x0 + size + 1, y0 + size + 1), (255, 0, 0), 2)
    axes[0, 0].imshow(full)
    axes[0, 0].set_title(f"Full image - red box = {size}x{size} patch\nat (x={x0}, y={y0}): wall | door edge")
    axes[0, 0].axis("off")

    for ax, (title, g) in zip(axes.flat[1:], panels):
        patch = g[y0:y0 + size, x0:x0 + size]
        ax.imshow(patch, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        ax.set_title(f"{title}\npatch mean {patch.mean():.0f}, range {patch.min()}-{patch.max()}", fontsize=11)
        for (yy, xx), v in np.ndenumerate(patch):
            ax.text(xx, yy, str(int(v)), ha="center", va="center", fontsize=9,
                    color="black" if v > 128 else "white")
        ax.set_xticks(range(size))
        ax.set_yticks(range(size))
    fig.suptitle("Micro detail: a point operation changes each number on its own (grayscale values)", fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=3)
    fig.savefig(path, dpi=100)
    plt.close(fig)


def save_overflow_zoom(img: np.ndarray, wrapped: np.ndarray, clipped: np.ndarray, path: Path,
                       x0: int, y0: int, size: int = 8) -> None:
    """Red-channel values of one patch: original, NumPy +WRAP_BETA (wraps) and cv2.add (clips)."""
    fig, axes = plt.subplots(1, 4, figsize=(22, 6.8))
    full = to_rgb(img).copy()
    cv2.rectangle(full, (x0 - 2, y0 - 2), (x0 + size + 1, y0 + size + 1), (255, 0, 0), 2)
    axes[0].imshow(full)
    axes[0].set_title(f"Full image - red box = {size}x{size} patch\nat (x={x0}, y={y0}): sky | sun edge")
    axes[0].axis("off")
    panels = [("Original R channel", img), (f"NumPy  img + {WRAP_BETA}  (wraps past 255!)", wrapped),
              (f"cv2.add(img, {WRAP_BETA})  (clips at 255)", clipped)]
    for ax, (title, im) in zip(axes[1:], panels):
        patch = im[y0:y0 + size, x0:x0 + size, 2]   # channel 2 = Red in BGR
        ax.imshow(patch, cmap="Reds_r", vmin=0, vmax=255, interpolation="nearest")
        ax.set_title(title, fontsize=12)
        for (yy, xx), v in np.ndenumerate(patch):
            ax.text(xx, yy, str(int(v)), ha="center", va="center", fontsize=9,
                    color="black" if v > 128 else "white")
        ax.set_xticks(range(size))
        ax.set_yticks(range(size))
    v = int(img[y0, x0 + size - 3, 2])   # a sun pixel in the top row (column 5 of the patch)
    fig.suptitle(f"Micro detail: uint8 overflow. {v} + {WRAP_BETA} = {v + WRAP_BETA}: NumPy stores "
                 f"{v + WRAP_BETA} - 256 = {(v + WRAP_BETA) % 256}, cv2.add stores {min(v + WRAP_BETA, 255)}",
                 fontsize=15)
    fig.tight_layout(rect=(0, 0.02, 1, 0.93))
    fig.savefig(path, dpi=100)
    plt.close(fig)


def save_tone_curves(path: Path) -> None:
    """Input value (0-255) -> output value for every operation."""
    x = np.arange(256)
    curves = {
        f"identity (out = in)": x,
        f"brightness +{BRIGHT_BETA}": np.clip(x + BRIGHT_BETA, 0, 255),
        f"contrast {CONTRAST_ALPHA}x{CONTRAST_BETA:+d}": np.clip(np.round(x * CONTRAST_ALPHA + CONTRAST_BETA), 0, 255),
        f"gamma {GAMMAS[0]}": gamma_lut(GAMMAS[0]),
        f"gamma {GAMMAS[1]}": gamma_lut(GAMMAS[1]),
        "negative (255 - in)": 255 - x,
        f"NumPy +{WRAP_BETA} (wraps!)": (x + WRAP_BETA) % 256,
    }
    styles = ["k--", "tab:orange", "tab:red", "tab:green", "tab:purple", "tab:blue", "tab:gray"]
    fig, ax = plt.subplots(figsize=(11, 7))
    for (name, y), st in zip(curves.items(), styles):
        if st.startswith("k"):
            ax.plot(x, y, st, label=name, linewidth=1.2)
        else:
            ax.plot(x, y, color=st, label=name, linewidth=2 if "wraps" not in name else 1.2,
                    linestyle=":" if "wraps" in name else "-")
    ax.plot([128], [gamma_lut(0.5)[128]], "o", color="tab:green")
    ax.annotate(f"gamma 0.5: 128 -> {gamma_lut(0.5)[128]}", (128, gamma_lut(0.5)[128]),
                xytext=(140, 150), arrowprops={"arrowstyle": "->"}, fontsize=9)
    ax.set_xlim(0, 255)
    ax.set_ylim(0, 260)
    ax.set_xlabel("Input pixel value")
    ax.set_ylabel("Output pixel value")
    ax.set_title("Tone curves: every point operation is just a function of one number")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), fontsize=9)  # outside, so no line is hidden
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def save_histograms(items: dict, path: Path) -> None:
    """Gray histograms before and after, one panel each, same x-axis."""
    fig, axes = plt.subplots(len(items), 1, figsize=(10, 2.6 * len(items)), sharex=True)
    for ax, (name, im) in zip(axes, items.items()):
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        hist = cv2.calcHist([g], [0], None, [256], [0, 256]).ravel()
        ax.bar(np.arange(256), hist, width=1.0, color="tab:blue")
        # Clipping can pile many pixels on 0 or 255; cap the axis and label the spike
        middle_max = hist[1:255].max()
        ax.set_ylim(0, middle_max * 1.25)
        for v in (0, 255):
            if hist[v] > middle_max * 1.25:
                ax.annotate(f"{v} spike: {int(hist[v]):,} px", xy=(v, middle_max * 1.2),
                            xytext=(v + 25 if v == 0 else v - 95, middle_max * 0.95),
                            arrowprops={"arrowstyle": "->"}, fontsize=9)
        ax.set_title(f"{name}:  gray min {g.min()}, max {g.max()}, mean {g.mean():.1f}, std {g.std():.1f}",
                     fontsize=10)
        ax.set_ylabel("pixels")
    axes[-1].set_xlim(0, 255)
    axes[-1].set_xlabel("Pixel value (0 = dark, 255 = bright)")
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    img = load_image(sys.argv)
    print(f"\nImage shape: {img.shape}  dtype: {img.dtype}")
    print("\n--- Original ---")
    describe("original", img)

    # --- 1) Brightness: add / subtract a constant (cv2 saturates at 0 and 255) ---
    brighter = cv2.add(img, np.full_like(img, BRIGHT_BETA))
    darker = cv2.subtract(img, np.full_like(img, BRIGHT_BETA))

    # --- 2) The uint8 overflow trap ---
    wrapped = img + np.uint8(WRAP_BETA)                    # NumPy: 200 + 120 = 320 -> 320 - 256 = 64 !
    clipped = cv2.add(img, np.full_like(img, WRAP_BETA))   # OpenCV: 200 + 120 -> 255
    n_wrapped = int(np.count_nonzero(img.astype(np.int16) + WRAP_BETA > 255))

    # --- 3) Contrast: out = alpha * in + beta ---
    # addWeighted computes alpha*img + 0*other + beta and clips to 0..255
    contrast = cv2.addWeighted(img, CONTRAST_ALPHA, np.zeros_like(img), 0, CONTRAST_BETA)
    # Trap: convertScaleAbs takes the ABSOLUTE value, so -18 becomes +18 instead of 0
    contrast_abs = cv2.convertScaleAbs(img, alpha=CONTRAST_ALPHA, beta=CONTRAST_BETA)

    # --- 4) Contrast stretching (min-max normalization) ---
    stretched = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX)

    # --- 5) Gamma correction with a lookup table ---
    gamma_imgs = {g: cv2.LUT(img, gamma_lut(g)) for g in GAMMAS}

    # --- 6) Negative ---
    negative = 255 - img   # safe: 255 - x is always in 0..255

    results = {
        "brightness_up": brighter, "brightness_down": darker,
        "overflow_numpy_wrap": wrapped, "overflow_cv2_clip": clipped,
        "contrast_up": contrast, "contrast_stretch": stretched,
        "gamma_0.5": gamma_imgs[0.5], "gamma_2.0": gamma_imgs[2.0],
        "negative": negative,
    }
    print("\n--- Results ---")
    for name, res in results.items():
        describe(name, res)
        cv2.imwrite(str(OUT / f"{name}.png"), res)

    print(f"\nOverflow: {n_wrapped:,} of {img.size:,} values were > {255 - WRAP_BETA}, "
          f"so NumPy wrapped them around")
    # Look at the brightest pixel (the "sun" in the sample image)
    sy, sx = np.unravel_index(np.argmax(img.sum(axis=2)), img.shape[:2])
    print(f"  brightest pixel (x={sx}, y={sy}) (B,G,R) {tuple(int(v) for v in img[sy, sx])} + {WRAP_BETA}: "
          f"NumPy -> {tuple(int(v) for v in wrapped[sy, sx])}, "
          f"cv2.add -> {tuple(int(v) for v in clipped[sy, sx])}")

    lo, hi = int(img.min()), int(img.max())
    print(f"\nContrast stretch: input range {lo}..{hi} -> 0..255  "
          f"(scale = 255 / {hi - lo} = {255 / (hi - lo):.3f})")
    print("Gamma LUT samples (input -> output):")
    for g in GAMMAS:
        lut = gamma_lut(g)
        print(f"  gamma {g}: 32->{lut[32]}  64->{lut[64]}  128->{lut[128]}  192->{lut[192]}")

    # --- 7) From scratch with NumPy vs OpenCV ---
    print("\n--- NumPy (from scratch) vs OpenCV: max |difference| ---")
    checks = {
        "contrast alpha*x+beta": (contrast_numpy(img, CONTRAST_ALPHA, CONTRAST_BETA), contrast),
        "contrast stretch": (stretch_numpy(img), stretched),
        "gamma 0.5 (power)": (gamma_numpy(img, 0.5), gamma_imgs[0.5]),
        "gamma 2.0 (power)": (gamma_numpy(img, 2.0), gamma_imgs[2.0]),
    }
    for name, (mine, cv) in checks.items():
        d = np.abs(mine.astype(np.int16) - cv.astype(np.int16))
        print(f"  {name:<24} max diff = {d.max()}  pixels different = {np.count_nonzero(d):,}")
    d = np.abs(contrast_abs.astype(np.int16) - contrast.astype(np.int16))
    print(f"  (trap) convertScaleAbs vs addWeighted: max diff = {d.max()}  "
          f"pixels different = {np.count_nonzero(d):,}  <- negatives flipped to positive")

    # --- Summary grid ---
    fig, axes = plt.subplots(2, 5, figsize=(22, 8.4))
    panels = [("Original", img)] + [(n.replace("_", " "), r) for n, r in results.items()]
    for ax, (title, im) in zip(axes.flat, panels):
        ax.imshow(to_rgb(im))
        ax.set_title(f"{title}\nmean {im.mean():.0f}, range {im.min()}-{im.max()}", fontsize=11)
        ax.axis("off")
    fig.suptitle("Day 03 - Brightness & Contrast (point operations)", fontsize=16)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(OUT / "day03_summary.png", dpi=90)
    plt.close(fig)

    # --- Micro details ---
    zoom_ops = {
        f"Brightness +{BRIGHT_BETA}": brighter,
        f"Contrast {CONTRAST_ALPHA}x {CONTRAST_BETA}": contrast,
        "Contrast stretch": stretched,
        "Gamma 0.5": gamma_imgs[0.5],
        "Gamma 2.0": gamma_imgs[2.0],
        "Negative (255 - x)": negative,
    }
    # Patch on the wall | door edge of the sample (same relative spot for your own image)
    x0 = min(int(img.shape[1] * 186 / 640), img.shape[1] - 8)
    y0 = min(int(img.shape[0] * 300 / 420), img.shape[0] - 8)
    save_pixel_zoom(img, zoom_ops, OUT / "pixel_zoom_point_ops.png", x0, y0)
    sx0 = min(int(img.shape[1] * 468 / 640), img.shape[1] - 8)   # left edge of the sample's sun
    sy0 = min(int(img.shape[0] * 91 / 420), img.shape[0] - 8)
    save_overflow_zoom(img, wrapped, clipped, OUT / "pixel_zoom_overflow.png", sx0, sy0)
    pr = img[sy0:sy0 + 8, sx0:sx0 + 8, 2]
    print(f"Overflow patch at (x={sx0}, y={sy0}): red values {pr.min()}..{pr.max()}, "
          f"after NumPy +{WRAP_BETA}: {wrapped[sy0:sy0 + 8, sx0:sx0 + 8, 2].min()}.."
          f"{wrapped[sy0:sy0 + 8, sx0:sx0 + 8, 2].max()}")
    save_tone_curves(OUT / "tone_curves.png")
    save_histograms({"Original": img, "Contrast stretch": stretched,
                     "Gamma 0.5": gamma_imgs[0.5], f"Contrast {CONTRAST_ALPHA}x{CONTRAST_BETA:+d}": contrast},
                    OUT / "histograms.png")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    p = gray[y0:y0 + 8, x0:x0 + 8]
    print(f"\nZoom patch at (x={x0}, y={y0}): gray top-left = {p[0, 0]}, top-right = {p[0, -1]}")

    print(f"\nSaved {len(results) + 5} images to {OUT}")


if __name__ == "__main__":
    main()
