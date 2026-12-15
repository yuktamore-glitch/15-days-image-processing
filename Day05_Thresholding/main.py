"""
Day 05 - Thresholding
=====================
Goal: turn a grayscale image into a clean black-and-white (binary) image, and learn
why ONE threshold for the whole image fails when the lighting is uneven.
This is the first step of a document scanner.

What this script does:
  1. Loads an image (your own, or a generated "photo of a printed page" with a dark
     shadow in the bottom-left corner, a faint gray signature and a little camera noise)
  2. Global threshold at 127, and the 5 OpenCV threshold TYPES (binary, binary_inv,
     trunc, tozero, tozero_inv) side by side
  3. Otsu's method: picks the threshold automatically from the histogram.
     Done with OpenCV AND re-built from scratch with NumPy, then compared
  4. Adaptive thresholding (mean and Gaussian): a different threshold for every pixel,
     computed from its neighbourhood. The mean version is also re-built with NumPy
  5. "Scanner prep": a small blur before adaptive thresholding to remove noise specks
  6. For the generated sample we know the TRUE ink mask, so every method gets a score
  7. Saves micro-detail images: an 8x8 patch with every gray value, the local threshold
     of every pixel, and the 0/255 masks of each method written on the pixels

Usage:
  python Day05_Thresholding/main.py                  # uses a generated sample image
  python Day05_Thresholding/main.py path/to/img.jpg  # uses your own image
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

GLOBAL_T = 127    # the "obvious" middle threshold
BLOCK = 25        # adaptive: neighbourhood size (must be odd)
C = 12            # adaptive: subtract this from the local mean


def make_sample_image(width: int = 640, height: int = 480) -> tuple[np.ndarray, np.ndarray]:
    """A printed page photographed with a lamp at the top-right.

    Returns (BGR image, true ink mask). The mask is 255 where there is ink.
    """
    # 1) "Reflectance" = what is printed on the paper (1.0 = white paper, 0.15 = black ink)
    page = np.full((height, width), 255, np.uint8)       # draw in 0..255, convert later
    ink = 0
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(page, "INVOICE  #2026-05", (40, 60), font, 1.1, ink, 3)
    cv2.line(page, (40, 78), (600, 78), ink, 2)
    lines = [
        "Item                Qty     Price",
        "Camera lens          1     249.00",
        "Tripod               2      58.50",
        "Memory card 128GB    3      19.99",
        "Lens cleaning kit    1       7.25",
        "",
        "Total due:                 453.22",
        "Pay within 30 days. Thank you!",
    ]
    for i, text in enumerate(lines):
        cv2.putText(page, text, (40, 125 + i * 38), font, 0.75, ink, 2)
    cv2.rectangle(page, (40, 430), (60, 450), ink, 2)                       # checkbox
    cv2.putText(page, "Paid", (70, 448), font, 0.75, ink, 2)
    ink_mask = np.where(page == 0, 255, 0).astype(np.uint8)                 # ground truth

    # Faint gray signature (reflectance 0.6): real ink, but light
    sig = np.zeros_like(page)
    pts = np.array([[400, 440], [425, 405], [440, 445], [465, 400], [490, 440],
                    [515, 410], [560, 430]], np.int32)
    cv2.polylines(sig, [pts], False, 255, 2)
    reflect = np.where(page == 0, 0.15, 1.0)
    reflect[sig > 0] = 0.6
    ink_mask[sig > 0] = 255

    # 2) Uneven light: bright near the top-right corner, a dark shadow bottom-left
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    dist = np.hypot(xx - width, yy) / np.hypot(width, height)       # 0 at top-right -> 1
    illum = 1.0 - 0.72 * dist ** 1.4                                # 1.0 -> 0.28

    gray = 235 * reflect * illum
    rng = np.random.default_rng(5)
    gray = gray + rng.normal(0, 4, gray.shape)                      # camera noise
    gray = np.clip(gray, 0, 255).astype(np.uint8)

    # Slightly warm paper color so it's a "real" color photo
    img = cv2.merge([gray, np.clip(gray * 1.02, 0, 255).astype(np.uint8),
                     np.clip(gray * 1.05, 0, 255).astype(np.uint8)])
    return img, ink_mask


def load_image(argv: list[str]) -> tuple[np.ndarray, np.ndarray | None]:
    if len(argv) > 1:
        img = cv2.imread(argv[1])  # OpenCV loads as BGR!
        if img is None:
            sys.exit(f"Could not read image: {argv[1]}")
        return img, None           # no ground truth for your own photo
    sample, truth = make_sample_image()
    cv2.imwrite(str(HERE / "sample.png"), sample)
    return sample, truth


# ---------------------------------------------------------------- from scratch
def otsu_numpy(gray: np.ndarray) -> tuple[int, np.ndarray]:
    """Otsu's threshold with NumPy. Returns (t, between-class variance for every t).

    Split pixels into class 0 (value <= t) and class 1 (value > t).
    Otsu picks the t where the two class means are furthest apart, weighted by size:
        sigma_b^2(t) = w0 * w1 * (mu0 - mu1)^2
    """
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    p = hist / hist.sum()                       # probability of each value
    levels = np.arange(256)
    w0 = np.cumsum(p)                           # share of pixels <= t
    w1 = 1.0 - w0                               # share of pixels  > t
    m = np.cumsum(p * levels)                   # sum of value*prob up to t
    mu_total = m[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        mu0 = m / w0
        mu1 = (mu_total - m) / w1
        var_b = w0 * w1 * (mu0 - mu1) ** 2
    var_b = np.nan_to_num(var_b)
    return int(np.argmax(var_b)), var_b


def local_mean_numpy(gray: np.ndarray, block: int) -> np.ndarray:
    """Mean of the block x block neighbourhood of every pixel, using an integral image.

    Integral image S[y, x] = sum of all pixels above-left of (y, x). Then the sum of
    any rectangle = 4 lookups:  S[bottom,right] - S[top,right] - S[bottom,left] + S[top,left]
    """
    r = block // 2
    padded = np.pad(gray.astype(np.int64), r, mode="edge")      # copy edge pixels outward
    S = np.zeros((padded.shape[0] + 1, padded.shape[1] + 1), np.int64)
    S[1:, 1:] = padded.cumsum(0).cumsum(1)
    h, w = gray.shape
    total = (S[block:block + h, block:block + w] - S[0:h, block:block + w]
             - S[block:block + h, 0:w] + S[0:h, 0:w])
    return total / (block * block)


def adaptive_mean_numpy(gray: np.ndarray, block: int, c: int) -> tuple[np.ndarray, np.ndarray]:
    """Pixel is white (255) if it is brighter than (local mean - C), else black (0)."""
    mean = np.round(local_mean_numpy(gray, block))   # OpenCV also rounds the mean to uint8
    T = mean - c
    return np.where(gray > T, 255, 0).astype(np.uint8), T


# ---------------------------------------------------------------- helpers
def score(name: str, binary: np.ndarray, truth: np.ndarray | None) -> None:
    """Print how many pixels are black, and (for the sample) how many are wrong."""
    black = (binary == 0).mean() * 100
    line = f"{name:<22} black={black:5.1f} %"
    if truth is not None:
        pred_ink = binary == 0
        true_ink = truth == 255
        wrong = (pred_ink != true_ink).mean() * 100
        false_black = int((pred_ink & ~true_ink).sum())      # paper turned black
        missed = int((~pred_ink & true_ink).sum())           # ink turned white
        line += f"  wrong={wrong:5.2f} %  paper->black={false_black:6,}  ink->white={missed:5,}"
    print(line)


def find_patch(gray, global_bin, adaptive_bin, size=8):
    """Find an 8x8 patch where global and adaptive thresholding disagree the most
    while the adaptive patch still has both black and white (i.e. a text edge)."""
    h, w = gray.shape
    best, best_xy = -1, (w // 2, h // 2)
    for y in range(0, h - size, 4):
        for x in range(0, w - size, 4):
            a = adaptive_bin[y:y + size, x:x + size]
            n_black = int((a == 0).sum())
            if not 12 <= n_black <= 40:            # want a mix of ink and paper
                continue
            disagree = int((a != global_bin[y:y + size, x:x + size]).sum())
            if disagree > best:
                best, best_xy = disagree, (x, y)
    return best_xy


def annotate(ax, arr, fmt="{}", cmap="gray", vmin=0, vmax=255, fontsize=9):
    ax.imshow(arr, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
    for (yy, xx), v in np.ndenumerate(arr):
        ax.text(xx, yy, fmt.format(int(round(v))), ha="center", va="center", fontsize=fontsize,
                color="black" if v > (vmin + vmax) / 2 else "white")
    ax.set_xticks(range(arr.shape[1]))
    ax.set_yticks(range(arr.shape[0]))


def save_pixel_zoom(gray, T_local, global_bin, otsu_bin, adaptive_bin, otsu_t, path, size=8):
    x0, y0 = find_patch(gray, global_bin, adaptive_bin, size)
    sl = np.s_[y0:y0 + size, x0:x0 + size]
    print(f"\nMicro-detail patch at x={x0}, y={y0} ({size}x{size})")
    print("  gray values:\n" + "\n".join("   " + " ".join(f"{v:3d}" for v in row) for row in gray[sl]))
    print("  local threshold (mean - C):\n"
          + "\n".join("   " + " ".join(f"{int(v):3d}" for v in row) for row in T_local[sl]))

    fig, axes = plt.subplots(2, 3, figsize=(17, 12))
    full = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    cv2.rectangle(full, (x0 - 3, y0 - 3), (x0 + size + 2, y0 + size + 2), (255, 0, 0), 2)
    axes[0, 0].imshow(full)
    axes[0, 0].set_title(f"Full image: red box = {size}x{size} patch at (x={x0}, y={y0})")
    axes[0, 0].axis("off")

    annotate(axes[0, 1], gray[sl])
    axes[0, 1].set_title("Gray values of the patch")
    annotate(axes[0, 2], T_local[sl])
    axes[0, 2].set_title(f"Adaptive: local threshold T = mean({BLOCK}x{BLOCK}) - {C}\n"
                         f"(a different T for every pixel)")
    annotate(axes[1, 0], global_bin[sl], fontsize=8)
    axes[1, 0].set_title(f"Global T = {GLOBAL_T}: pixel > {GLOBAL_T} -> 255")
    annotate(axes[1, 1], otsu_bin[sl], fontsize=8)
    axes[1, 1].set_title(f"Otsu T = {otsu_t}: pixel > {otsu_t} -> 255")
    annotate(axes[1, 2], adaptive_bin[sl], fontsize=8)
    axes[1, 2].set_title("Adaptive: pixel > its own T -> 255")
    fig.suptitle("Micro detail: the same 8x8 pixels under three thresholding methods", fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, 0.96), h_pad=3)
    fig.savefig(path, dpi=100)
    plt.close(fig)


def save_histogram_otsu(gray, otsu_t, var_b, path):
    hist = np.bincount(gray.ravel(), minlength=256)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    ax1.bar(range(256), hist, width=1.0, color="gray")
    middle_max = hist[1:255].max()
    ax1.set_ylim(0, middle_max * 1.15)
    ax1.axvline(GLOBAL_T, color="tab:blue", linestyle="--", label=f"Global T = {GLOBAL_T}")
    ax1.axvline(otsu_t, color="tab:red", linewidth=2, label=f"Otsu T = {otsu_t}")
    for v in (0, 255):   # label clipped spikes, if any
        if hist[v] > middle_max * 1.15:
            ax1.annotate(f"spike at {v}: {hist[v]:,} px", xy=(v, middle_max * 1.1),
                         xytext=(v + (20 if v == 0 else -90), middle_max), arrowprops={"arrowstyle": "->"})
    ax1.set_ylabel("Number of pixels")
    ax1.set_title("Histogram: ink and paper are NOT two clean peaks (the shadow smears the paper)")
    ax1.legend()

    ax2.plot(var_b, color="tab:red")
    ax2.axvline(otsu_t, color="tab:red", linewidth=2)
    ax2.plot(otsu_t, var_b[otsu_t], "o", color="black")
    ax2.annotate(f"max at t = {otsu_t}\nsigma_b^2 = {var_b[otsu_t]:.0f}", xy=(otsu_t, var_b[otsu_t]),
                 xytext=(otsu_t + 25, var_b[otsu_t] * 0.75), arrowprops={"arrowstyle": "->"})
    ax2.set_xlabel("Threshold t (pixel value)")
    ax2.set_ylabel("Between-class variance")
    ax2.set_title("Otsu tries every t and keeps the one that separates the two groups best")
    ax2.set_xlim(0, 255)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def save_compare(images: dict, path: Path, title: str, cols: int = 3):
    rows = (len(images) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 5.4 * rows))
    for ax in np.atleast_1d(axes).flat:
        ax.axis("off")
    for ax, (name, im) in zip(np.atleast_1d(axes).flat, images.items()):
        ax.imshow(im, cmap="gray", vmin=0, vmax=255)
        ax.set_title(name, fontsize=12)
    fig.suptitle(title, fontsize=16)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.subplots_adjust(hspace=0.2)
    fig.savefig(path, dpi=100)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    img, truth = load_image(sys.argv)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape

    print("\n--- Image ---")
    print(f"shape={img.shape}  gray min={gray.min()} max={gray.max()} mean={gray.mean():.1f}")
    q = h // 4
    print(f"Top-right paper (lit)      mean = {gray[10:q, w - q:w - 10].mean():.1f}")
    print(f"Bottom-left area (shadow)  mean = {gray[h - q:h - 40, 120:q + 120].mean():.1f}")
    if truth is not None:
        print(f"True ink pixels: {(truth == 255).sum():,} ({(truth == 255).mean() * 100:.1f} %)")
    cv2.imwrite(str(OUT / "original_gray.png"), gray)

    # --- 1) Global threshold + the 5 threshold types ---
    types = {
        "binary": cv2.THRESH_BINARY, "binary_inv": cv2.THRESH_BINARY_INV,
        "trunc": cv2.THRESH_TRUNC, "tozero": cv2.THRESH_TOZERO, "tozero_inv": cv2.THRESH_TOZERO_INV,
    }
    print(f"\n--- Threshold types at T = {GLOBAL_T} ---")
    typed = {}
    for name, flag in types.items():
        _, res = cv2.threshold(gray, GLOBAL_T, 255, flag)
        typed[name] = res
        cv2.imwrite(str(OUT / f"type_{name}.png"), res)
        print(f"{name:<11} min={res.min():3d} max={res.max():3d} mean={res.mean():6.1f} "
              f"distinct values={len(np.unique(res))}")
    global_bin = typed["binary"]
    cv2.imwrite(str(OUT / "global_127.png"), global_bin)

    # --- 2) Otsu: OpenCV vs NumPy ---
    otsu_cv, otsu_bin = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    otsu_t, var_b = otsu_numpy(gray)
    otsu_np_bin = np.where(gray > otsu_t, 255, 0).astype(np.uint8)
    print("\n--- Otsu ---")
    print(f"OpenCV Otsu threshold = {otsu_cv:.0f}   NumPy Otsu threshold = {otsu_t}")
    print(f"Max between-class variance = {var_b[otsu_t]:.1f}  (at t={GLOBAL_T}: {var_b[GLOBAL_T]:.1f})")
    print(f"Pixels that differ (OpenCV vs NumPy mask): {int((otsu_bin != otsu_np_bin).sum())}")
    cv2.imwrite(str(OUT / "otsu.png"), otsu_bin)
    save_histogram_otsu(gray, otsu_t, var_b, OUT / "histogram_otsu.png")

    # --- 3) Adaptive thresholding ---
    ad_mean = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, BLOCK, C)
    ad_gauss = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, BLOCK, C)
    ad_np, T_local = adaptive_mean_numpy(gray, BLOCK, C)
    print(f"\n--- Adaptive (block={BLOCK}, C={C}) ---")
    print(f"Local threshold T ranges from {T_local.min():.0f} to {T_local.max():.0f}")
    print(f"Pixels that differ (OpenCV mean vs NumPy mean): {int((ad_mean != ad_np).sum())} "
          f"of {gray.size:,}")
    cv2.imwrite(str(OUT / "adaptive_mean.png"), ad_mean)
    cv2.imwrite(str(OUT / "adaptive_gaussian.png"), ad_gauss)

    # Effect of block size and C
    sweep = {}
    for b, c in [(5, 12), (25, 12), (101, 12), (25, 2), (25, 30)]:
        sweep[f"block={b}, C={c}"] = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, b, c)
    save_compare(sweep, OUT / "adaptive_params.png", "Adaptive Gaussian: effect of block size and C")
    print("\n--- Block size / C sweep (Gaussian) ---")
    for name, res in sweep.items():
        score(name, res, truth)

    # --- 4) Scanner prep: blur first, then adaptive ---
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)   # tiny blur: kills single-pixel noise
    scan = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, BLOCK, C)
    cv2.imwrite(str(OUT / "scan_clean.png"), scan)
    # Count black blobs; tiny ones (<= 4 px) are noise specks, not letters
    for name, res in [("adaptive gaussian", ad_gauss), ("blur + adaptive", scan)]:
        n, _, stats, _ = cv2.connectedComponentsWithStats(255 - res)
        areas = stats[1:, cv2.CC_STAT_AREA]           # row 0 is the background
        print(f"{name:<18} black blobs={n - 1:4d}   tiny specks (<= 4 px)={int((areas <= 4).sum()):4d}")

    # --- Scores ---
    print("\n--- Scores (black = ink found) ---")
    for name, res in [("global 127", global_bin), ("otsu", otsu_bin), ("adaptive mean", ad_mean),
                      ("adaptive gaussian", ad_gauss), ("blur + adaptive", scan)]:
        score(name, res, truth)

    # --- Micro details ---
    save_pixel_zoom(gray, T_local, global_bin, otsu_bin, ad_mean, int(otsu_cv), OUT / "pixel_zoom_threshold.png")

    # --- Summary grid ---
    save_compare({
        "Original (gray)": gray, f"Global T={GLOBAL_T}": global_bin, f"Otsu T={otsu_cv:.0f}": otsu_bin,
        f"Adaptive mean ({BLOCK}, C={C})": ad_mean, f"Adaptive Gaussian ({BLOCK}, C={C})": ad_gauss,
        "Blur + adaptive (scan)": scan,
    }, OUT / "day05_summary.png", "Day 05 - Thresholding")

    print(f"\nSaved {len(list(OUT.glob('*.png')))} images to {OUT}")


if __name__ == "__main__":
    main()
