"""
Day 04 - Histograms
===================
Goal: learn to READ a histogram (how many pixels have each value) and to USE it
to fix contrast automatically: histogram equalization and CLAHE.

What this script does:
  1. Loads an image (your own, or a generated "room with a dark corner and a bright
     window" where faint details hide in both the shadows and the highlights)
  2. Plots the grayscale histogram + cumulative histogram (CDF), and the B, G, R histograms
  3. Global histogram equalization: cv2.equalizeHist, AND re-built from scratch with
     NumPy (histogram -> CDF -> lookup table), then compares the two
  4. CLAHE (Contrast Limited Adaptive Histogram Equalization) with 3 clip limits
  5. Color images: equalizing B, G, R separately (WRONG: colors shift) vs equalizing
     only the brightness channel (Y of YCrCb, L of LAB) (RIGHT)
  6. Saves micro-detail images: an 8x8 patch before/after with every value written on
     it, the equalization mapping curve with a worked example, and CLAHE's tile grid
     with one tile's histogram before/after clipping

Usage:
  python Day04_Histograms/main.py                  # uses a generated sample image
  python Day04_Histograms/main.py path/to/img.jpg  # uses your own image
"""

import math
import sys
from pathlib import Path

import cv2
import numpy as np
import matplotlib

matplotlib.use("Agg")  # save figures to files; no window needed
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"

CLIP_LIMITS = (1.0, 2.0, 4.0)   # CLAHE clip limits to compare
TILES = (8, 8)                  # CLAHE tile grid (columns, rows)


def make_sample_image(width: int = 640, height: int = 420) -> np.ndarray:
    """A room photo with a dark corner (left) and a bright window (right).

    Faint details are hidden in both: they differ from their background by only ~10-12 levels.
    """
    # Wall: brightness ramps from dark (left) to bright (right)
    x = np.linspace(30, 200, width, dtype=np.float32)
    gray = np.repeat(x[None, :], height, axis=0)
    gray[:, :260] = 35                                    # dark corner

    cv2.circle(gray, (130, 200), 60, 47, -1)              # faint lamp in the shadow
    cv2.rectangle(gray, (40, 300), (220, 330), 45, -1)    # faint shelf
    text = np.zeros((height, width), np.uint8)            # putText needs uint8, so draw a mask first
    cv2.putText(text, "HIDDEN", (45, 95), cv2.FONT_HERSHEY_SIMPLEX, 1.3, 255, 4)
    gray[text > 0] = 46                                   # faint word on the dark wall

    cv2.rectangle(gray, (400, 40), (620, 380), 218, -1)   # bright window
    cv2.rectangle(gray, (505, 40), (515, 380), 206, -1)   # faint window frame (vertical)
    cv2.rectangle(gray, (400, 205), (620, 215), 206, -1)  # faint window frame (horizontal)
    cv2.circle(gray, (455, 110), 30, 229, -1)             # faint cloud
    cv2.circle(gray, (570, 300), 25, 207, -1)             # faint bird / tree top

    img = np.dstack([gray - 8, gray, gray + 10])          # warm tint (B, G, R)
    # A low-saturation red ball and blue book, so color equalization mistakes are visible
    cv2.circle(img, (320, 340), 42, (62, 70, 112), -1)
    cv2.rectangle(img, (280, 120), (350, 200), (120, 88, 70), -1)

    rng = np.random.default_rng(4)
    img += rng.normal(0, 2, img.shape)                    # a little camera noise
    return np.clip(np.round(img), 0, 255).astype(np.uint8)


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
    levels = len(np.unique(img))
    print(f"{name:<22} min={int(img.min()):>3}  max={int(img.max()):>3}  mean={img.mean():6.1f}  "
          f"std={img.std():5.1f}  distinct levels={levels:>3}")


def to_rgb(img: np.ndarray) -> np.ndarray:
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


# ---------------------------------------------------------------- from scratch
def histogram_numpy(gray: np.ndarray) -> np.ndarray:
    """Count how many pixels have each value 0..255."""
    return np.bincount(gray.ravel(), minlength=256)


def equalize_lut_numpy(gray: np.ndarray) -> np.ndarray:
    """The equalization lookup table: lut[v] = round((cdf[v] - cdf_min) / (N - cdf_min) * 255)."""
    hist = histogram_numpy(gray)
    cdf = hist.cumsum()
    cdf_min = cdf[cdf > 0][0]          # count of the darkest value that exists
    lut = np.round((cdf - cdf_min) / (gray.size - cdf_min) * 255)
    return np.clip(lut, 0, 255).astype(np.uint8)


def equalize_numpy(gray: np.ndarray) -> np.ndarray:
    return equalize_lut_numpy(gray)[gray]   # fancy indexing applies the LUT to every pixel


def clip_histogram(hist: np.ndarray, limit: int) -> np.ndarray:
    """CLAHE's key idea: cut every bin at `limit`, then spread the cut-off pixels evenly."""
    clipped = np.minimum(hist, limit)
    excess = int(hist.sum() - clipped.sum())
    return clipped + excess / 256.0


# ---------------------------------------------------------------- figures
def save_histogram_gray(gray: np.ndarray, path: Path) -> None:
    hist = histogram_numpy(gray)
    cdf = hist.cumsum()
    fig, ax = plt.subplots(figsize=(11, 4.8))
    ax.bar(np.arange(256), hist, width=1.0, color="tab:gray", label="histogram (pixels per value)")
    ax.set_xlim(0, 255)
    ax.set_xlabel("Pixel value (0 = dark, 255 = bright)")
    ax.set_ylabel("Number of pixels")
    peak = int(np.argmax(hist))
    ax.annotate(f"tallest bar: value {peak}\n{int(hist[peak]):,} px (dark corner)", xy=(peak, hist[peak]),
                xytext=(peak + 15, hist[peak] * 0.6), arrowprops={"arrowstyle": "->"}, fontsize=9)
    ax2 = ax.twinx()   # second y-axis on the right for the CDF
    ax2.plot(cdf / cdf[-1] * 100, color="tab:red", linewidth=2, label="CDF (% of pixels <= value)")
    ax2.set_ylim(0, 105)
    ax2.set_ylabel("Cumulative %", color="tab:red")
    lines = ax.get_legend_handles_labels()[0] + ax2.get_legend_handles_labels()[0]
    labels = ax.get_legend_handles_labels()[1] + ax2.get_legend_handles_labels()[1]
    ax.legend(lines, labels, loc="upper left", bbox_to_anchor=(0.3, 0.99))
    ax.set_title(f"Grayscale histogram + CDF:  min {gray.min()}, max {gray.max()}, mean {gray.mean():.1f}, "
                 f"{len(np.unique(gray))} distinct values")
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def save_histogram_color(img: np.ndarray, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(11, 4.5))
    for i, (name, color) in enumerate([("Blue", "tab:blue"), ("Green", "tab:green"), ("Red", "tab:red")]):
        hist = cv2.calcHist([img], [i], None, [256], [0, 256]).ravel()
        ax.plot(hist, color=color, linewidth=1.4, label=f"{name}  (mean {img[:, :, i].mean():.1f})")
    ax.set_xlim(0, 255)
    ax.set_xlabel("Pixel value")
    ax.set_ylabel("Number of pixels")
    ax.set_title("Color histograms: one curve per channel (B, G, R)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def save_mapping(gray: np.ndarray, lut: np.ndarray, examples: list[int], path: Path) -> None:
    """The equalization LUT is just the CDF stretched to 0..255."""
    hist = histogram_numpy(gray)
    fig, ax = plt.subplots(figsize=(11, 7))
    ax.plot(np.arange(256), np.arange(256), "k--", linewidth=1, label="identity (no change)")
    ax.plot(np.arange(256), lut, color="tab:red", linewidth=2.2, label="equalization LUT = scaled CDF")
    ax.fill_between(np.arange(256), 0, hist / hist.max() * 80, color="tab:gray", alpha=0.35,
                    step="mid", label="original histogram (scaled)")
    cdf = hist.cumsum()
    cdf_min = cdf[cdf > 0][0]
    for v in examples:
        out = int(lut[v])   # int(): uint8 maths like lut[v] - 28 would wrap around
        ax.plot([v], [out], "o", color="tab:blue")
        ax.annotate(f"{v} -> {out}\n(cdf {int(cdf[v]):,})", (v, out), xytext=(v + 12, max(out - 30, 8)),
                    fontsize=9, arrowprops={"arrowstyle": "->"})
    ax.set_xlim(0, 255)
    ax.set_ylim(0, 260)
    ax.set_xlabel("Input pixel value")
    ax.set_ylabel("Output pixel value")
    ax.set_title(f"Equalization mapping:  out = round((cdf[v] - {cdf_min:,}) / ({gray.size:,} - {cdf_min:,}) x 255)\n"
                 "Steep where many pixels are (spreads them apart), flat where few are")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def save_pixel_zoom(gray: np.ndarray, panels: dict, path: Path, x0: int, y0: int, size: int = 8) -> None:
    """The same 8x8 patch: original, global equalization and CLAHE, value on every pixel."""
    fig, axes = plt.subplots(1, len(panels) + 1, figsize=(6 * (len(panels) + 1), 6.6))
    full = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    cv2.rectangle(full, (x0 - 3, y0 - 3), (x0 + size + 2, y0 + size + 2), (255, 0, 0), 2)
    axes[0].imshow(full)
    axes[0].set_title(f"Full image - red box = {size}x{size} patch\nat (x={x0}, y={y0}): wall | faint lamp edge")
    axes[0].axis("off")
    for ax, (title, im) in zip(axes[1:], panels.items()):
        patch = im[y0:y0 + size, x0:x0 + size]
        ax.imshow(patch, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        ax.set_title(f"{title}\npatch range {patch.min()}-{patch.max()} (spread {int(patch.max()) - int(patch.min())})",
                     fontsize=11)
        for (yy, xx), v in np.ndenumerate(patch):
            ax.text(xx, yy, str(int(v)), ha="center", va="center", fontsize=9,
                    color="black" if v > 128 else "white")
        ax.set_xticks(range(size))
        ax.set_yticks(range(size))
    fig.suptitle("Micro detail: equalization pulls nearby values apart, so faint edges become visible",
                 fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=100)
    plt.close(fig)


def save_clahe_tiles(gray: np.ndarray, clahe_img: np.ndarray, path: Path, x0: int, y0: int,
                     clip: float) -> dict:
    """Show CLAHE's tile grid and what clipping does to one tile's histogram."""
    h, w = gray.shape
    th, tw = math.ceil(h / TILES[1]), math.ceil(w / TILES[0])  # OpenCV pads the image to fit the grid
    ty, tx = y0 // th, x0 // tw                               # tile that holds the zoom patch
    tile = gray[ty * th:(ty + 1) * th, tx * tw:(tx + 1) * tw]
    hist = histogram_numpy(tile)
    limit = max(int(clip * tile.size / 256), 1)                # same formula OpenCV uses
    clipped = clip_histogram(hist, limit)

    fig, axes = plt.subplots(1, 3, figsize=(21, 6.4))
    grid = cv2.cvtColor(clahe_img, cv2.COLOR_GRAY2RGB)
    for i in range(1, TILES[0]):
        cv2.line(grid, (i * tw, 0), (i * tw, h), (255, 220, 0), 1)
    for j in range(1, TILES[1]):
        cv2.line(grid, (0, j * th), (w, j * th), (255, 220, 0), 1)
    cv2.rectangle(grid, (tx * tw, ty * th), ((tx + 1) * tw - 1, (ty + 1) * th - 1), (255, 0, 0), 3)
    axes[0].imshow(grid)
    axes[0].set_title(f"CLAHE result with its {TILES[0]}x{TILES[1]} tile grid ({tw}x{th} px per tile)\n"
                      f"red = tile ({tx}, {ty}); each tile gets its own mapping")
    axes[0].axis("off")

    lo, hi = max(int(tile.min()) - 5, 0), min(int(tile.max()) + 6, 256)
    xs = np.arange(lo, hi)
    axes[1].bar(xs, hist[lo:hi], width=1.0, color="tab:gray", label="tile histogram")
    axes[1].bar(xs, clipped[lo:hi], width=0.5, color="tab:green", alpha=0.8,
                label="after clipping + redistribution")
    axes[1].axhline(limit, color="tab:red", linestyle="--", label=f"clip limit = {clip} x {tile.size} / 256 = {limit}")
    axes[1].set_xlabel("Pixel value (zoomed to the tile's range)")
    axes[1].set_ylabel("Pixels")
    axes[1].set_title(f"Tile ({tx}, {ty}) histogram: {int(hist.sum() - np.minimum(hist, limit).sum()):,} px "
                      f"above the limit\nare cut off and spread over all 256 bins")
    axes[1].legend(fontsize=9)

    eq_lut = np.round((hist.cumsum() - hist[hist > 0][0]) / max(tile.size - hist[hist > 0][0], 1) * 255)
    cl_lut = np.round(clipped.cumsum() / clipped.sum() * 255)
    axes[2].plot(np.arange(256), np.clip(eq_lut, 0, 255), color="tab:orange", linewidth=2,
                 label="plain equalization of this tile")
    axes[2].plot(np.arange(256), cl_lut, color="tab:green", linewidth=2, label=f"with clip limit {clip}")
    axes[2].plot(np.arange(256), np.arange(256), "k--", linewidth=1, label="identity")
    axes[2].set_xlim(0, 255)
    axes[2].set_ylim(0, 260)
    axes[2].set_xlabel("Input value")
    axes[2].set_ylabel("Output value")
    axes[2].set_title("Tile mapping: clipping limits the slope,\nso noise is not blown up")
    axes[2].grid(alpha=0.3)
    axes[2].legend(fontsize=9, loc="lower right")
    fig.suptitle("Micro detail: how CLAHE works inside one tile", fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=100)
    plt.close(fig)

    v = int(np.median(tile))
    return {"tile": (tx, ty), "tile_size": (tw, th), "limit": limit,
            "excess": int(hist.sum() - np.minimum(hist, limit).sum()), "tile_range": (int(tile.min()), int(tile.max())),
            "max_bin": int(hist.max()), "max_bin_value": int(np.argmax(hist)),
            "median": v, "eq_median": int(np.clip(eq_lut[v], 0, 255)), "cl_median": int(cl_lut[v]),
            "eq_slope": float(np.clip(eq_lut[v + 1], 0, 255) - np.clip(eq_lut[v - 1], 0, 255)) / 2,
            "cl_slope": float(cl_lut[v + 1] - cl_lut[v - 1]) / 2}


def save_histograms_compare(items: dict, path: Path) -> None:
    """Histogram + CDF before and after each method, same x-axis."""
    fig, axes = plt.subplots(len(items), 1, figsize=(10, 2.7 * len(items)), sharex=True)
    for ax, (name, g) in zip(axes, items.items()):
        hist = histogram_numpy(g)
        ax.bar(np.arange(256), hist, width=1.0, color="tab:blue")
        cap = np.sort(hist)[-3] * 1.15   # ignore the two tallest spikes when scaling
        ax.set_ylim(0, cap)
        top = int(np.argmax(hist))
        if hist[top] > cap:
            ax.annotate(f"spike at {top}: {int(hist[top]):,} px", xy=(top, cap * 0.97),
                        xytext=(min(top + 25, 175), cap * 0.75), arrowprops={"arrowstyle": "->"}, fontsize=9)
        ax2 = ax.twinx()
        ax2.plot(hist.cumsum() / g.size * 100, color="tab:red", linewidth=1.6)
        ax2.set_ylim(0, 105)
        ax2.set_yticks([0, 50, 100])
        ax2.set_ylabel("CDF %", color="tab:red", fontsize=9)
        ax.set_title(f"{name}:  min {g.min()}, max {g.max()}, mean {g.mean():.1f}, std {g.std():.1f}, "
                     f"{len(np.unique(g))} distinct values", fontsize=10)
        ax.set_ylabel("pixels")
    axes[-1].set_xlim(0, 255)
    axes[-1].set_xlabel("Pixel value (0 = dark, 255 = bright).  Red line = CDF: equalized -> almost a straight diagonal")
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    img = load_image(sys.argv)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    print(f"\nImage shape: {img.shape}  dtype: {img.dtype}")
    print("\n--- Original ---")
    describe("original gray", gray)

    # --- 1) Histogram: two ways to count ---
    hist_cv = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel()
    hist_np = histogram_numpy(gray)
    cdf = hist_np.cumsum()
    print(f"\nHistogram: cv2.calcHist == np.bincount ? {np.array_equal(hist_cv.astype(np.int64), hist_np)}  "
          f"(sum = {int(hist_np.sum()):,} = {gray.shape[0]} x {gray.shape[1]})")
    peak = int(np.argmax(hist_np))
    print(f"  tallest bar: value {peak} with {int(hist_np[peak]):,} px ({hist_np[peak] / gray.size * 100:.1f}%)")
    print(f"  median value (CDF reaches 50%): {int(np.searchsorted(cdf, gray.size / 2))}")
    print(f"  {int((gray < 64).sum()) / gray.size * 100:.1f}% of pixels are darker than 64, "
          f"{int((gray > 191).sum()) / gray.size * 100:.1f}% brighter than 191")

    # --- 2) Global histogram equalization ---
    eq_cv = cv2.equalizeHist(gray)
    lut = equalize_lut_numpy(gray)
    eq_np = equalize_numpy(gray)
    d = np.abs(eq_cv.astype(np.int16) - eq_np.astype(np.int16))
    print(f"\nEqualization  NumPy vs cv2.equalizeHist: max diff = {d.max()}  pixels different = {np.count_nonzero(d):,}")
    cdf_min = int(cdf[cdf > 0][0])
    print(f"  cdf_min = {cdf_min:,} (count of the darkest value {int(gray.min())}),  N = {gray.size:,}")
    examples = sorted({35, 47, 120, 206, 218, 229} & set(np.unique(gray).tolist()))
    for v in examples:
        print(f"  value {v:>3}: cdf = {int(cdf[v]):>7,}  -> lut = round(({int(cdf[v]):,} - {cdf_min:,}) / "
              f"({gray.size:,} - {cdf_min:,}) x 255) = {lut[v]}")

    # --- 3) CLAHE: equalize small tiles separately, with a clip limit ---
    clahe_imgs = {}
    for c in CLIP_LIMITS:
        clahe = cv2.createCLAHE(clipLimit=c, tileGridSize=TILES)
        clahe_imgs[c] = clahe.apply(gray)

    # --- 4) Color: wrong way vs right way ---
    b, g, r = cv2.split(img)
    color_wrong = cv2.merge([cv2.equalizeHist(b), cv2.equalizeHist(g), cv2.equalizeHist(r)])
    ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
    ycrcb[:, :, 0] = cv2.equalizeHist(ycrcb[:, :, 0])           # only brightness (Y)
    color_right = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = cv2.createCLAHE(clipLimit=2.0, tileGridSize=TILES).apply(lab[:, :, 0])  # only L
    color_clahe = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    results = {
        "equalized_gray": eq_cv,
        "clahe_clip1": clahe_imgs[1.0], "clahe_clip2": clahe_imgs[2.0], "clahe_clip4": clahe_imgs[4.0],
        "color_eq_wrong_bgr": color_wrong, "color_eq_right_ycrcb": color_right, "color_clahe_lab": color_clahe,
    }
    print("\n--- Results ---")
    describe("original gray", gray)
    for name, res in results.items():
        describe(name, res if res.ndim == 2 else cv2.cvtColor(res, cv2.COLOR_BGR2GRAY))
        cv2.imwrite(str(OUT / f"{name}.png"), res)
    cv2.imwrite(str(OUT / "original_gray.png"), gray)

    # Contrast of the hidden details = gap between a faint object and its background
    h, w = gray.shape
    if img.shape[:2] == (420, 640) and len(sys.argv) == 1:
        # (rows, cols) boxes: object, background next to it. Means remove the noise.
        regions = {"lamp - dark corner": ((slice(190, 211), slice(120, 141)), (slice(190, 211), slice(8, 29))),
                   "cloud - window": ((slice(100, 121), slice(445, 466)), (slice(100, 121), slice(403, 420)))}
        flat = (slice(120, 181), slice(5, 61))     # plain dark wall: any variation here is noise
        methods = {"original": gray, "global eq": eq_cv, "CLAHE 1.0": clahe_imgs[1.0],
                   "CLAHE 2.0": clahe_imgs[2.0], "CLAHE 4.0": clahe_imgs[4.0]}
        print("\nHidden-detail contrast (mean object - mean background) and noise (std on a plain dark wall):")
        print(f"  {'method':<11} {'lamp gap':>9} {'cloud gap':>10} {'noise std':>10}")
        for k, v in methods.items():
            gaps = [v[a].mean() - v[b].mean() for a, b in regions.values()]
            print(f"  {k:<11} {gaps[0]:>+9.1f} {gaps[1]:>+10.1f} {v[flat].std():>10.2f}")

        # Average color of the red ball: does the HUE survive?
        ball = np.zeros((h, w), np.uint8)
        cv2.circle(ball, (320, 340), 35, 255, -1)
        print("\nRed ball average color (B, G, R) and hue (OpenCV 0-179):")
        for name, im in {"original": img, "per-channel eq (wrong)": color_wrong,
                         "Y-only eq (right)": color_right, "CLAHE on L (right)": color_clahe}.items():
            mean_bgr = cv2.mean(im, mask=ball)[:3]
            hue = cv2.cvtColor(np.uint8([[mean_bgr]]), cv2.COLOR_BGR2HSV)[0, 0]
            print(f"  {name:<24} ({mean_bgr[0]:5.1f}, {mean_bgr[1]:5.1f}, {mean_bgr[2]:5.1f})  "
                  f"hue {int(hue[0]):>3}  saturation {int(hue[1]):>3}")

    # --- Figures ---
    save_histogram_gray(gray, OUT / "histogram_gray.png")
    save_histogram_color(img, OUT / "histogram_color.png")
    save_mapping(gray, lut, examples, OUT / "equalization_mapping.png")

    x0 = min(int(w * 66 / 640), w - 8)     # left edge of the faint lamp in the sample
    y0 = min(int(h * 196 / 420), h - 8)
    save_pixel_zoom(gray, {"Original gray": gray, "Global equalization": eq_cv,
                           "CLAHE clip 2.0": clahe_imgs[2.0]}, OUT / "pixel_zoom_equalization.png", x0, y0)
    p = gray[y0:y0 + 8, x0:x0 + 8]
    print(f"\nZoom patch at (x={x0}, y={y0}): original {p.min()}..{p.max()}, "
          f"equalized {eq_cv[y0:y0 + 8, x0:x0 + 8].min()}..{eq_cv[y0:y0 + 8, x0:x0 + 8].max()}, "
          f"CLAHE {clahe_imgs[2.0][y0:y0 + 8, x0:x0 + 8].min()}..{clahe_imgs[2.0][y0:y0 + 8, x0:x0 + 8].max()}")

    info = save_clahe_tiles(gray, clahe_imgs[2.0], OUT / "clahe_tile_zoom.png", x0, y0, 2.0)
    print(f"CLAHE tile {info['tile']} ({info['tile_size'][0]}x{info['tile_size'][1]} px): values "
          f"{info['tile_range'][0]}..{info['tile_range'][1]}, tallest bin {info['max_bin']:,} px at value "
          f"{info['max_bin_value']}, clip limit {info['limit']}, {info['excess']:,} px redistributed")
    print(f"  median value {info['median']}: plain tile equalization -> {info['eq_median']} "
          f"(slope {info['eq_slope']:.1f}), clipped -> {info['cl_median']} (slope {info['cl_slope']:.1f})")

    save_histograms_compare({"Original": gray, "Global equalization": eq_cv,
                             "CLAHE clip 2.0": clahe_imgs[2.0]}, OUT / "histograms_compare.png")

    # --- Summary grid ---
    panels = [("Original", img), ("Original gray", gray), ("Global equalization", eq_cv),
              ("CLAHE clip 1.0", clahe_imgs[1.0]), ("CLAHE clip 2.0", clahe_imgs[2.0]),
              ("CLAHE clip 4.0", clahe_imgs[4.0]), ("Color: B,G,R each (wrong)", color_wrong),
              ("Color: Y only (right)", color_right), ("Color: CLAHE on L", color_clahe)]
    fig, axes = plt.subplots(3, 3, figsize=(17, 13.5))
    for ax, (title, im) in zip(axes.flat, panels):
        ax.imshow(to_rgb(im), cmap="gray" if im.ndim == 2 else None, vmin=0, vmax=255)
        g_ = im if im.ndim == 2 else cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        ax.set_title(f"{title}\nmean {g_.mean():.0f}, std {g_.std():.0f}", fontsize=11)
        ax.axis("off")
    fig.suptitle("Day 04 - Histograms: equalization & CLAHE", fontsize=16)
    fig.tight_layout(rect=(0, 0, 1, 0.96), h_pad=3.0)
    fig.savefig(OUT / "day04_summary.png", dpi=85)
    plt.close(fig)

    print(f"\nSaved {len(results) + 8} images to {OUT}")


if __name__ == "__main__":
    main()
