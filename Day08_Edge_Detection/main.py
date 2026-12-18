"""
Day 08 - Edge Detection
=======================
Goal: find the edges in an image (places where brightness changes quickly)
with Sobel, Laplacian and Canny, and turn a photo into a pencil sketch.

What this script does:
  1. Loads an image (your own, or a generated scene: colored shapes, a very
     LOW-CONTRAST square, text and a little camera noise)
  2. Blurs it first (edge detectors hate noise)
  3. Sobel: computes the x-gradient Gx and y-gradient Gy, the gradient
     magnitude and the gradient direction. Sobel is re-built from scratch with
     NumPy and compared with cv2.Sobel (they match exactly)
  4. Laplacian: the 2nd derivative, on the noisy vs the blurred image
  5. Canny with low / medium / high thresholds, an "auto" threshold picked
     from the median, and Canny WITHOUT blurring, counting the edge pixels
  6. Pencil sketch effect ("color dodge" of the image with its blurred negative)
  7. Saves micro-detail images: an 8x8 patch with its gray values, Gx, Gy and
     magnitude; Canny's strong / weak / thin-line decision pixel by pixel;
     and a 1D profile across one edge

Usage:
  python Day08_Edge_Detection/main.py                  # generated sample image
  python Day08_Edge_Detection/main.py path/to/img.jpg  # your own image
"""

import sys
from pathlib import Path

import cv2
import numpy as np
import matplotlib

matplotlib.use("Agg")  # save figures to files; no window needed
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"

PATCH = 8                     # size of the zoomed patches
BLUR_KSIZE, BLUR_SIGMA = 5, 1.4   # the classic Canny pre-blur
CANNY_SETTINGS = {            # (low threshold, high threshold)
    "low": (20, 60),
    "medium": (50, 150),
    "high": (120, 250),
}
NOISE_SIGMA = 6               # camera-like noise added to the sample

# Sample-image geometry (used to place the zoomed patches)
RECT = (360, 100, 560, 300)   # dark blue rectangle x1, y1, x2, y2
FAINT = (400, 340, 520, 440)  # low-contrast square
FAINT_STEP = 24               # how much brighter the faint square is
CIRCLE = ((170, 170), 90)     # red circle center, radius
PROFILE_ROW = 200             # row used for the 1D edge profile

# The Sobel kernels (OpenCV's dx=1 / dy=1 with ksize=3)
SOBEL_X = np.array([[-1, 0, 1],
                    [-2, 0, 2],
                    [-1, 0, 1]], np.float64)
SOBEL_Y = SOBEL_X.T           # [[-1,-2,-1],[0,0,0],[1,2,1]]


# ----------------------------------------------------------------------------
# Input
# ----------------------------------------------------------------------------
def make_sample_image(width: int = 640, height: int = 480) -> np.ndarray:
    """A color scene with strong edges, one very faint edge, text and noise."""
    # Soft vertical gradient background (light blue-gray at the top, greener below)
    t = np.linspace(0, 1, height, dtype=np.float32)[:, None]
    top, bottom = np.array([225, 205, 180]), np.array([170, 190, 165])  # B, G, R
    bg = top + (bottom - top) * t[..., None]
    img = np.repeat(bg, width, axis=1).astype(np.float32)
    img = np.round(img).astype(np.uint8)

    cv2.circle(img, CIRCLE[0], CIRCLE[1], (50, 50, 210), -1)                      # red
    cv2.rectangle(img, RECT[:2], RECT[2:], (120, 60, 30), -1)                     # dark blue
    tri = np.array([[110, 445], [215, 300], [320, 445]], np.int32)
    cv2.fillPoly(img, [tri], (60, 160, 60))                                       # green
    x1, y1, x2, y2 = FAINT                                                        # barely visible
    img[y1:y2, x1:x2] = np.clip(img[y1:y2, x1:x2].astype(int) + FAINT_STEP, 0, 255)
    cv2.putText(img, "Day 08", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3)

    # A little noise, like a real camera (seeded so every run is identical)
    rng = np.random.default_rng(8)
    noise = rng.normal(0, NOISE_SIGMA, img.shape)
    return np.clip(img + noise, 0, 255).astype(np.uint8)


def load_image(argv: list[str]) -> tuple[np.ndarray, bool]:
    if len(argv) > 1:
        img = cv2.imread(argv[1])  # OpenCV loads as BGR!
        if img is None:
            sys.exit(f"Could not read image: {argv[1]}")
        return img, False
    sample = make_sample_image()
    cv2.imwrite(str(HERE / "sample.png"), sample)
    return sample, True


# ----------------------------------------------------------------------------
# From scratch
# ----------------------------------------------------------------------------
def sobel_numpy(gray: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """3x3 Sobel with plain NumPy.

    Output pixel = sum(kernel * 3x3 neighbourhood). The border is padded the same
    way OpenCV does by default (BORDER_REFLECT_101 = NumPy's mode="reflect").
    """
    g = gray.astype(np.float64)
    p = np.pad(g, 1, mode="reflect")
    h, w = g.shape
    out = np.zeros_like(g)
    for dy in range(3):
        for dx in range(3):
            out += kernel[dy, dx] * p[dy:dy + h, dx:dx + w]
    return out


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def to_display(values: np.ndarray, max_value: float) -> np.ndarray:
    """Map |values| to 0..255 so an edge image can be saved as a PNG."""
    return np.clip(np.abs(values) * 255.0 / max_value, 0, 255).astype(np.uint8)


def direction_image(gx: np.ndarray, gy: np.ndarray, mag: np.ndarray) -> np.ndarray:
    """Color = direction of the gradient, brightness = edge strength. Adds a color key."""
    angle = cv2.phase(gx, gy, angleInDegrees=True)          # 0..360
    hsv = np.zeros((*gx.shape, 3), np.uint8)
    hsv[..., 0] = (angle / 2).astype(np.uint8)              # OpenCV hue is 0..179
    hsv[..., 1] = 255
    hsv[..., 2] = to_display(mag, np.percentile(mag, 99.5))
    # Color wheel key in the bottom-right corner
    h, w = gx.shape
    r = max(12, min(h, w) // 12)
    cy, cx = h - r - 8, w - r - 8
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    inside = xx ** 2 + yy ** 2 <= r ** 2
    wheel_angle = (np.degrees(np.arctan2(yy, xx)) % 360) / 2
    region = hsv[cy - r:cy + r + 1, cx - r:cx + r + 1]
    region[inside] = np.stack([wheel_angle[inside].astype(np.uint8),
                               np.full(inside.sum(), 255, np.uint8),
                               np.full(inside.sum(), 255, np.uint8)], axis=1)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def pick_patch(mag: np.ndarray, use_sample: bool, sample_xy: tuple[int, int]) -> tuple[int, int]:
    """Top-left corner of an 8x8 patch: fixed for the sample, strongest edge otherwise."""
    h, w = mag.shape
    if use_sample:
        x0, y0 = sample_xy
    else:
        y, x = np.unravel_index(np.argmax(mag), mag.shape)
        x0, y0 = x - PATCH // 2, y - PATCH // 2
    return int(np.clip(x0, 0, w - PATCH)), int(np.clip(y0, 0, h - PATCH))


def show_patch(ax, patch: np.ndarray, title: str, fmt: str = "{:.0f}", cmap: str = "gray",
               vmin=None, vmax=None, fontsize: int = 9, rgb=None) -> None:
    """Draw a small patch with its numeric value written on every pixel."""
    vmin = patch.min() if vmin is None else vmin
    vmax = patch.max() if vmax is None else vmax
    if rgb is not None:
        ax.imshow(rgb, interpolation="nearest")
    else:
        ax.imshow(patch, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
    span = (vmax - vmin) or 1
    for (yy, xx), v in np.ndenumerate(patch):
        if rgb is not None:
            light = rgb[yy, xx].mean() > 140
        else:
            light = (v - vmin) / span > 0.55 if cmap == "gray" else abs(v - (vmin + vmax) / 2) < span * 0.3
        ax.text(xx, yy, fmt.format(v), ha="center", va="center", fontsize=fontsize,
                color="black" if light else "white")
    ax.set_title(title, fontsize=11)
    ax.set_xticks(range(patch.shape[1]))
    ax.set_yticks(range(patch.shape[0]))
    ax.set_xlabel("x (column)")
    ax.set_ylabel("y (row)")


def full_with_box(ax, img_bgr: np.ndarray, x0: int, y0: int, title: str) -> None:
    ax.imshow(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    ax.add_patch(Rectangle((x0 - 2, y0 - 2), PATCH + 3, PATCH + 3, fill=False, edgecolor="red", linewidth=2))
    ax.set_title(title, fontsize=11)
    ax.axis("off")


# ----------------------------------------------------------------------------
# Micro-detail figures
# ----------------------------------------------------------------------------
def save_gradient_zoom(img, blur, gx, gy, mag, x0, y0, path: Path) -> dict:
    """8x8 patch: gray values, Gx, Gy, magnitude + one Gx value worked out by hand."""
    sl = np.s_[y0:y0 + PATCH, x0:x0 + PATCH]
    p_gray, p_gx, p_gy, p_mag = blur[sl].astype(int), gx[sl], gy[sl], mag[sl]

    # Worked example: the pixel with the biggest |Gx| inside the patch
    wy, wx = np.unravel_index(np.argmax(np.abs(p_gx)), p_gx.shape)
    Y, X = y0 + wy, x0 + wx
    hood = blur[Y - 1:Y + 2, X - 1:X + 2].astype(int)
    gx_hand = int((hood * SOBEL_X).sum())

    fig, axes = plt.subplots(2, 3, figsize=(19, 12.5))
    full_with_box(axes[0, 0], img, x0, y0, f"Full image - red box = {PATCH}x{PATCH} patch at (x={x0}, y={y0})")
    show_patch(axes[0, 1], p_gray, "Blurred gray values (0-255)", vmin=0, vmax=255)

    # Worked example text
    ax = axes[0, 2]
    ax.axis("off")
    rows = "\n".join("  ".join(f"{v:4d}" for v in r) for r in hood)
    krows = "\n".join("  ".join(f"{int(v):3d}" for v in r) for r in SOBEL_X)
    # Only the 6 non-zero kernel weights matter (the middle column is 0)
    terms = [f"({int(k)})({v})" for k, v in zip(SOBEL_X.ravel(), hood.ravel()) if k != 0]
    ax.text(0.0, 1.0,
            f"Worked example: Gx at patch pixel (x={wx}, y={wy})\n"
            f"= image pixel (x={X}, y={Y})\n\n"
            f"3x3 neighbourhood:\n{rows}\n\n"
            f"Sobel-x kernel:\n{krows}\n\n"
            f"Gx = sum(kernel x neighbourhood)\n"
            f"   = {' + '.join(terms[:3])}\n"
            f"   + {' + '.join(terms[3:])}\n"
            f"   = {gx_hand}   (cv2.Sobel says {int(gx[Y, X])})\n\n"
            f"Magnitude = sqrt(Gx^2 + Gy^2)\n"
            f"  = sqrt({int(gx[Y, X])}^2 + {int(gy[Y, X])}^2) = {mag[Y, X]:.0f}",
            family="monospace", fontsize=10.5, va="top")

    lim = max(np.abs(p_gx).max(), np.abs(p_gy).max(), 1)
    show_patch(axes[1, 0], p_gx, "Gx (Sobel x): + = brighter to the RIGHT", cmap="RdBu_r", vmin=-lim, vmax=lim, fontsize=8)
    show_patch(axes[1, 1], p_gy, "Gy (Sobel y): + = brighter BELOW", cmap="RdBu_r", vmin=-lim, vmax=lim, fontsize=8)
    show_patch(axes[1, 2], p_mag, "Magnitude sqrt(Gx^2+Gy^2)", vmin=0, vmax=max(p_mag.max(), 1), fontsize=8)
    axes[1, 0].add_patch(Rectangle((wx - 0.5, wy - 0.5), 1, 1, fill=False, edgecolor="lime", linewidth=2.5))

    fig.suptitle("Micro detail: Sobel turns brightness CHANGES into numbers (corner of the dark rectangle)", fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=100)
    plt.close(fig)
    return {"x": X, "y": Y, "hood": hood, "gx_hand": gx_hand, "gx_cv": int(gx[Y, X]),
            "gy_cv": int(gy[Y, X]), "mag": float(mag[Y, X])}


def save_canny_zoom(img, blur, canny, low, high, x0, y0, path: Path) -> dict:
    """Canny's decision for every pixel of an 8x8 patch: strong / weak / none -> thin line."""
    gx = cv2.Sobel(blur, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(blur, cv2.CV_64F, 0, 1, ksize=3)
    l1 = np.abs(gx) + np.abs(gy)     # Canny's default gradient (L1 = |Gx| + |Gy|)
    sl = np.s_[y0:y0 + PATCH, x0:x0 + PATCH]
    p_l1, p_canny = l1[sl], canny[sl]

    cat = np.zeros((PATCH, PATCH, 3), np.uint8)       # black = below low
    cat[(p_l1 >= low) & (p_l1 < high)] = (120, 120, 120)  # gray = weak
    cat[p_l1 >= high] = (255, 255, 255)              # white = strong

    fig, axes = plt.subplots(1, 3, figsize=(20, 8))
    full_with_box(axes[0], img, x0, y0, f"Red box = {PATCH}x{PATCH} patch at (x={x0}, y={y0})")
    show_patch(axes[1], p_l1, f"Gradient |Gx|+|Gy|: white >= {high} strong,\ngray {low}-{high - 1} weak, black < {low}",
               rgb=cat, fontsize=8)
    show_patch(axes[2], p_canny, "Canny output: only the thin ridge survives (0 / 255)", vmin=0, vmax=255)
    fig.suptitle("Micro detail: Canny keeps ONE pixel across the edge (non-maximum suppression)", fontsize=15)
    fig.tight_layout(rect=(0, 0.01, 1, 0.93))
    fig.savefig(path, dpi=100)
    plt.close(fig)
    return {"strong": int((p_l1 >= high).sum()), "weak": int(((p_l1 >= low) & (p_l1 < high)).sum()),
            "kept": int((p_canny > 0).sum()), "max": float(p_l1.max())}


def save_edge_profile(blur, gx, lap, row: int, x_from: int, x_to: int, path: Path) -> dict:
    """One row across an edge: brightness, 1st derivative (Sobel) and 2nd derivative (Laplacian)."""
    xs = np.arange(x_from, x_to)
    inten = blur[row, x_from:x_to].astype(float)
    d1 = gx[row, x_from:x_to]
    d2 = lap[row, x_from:x_to]
    peak_x = int(xs[np.argmax(np.abs(d1))])
    # zero crossing of the Laplacian = where it changes sign near the peak
    sign_change = np.where(np.diff(np.sign(d2)) != 0)[0]
    zc = int(xs[sign_change[np.argmin(np.abs(xs[sign_change] - peak_x))]]) if len(sign_change) else peak_x

    fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True)
    axes[0].plot(xs, inten, "k-o", markersize=3)
    axes[0].set_ylabel("brightness")
    axes[0].set_title(f"Row y={row}: brightness steps from {inten[:5].mean():.0f} to {inten[-5:].mean():.0f} (blurred)")
    axes[1].plot(xs, d1, "tab:blue", marker="o", markersize=3)
    axes[1].axhline(0, color="gray", linewidth=0.8)
    axes[1].set_ylabel("Sobel Gx")
    axes[1].set_title(f"1st derivative: a PEAK at the edge (x={peak_x}, Gx={d1[np.argmax(np.abs(d1))]:.0f})")
    axes[2].plot(xs, d2, "tab:red", marker="o", markersize=3)
    axes[2].axhline(0, color="gray", linewidth=0.8)
    axes[2].set_ylabel("Laplacian")
    axes[2].set_title(f"2nd derivative: crosses ZERO at the edge (between x={zc} and x={zc + 1})")
    axes[2].set_xlabel("x (column)")
    for ax in axes:
        ax.axvline(peak_x, color="green", linestyle="--", linewidth=1)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)
    return {"peak_x": peak_x, "peak": float(d1[np.argmax(np.abs(d1))]), "zc": zc,
            "left": float(inten[:5].mean()), "right": float(inten[-5:].mean())}


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main() -> None:
    OUT.mkdir(exist_ok=True)
    img, use_sample = load_image(sys.argv)
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    saved = []

    def save(name: str, im: np.ndarray) -> None:
        cv2.imwrite(str(OUT / f"{name}.png"), im)
        saved.append(name)

    print("\n--- Input ---")
    print(f"image shape={img.shape}  gray shape={gray.shape}  dtype={gray.dtype}  "
          f"gray mean={gray.mean():.1f}")

    # --- 1. Blur first: derivatives amplify noise ---------------------------------
    blur = cv2.GaussianBlur(gray, (BLUR_KSIZE, BLUR_KSIZE), BLUR_SIGMA)
    save("gray", gray)
    save("blurred", blur)
    # A flat background area (no edges) shows how much noise there is
    flat = np.s_[400:470, 545:630] if use_sample else np.s_[0:h, 0:w]
    r = min(PROFILE_ROW, h - 1)
    print("\n--- Blur ---")
    print(f"flat background std: gray {gray[flat].std():.2f} -> blurred {blur[flat].std():.2f}")
    print(f"row {r}, x=345..349: gray {gray[r, 345:350].tolist()} -> blurred {blur[r, 345:350].tolist()}")

    # --- 2. Sobel gradients -------------------------------------------------------
    gx = cv2.Sobel(blur, cv2.CV_64F, 1, 0, ksize=3)   # CV_64F keeps negative values!
    gy = cv2.Sobel(blur, cv2.CV_64F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)                        # sqrt(gx^2 + gy^2)

    gx_np = sobel_numpy(blur, SOBEL_X)
    gy_np = sobel_numpy(blur, SOBEL_Y)
    mag_np = np.sqrt(gx_np ** 2 + gy_np ** 2)
    print("\n--- Sobel ---")
    print(f"Gx range [{gx.min():.0f}, {gx.max():.0f}]   Gy range [{gy.min():.0f}, {gy.max():.0f}]   "
          f"magnitude max {mag.max():.1f}")
    print(f"NumPy Sobel vs cv2.Sobel: max |diff| Gx = {np.abs(gx - gx_np).max():.6f}, "
          f"Gy = {np.abs(gy - gy_np).max():.6f}, magnitude = {np.abs(mag - mag_np).max():.6f}")

    disp_max = np.percentile(mag, 99.5)                # one scale for all three pictures
    save("sobel_x", to_display(gx, disp_max))
    save("sobel_y", to_display(gy, disp_max))
    save("gradient_magnitude", to_display(mag, disp_max))
    save("gradient_direction", direction_image(gx, gy, mag))
    print(f"display scale: |value| {disp_max:.1f} -> 255 (99.5th percentile of the magnitude)")

    # --- 3. Laplacian: noisy vs blurred -------------------------------------------
    lap_noisy = cv2.Laplacian(gray, cv2.CV_64F)        # kernel [[0,1,0],[1,-4,1],[0,1,0]]
    lap_blur = cv2.Laplacian(blur, cv2.CV_64F)
    lap_gain = 4.0
    save("laplacian_noisy", np.clip(np.abs(lap_noisy) * lap_gain, 0, 255).astype(np.uint8))
    save("laplacian_blurred", np.clip(np.abs(lap_blur) * lap_gain, 0, 255).astype(np.uint8))
    print("\n--- Laplacian (2nd derivative) ---")
    print(f"flat background std: gray {gray[flat].std():.2f} | Laplacian on noisy {lap_noisy[flat].std():.2f} "
          f"| Laplacian on blurred {lap_blur[flat].std():.2f}")

    # --- 4. Canny -----------------------------------------------------------------
    print("\n--- Canny (on the blurred image) ---")
    cannies = {}
    for name, (lo, hi) in CANNY_SETTINGS.items():
        edges = cv2.Canny(blur, lo, hi)
        cannies[name] = edges
        n = int((edges > 0).sum())
        faint = int((edges[FAINT[1] - 3:FAINT[3] + 3, FAINT[0] - 3:FAINT[2] + 3] > 0).sum()) if use_sample else -1
        extra = f"   faint-square edge pixels {faint:5,d}" if use_sample else ""
        print(f"{name:<7} low={lo:3d} high={hi:3d}  edge pixels {n:6,d} ({100 * n / edges.size:.2f} %){extra}")
        save(f"canny_{name}", edges)

    med = float(np.median(blur))
    auto_lo, auto_hi = int(max(0, 0.67 * med)), int(min(255, 1.33 * med))
    canny_auto = cv2.Canny(blur, auto_lo, auto_hi)
    print(f"auto    median={med:.0f} -> low={auto_lo} high={auto_hi}  edge pixels {(canny_auto > 0).sum():6,d} "
          f"({100 * (canny_auto > 0).mean():.2f} %)")
    save("canny_auto", canny_auto)

    lo, hi = CANNY_SETTINGS["medium"]
    canny_noblur = cv2.Canny(gray, lo, hi)
    print(f"medium WITHOUT blur  edge pixels {(canny_noblur > 0).sum():6,d} "
          f"({100 * (canny_noblur > 0).mean():.2f} %)  <- noise makes fake edges")
    save("canny_no_blur", canny_noblur)

    # --- 5. Pencil sketch -----------------------------------------------------------
    inv = 255 - gray
    inv_blur = cv2.GaussianBlur(inv, (21, 21), 0)
    sketch = cv2.divide(gray, 255 - inv_blur, scale=256)   # "color dodge" blend
    edge_sketch = 255 - cv2.Canny(blur, lo, hi)            # black lines on white paper
    save("pencil_sketch", sketch)
    save("edge_sketch", edge_sketch)
    print("\n--- Pencil sketch ---")
    print(f"sketch mean {sketch.mean():.1f} (paper is white), pixels darker than 200: "
          f"{100 * (sketch < 200).mean():.2f} %")

    # --- 6. Micro details -----------------------------------------------------------
    print("\n--- Micro details ---")
    gx0, gy0 = pick_patch(mag, use_sample, (RECT[0] - 4, RECT[1] - 4))
    g = save_gradient_zoom(img, blur, gx, gy, mag, gx0, gy0, OUT / "pixel_zoom_gradients.png")
    print(f"gradient patch at (x={gx0}, y={gy0}); worked pixel (x={g['x']}, y={g['y']})")
    print(f"  neighbourhood rows: {g['hood'].tolist()}")
    print(f"  Gx by hand = {g['gx_hand']}, cv2 Gx = {g['gx_cv']}, Gy = {g['gy_cv']}, magnitude = {g['mag']:.1f}")

    d = int(CIRCLE[1] / np.sqrt(2))
    cx0, cy0 = pick_patch(mag, use_sample, (CIRCLE[0][0] + d - PATCH // 2, CIRCLE[0][1] - d - PATCH // 2))
    c = save_canny_zoom(img, blur, cannies["medium"], lo, hi, cx0, cy0, OUT / "pixel_zoom_canny.png")
    print(f"canny patch at (x={cx0}, y={cy0}): max |Gx|+|Gy| {c['max']:.0f}, strong {c['strong']}, "
          f"weak {c['weak']} -> Canny keeps {c['kept']} of 64 pixels")

    if use_sample:
        row, x_from, x_to = PROFILE_ROW, RECT[0] - 15, RECT[0] + 15
    else:
        row = h // 2
        x_peak = int(np.argmax(np.abs(gx[row])))
        x_from, x_to = max(0, x_peak - 15), min(w, x_peak + 15)
    p = save_edge_profile(blur, gx, lap_blur, row, x_from, x_to, OUT / "edge_profile.png")
    print(f"profile row {row}: brightness {p['left']:.0f} -> {p['right']:.0f}, Sobel peak Gx={p['peak']:.0f} "
          f"at x={p['peak_x']}, Laplacian zero crossing between x={p['zc']} and {p['zc'] + 1}")

    # --- 7. Summary grid --------------------------------------------------------------
    panels = [
        ("Original", cv2.cvtColor(img, cv2.COLOR_BGR2RGB)),
        ("Blurred gray", blur),
        ("Sobel X  |Gx|", to_display(gx, disp_max)),
        ("Sobel Y  |Gy|", to_display(gy, disp_max)),
        ("Gradient magnitude", to_display(mag, disp_max)),
        ("Gradient direction", cv2.cvtColor(direction_image(gx, gy, mag), cv2.COLOR_BGR2RGB)),
        ("Laplacian (noisy input)", np.clip(np.abs(lap_noisy) * lap_gain, 0, 255).astype(np.uint8)),
        ("Laplacian (blurred input)", np.clip(np.abs(lap_blur) * lap_gain, 0, 255).astype(np.uint8)),
        ("Canny without blur", canny_noblur),
        (f"Canny low {CANNY_SETTINGS['low']}", cannies["low"]),
        (f"Canny medium {CANNY_SETTINGS['medium']}", cannies["medium"]),
        (f"Canny high {CANNY_SETTINGS['high']}", cannies["high"]),
        (f"Canny auto ({auto_lo}, {auto_hi})", canny_auto),
        ("Pencil sketch", sketch),
        ("Edge sketch (inverted Canny)", edge_sketch),
    ]
    fig, axes = plt.subplots(3, 5, figsize=(22, 12.5))
    for ax, (title, im) in zip(axes.flat, panels):
        ax.imshow(im, cmap="gray" if im.ndim == 2 else None, vmin=0, vmax=255)
        ax.set_title(title, fontsize=12)
        ax.axis("off")
    fig.suptitle("Day 08 - Edge Detection", fontsize=18)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(OUT / "day08_summary.png", dpi=90)
    plt.close(fig)

    print(f"\nSaved {len(saved) + 4} images to {OUT}")


if __name__ == "__main__":
    main()
