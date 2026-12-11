"""
Day 02 - Pixels & Color Spaces
==============================
Goal: understand that the same color can be described in different ways
(BGR, HSV, LAB), and use the right one to pick out objects by their color.

What this script does:
  1. Loads an image (your own, or a generated sample with colored shapes and
     a shadow that darkens the right side)
  2. Converts BGR -> HSV and BGR -> LAB and saves every channel
  3. Re-implements BGR -> HSV with plain NumPy and compares it to OpenCV
  4. Tries to find the RED objects two ways:
       a) a naive BGR rule  (R > 150 and G < 100 and B < 100)
       b) an HSV hue range  (hue near 0 or near 180, enough saturation)
     and shows why HSV wins when there is a shadow
  5. Labels every pixel as red / yellow / green / blue using hue ranges
  6. Saves micro-detail images: an 8x8 pixel patch with BGR, HSV and mask
     values written on every pixel, a lit-vs-shadow comparison and a hue histogram

Usage:
  python Day02_Color_Spaces/main.py                  # uses a generated sample image
  python Day02_Color_Spaces/main.py path/to/img.jpg  # uses your own image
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

# Hue ranges in OpenCV units (hue goes 0-179, i.e. degrees / 2).
# Red sits at BOTH ends of the hue circle, so it needs two ranges.
COLOR_RANGES = {
    "red":    [(0, 10), (170, 179)],
    "yellow": [(20, 35)],
    "green":  [(40, 85)],
    "blue":   [(95, 130)],
}
MIN_SAT, MIN_VAL = 100, 40          # ignore grayish (low S) and very dark (low V) pixels
DISPLAY_RGB = {"red": (230, 40, 40), "yellow": (240, 220, 40),
               "green": (40, 180, 60), "blue": (40, 90, 230)}

# Where the two red balls are in the sample image (used for the lit vs shadow demo)
LIT_BALL = ((130, 140), 60)      # (center x, y), radius
SHADOW_BALL = ((520, 300), 55)


def make_sample_image(width: int = 640, height: int = 420) -> np.ndarray:
    """Colored shapes on a pale table, with a shadow that darkens the right side."""
    img = np.full((height, width, 3), (175, 195, 185), dtype=np.uint8)  # pale gray-green (BGR)

    cv2.circle(img, *LIT_BALL, (50, 30, 220), -1)        # red ball (bluish red, hue ~177)
    cv2.circle(img, *SHADOW_BALL, (35, 45, 215), -1)     # red ball (orange-ish red, hue ~2)
    cv2.rectangle(img, (230, 250), (330, 350), (40, 210, 230), -1)   # yellow square
    tri = np.array([[380, 60], [320, 190], [440, 190]], np.int32)
    cv2.fillPoly(img, [tri], (60, 170, 50))                           # green triangle
    cv2.circle(img, (560, 110), 50, (200, 110, 30), -1)               # blue ball

    # Lighting: full brightness on the left, only 40% on the right (a "shadow")
    light = np.linspace(1.0, 0.4, width, dtype=np.float32)[None, :, None]
    img = img.astype(np.float32) * light

    # A little camera noise so values are not perfectly flat
    rng = np.random.default_rng(2)
    img += rng.normal(0, 4, img.shape)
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


def bgr_to_hsv_numpy(img: np.ndarray) -> np.ndarray:
    """BGR -> HSV written by hand, using OpenCV's 8-bit convention.

    V = max(R, G, B)
    S = (V - min) / V * 255
    H = angle on the color wheel (0-360 degrees), stored as H / 2 so it fits in 0-179
    """
    f = img.astype(np.float32)
    b, g, r = f[..., 0], f[..., 1], f[..., 2]
    v = f.max(axis=2)
    mn = f.min(axis=2)
    diff = v - mn

    s = np.where(v > 0, diff / np.maximum(v, 1e-6) * 255, 0)

    safe = np.maximum(diff, 1e-6)  # avoid dividing by zero for gray pixels
    h = np.where(v == r, 60 * (g - b) / safe,
        np.where(v == g, 120 + 60 * (b - r) / safe,
                         240 + 60 * (r - g) / safe))
    h = np.where(diff == 0, 0, h)          # gray pixels have no hue -> 0
    h = np.where(h < 0, h + 360, h)        # keep the angle positive
    h = np.round(h / 2) % 180              # degrees -> OpenCV units 0..179

    return np.dstack([h, np.round(s), v]).astype(np.uint8)


def hue_mask(hsv: np.ndarray, ranges: list[tuple[int, int]]) -> np.ndarray:
    """0/255 mask of pixels whose hue is in any of the ranges (and are colorful enough)."""
    mask = np.zeros(hsv.shape[:2], np.uint8)
    for lo, hi in ranges:
        mask |= cv2.inRange(hsv, (lo, MIN_SAT, MIN_VAL), (hi, 255, 255))
    return mask


def count_blobs(mask: np.ndarray, min_area: int = 200) -> list[int]:
    """Count connected white regions bigger than min_area. Returns their areas."""
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    return [int(a) for a in stats[1:, cv2.CC_STAT_AREA] if a >= min_area]


def ball_stats(img: np.ndarray, hsv: np.ndarray, ball) -> tuple[np.ndarray, np.ndarray]:
    """Mean BGR and mean HSV inside a circle (shrunk a bit to avoid the edge)."""
    (cx, cy), r = ball
    m = np.zeros(img.shape[:2], np.uint8)
    cv2.circle(m, (cx, cy), int(r * 0.8), 255, -1)
    bgr = np.array(cv2.mean(img, mask=m)[:3])
    # Hue is circular (178 and 2 are neighbours), so average it as an angle
    hue = hsv[..., 0][m > 0].astype(np.float32) * 2 * np.pi / 180
    mean_h = (np.degrees(np.arctan2(np.sin(hue).mean(), np.cos(hue).mean())) / 2) % 180
    s_mean, v_mean = cv2.mean(hsv, mask=m)[1:3]
    return bgr, np.array([mean_h, s_mean, v_mean])


def to_rgb(img: np.ndarray) -> np.ndarray:
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def save_pixel_zoom(img, hsv, mask_rgb, mask_hsv, path: Path, x0: int, y0: int, size: int = 8) -> None:
    """8x8 patch: BGR values, HSV values and both masks written on every pixel."""
    sl = (slice(y0, y0 + size), slice(x0, x0 + size))
    patch_rgb = cv2.cvtColor(img[sl], cv2.COLOR_BGR2RGB)
    patch_hsv = hsv[sl]
    patch_gray = cv2.cvtColor(img[sl], cv2.COLOR_BGR2GRAY)

    fig, axes = plt.subplots(2, 2, figsize=(15, 14))
    ax_full, ax_rgb, ax_hsv, ax_mask = axes.flat

    # 1) Where the patch is
    full = to_rgb(img).copy()
    cv2.rectangle(full, (x0 - 3, y0 - 3), (x0 + size + 2, y0 + size + 2), (255, 0, 0), 2)
    ax_full.imshow(full)
    ax_full.set_title(f"Full image - red box = {size}x{size} patch at (x={x0}, y={y0})\n"
                      "edge of the red ball that is IN SHADOW")

    # 2) R, G, B values
    ax_rgb.imshow(patch_rgb, interpolation="nearest")
    ax_rgb.set_title("Color patch: R / G / B of each pixel")
    for (yy, xx), gv in np.ndenumerate(patch_gray):
        r, g, b = (int(v) for v in patch_rgb[yy, xx])
        ax_rgb.text(xx, yy, f"R{r}\nG{g}\nB{b}", ha="center", va="center", fontsize=8,
                    color="black" if gv > 110 else "white")

    # 3) H, S, V values (background colored by the pixel itself so you can compare)
    ax_hsv.imshow(patch_rgb, interpolation="nearest")
    ax_hsv.set_title("Same patch: H / S / V of each pixel\n(red ball: H near 0 or 179, S high)")
    for (yy, xx), gv in np.ndenumerate(patch_gray):
        h, s, v = (int(x) for x in patch_hsv[yy, xx])
        ax_hsv.text(xx, yy, f"H{h}\nS{s}\nV{v}", ha="center", va="center", fontsize=8,
                    color="black" if gv > 110 else "white")

    # 4) Masks: naive BGR rule vs HSV rule
    both = np.where(mask_hsv[sl] > 0, 2, 0) + np.where(mask_rgb[sl] > 0, 1, 0)
    ax_mask.imshow(mask_hsv[sl], cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    ax_mask.set_title("Masks: top = HSV mask, bottom = naive BGR mask\n(255 = 'this is red')")
    for (yy, xx), val in np.ndenumerate(both):
        hv, rv = int(mask_hsv[sl][yy, xx]), int(mask_rgb[sl][yy, xx])
        ax_mask.text(xx, yy, f"{hv}\n{rv}", ha="center", va="center", fontsize=9,
                     color="black" if hv > 0 else "white")

    for ax in (ax_rgb, ax_hsv, ax_mask):
        ax.set_xticks(range(size))
        ax.set_yticks(range(size))
        ax.set_xlabel("x (column)")
        ax.set_ylabel("y (row)")
    fig.suptitle("Micro detail: the same pixels in BGR and HSV", fontsize=16)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=100)
    plt.close(fig)


def save_lit_vs_shadow(lit_bgr, lit_hsv, sh_bgr, sh_hsv, path: Path) -> None:
    """Bar chart: how much each channel changes when the red ball is in shadow."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.8))
    x = np.arange(3)
    w = 0.38
    for ax, lit, sh, names, title in [
        (a1, lit_bgr[::-1], sh_bgr[::-1], ["R", "G", "B"], "RGB: every channel drops in the shadow"),
        (a2, lit_hsv, sh_hsv, ["H", "S", "V"], "HSV: only V (brightness) drops"),
    ]:
        b1 = ax.bar(x - w / 2, lit, w, label="lit red ball (left)", color="tab:red")
        b2 = ax.bar(x + w / 2, sh, w, label="shadow red ball (right)", color="tab:gray")
        for bars in (b1, b2):
            for bar in bars:
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 3,
                        f"{bar.get_height():.0f}", ha="center", fontsize=9)
        ax.set_xticks(x, names)
        ax.set_ylim(0, 290)
        ax.set_title(title)
        ax.legend(loc="upper right", fontsize=9)
    gap = abs(lit_hsv[0] - sh_hsv[0])
    gap = min(gap, 180 - gap)  # hue is a circle: 177 -> 179 -> 0 -> 2 is only 5 steps
    a2.text(-0.35, 255, f"Hue looks different ({lit_hsv[0]:.0f} vs {sh_hsv[0]:.0f}) but hue is a circle:\n"
            f"they are only {gap:.0f} steps apart - both are red", fontsize=8.5, va="top")
    fig.suptitle("Mean values inside the two red balls", fontsize=14)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def save_hue_histogram(hsv: np.ndarray, path: Path) -> None:
    """How many colorful pixels have each hue, with the color ranges shaded."""
    colorful = (hsv[..., 1] >= MIN_SAT) & (hsv[..., 2] >= MIN_VAL)
    hist = np.bincount(hsv[..., 0][colorful], minlength=180)
    all_hist = np.bincount(hsv[..., 0].ravel(), minlength=180)

    fig, ax = plt.subplots(figsize=(11, 4.6))
    for name, ranges in COLOR_RANGES.items():
        for lo, hi in ranges:
            ax.axvspan(lo, hi + 1, color=np.array(DISPLAY_RGB[name]) / 255, alpha=0.18)
    ax.bar(np.arange(180), all_hist, width=1, color="lightgray", label="all pixels")
    ax.bar(np.arange(180), hist, width=1, color="black", label=f"colorful pixels (S>={MIN_SAT}, V>={MIN_VAL})")

    # The pale background makes one huge gray spike; cap the axis so the objects show
    cap = hist.max() * 1.5
    ax.set_ylim(0, cap)
    peak = int(all_hist.argmax())
    if all_hist[peak] > cap:
        ax.annotate(f"background spike: {all_hist[peak]:,} px at H={peak}\n(gray table, low saturation)",
                    xy=(peak, cap * 0.97), xytext=(92, cap * 0.5),
                    arrowprops={"arrowstyle": "->"}, fontsize=9)
    ax.set_xlim(0, 180)
    ax.set_xlabel("Hue (OpenCV units 0-179 = degrees / 2)")
    ax.set_ylabel("Number of pixels")
    ax.set_title("Hue histogram - shaded bands = ranges used for red / yellow / green / blue")
    ax.legend(loc="upper left", bbox_to_anchor=(0.6, 0.98))
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    img = load_image(sys.argv)
    h, w = img.shape[:2]
    print(f"\nImage shape: {img.shape}  dtype={img.dtype}")

    # --- 1. Color space conversions ---
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    H, S, V = cv2.split(hsv)
    L, A, B = cv2.split(lab)

    print("\n--- Channel ranges (min / max / mean) ---")
    for name, ch in [("H", H), ("S", S), ("V", V), ("L", L), ("a", A), ("b", B)]:
        print(f"{name}: min={ch.min():3d}  max={ch.max():3d}  mean={ch.mean():6.1f}")

    # Pure hue: keep H, force S and V to max -> shows "which color" each pixel is
    hue_only = cv2.cvtColor(cv2.merge([H, np.full_like(S, 255), np.full_like(V, 255)]),
                            cv2.COLOR_HSV2BGR)

    # --- 2. HSV from scratch vs OpenCV ---
    hsv_np = bgr_to_hsv_numpy(img)
    dh = np.abs(hsv_np[..., 0].astype(int) - H.astype(int))
    dh = np.minimum(dh, 180 - dh)  # hue wraps around: 179 vs 0 is a difference of 1
    ds = np.abs(hsv_np[..., 1].astype(int) - S.astype(int))
    dv = np.abs(hsv_np[..., 2].astype(int) - V.astype(int))
    print("\n--- NumPy HSV vs cv2.cvtColor ---")
    print(f"max |diff|  H={dh.max()}  S={ds.max()}  V={dv.max()}")
    print(f"pixels identical in all 3 channels: {np.mean((dh == 0) & (ds == 0) & (dv == 0)) * 100:.2f}%")
    print(f"pixels within 1 in all 3 channels:  {np.mean((dh <= 1) & (ds <= 1) & (dv <= 1)) * 100:.2f}%")

    # --- 3. Find red objects: naive BGR rule vs HSV range ---
    b_, g_, r_ = cv2.split(img)
    mask_rgb = (((r_ > 150) & (g_ < 100) & (b_ < 100)) * 255).astype(np.uint8)
    mask_red = hue_mask(hsv, COLOR_RANGES["red"])
    red_objects = cv2.bitwise_and(img, img, mask=mask_red)

    blobs_rgb, blobs_hsv = count_blobs(mask_rgb), count_blobs(mask_red)
    print("\n--- Finding RED objects ---")
    print(f"Naive BGR rule (R>150, G<100, B<100): {cv2.countNonZero(mask_rgb):6,} px, "
          f"{len(blobs_rgb)} object(s) {blobs_rgb}")
    print(f"HSV rule (H 0-10 or 170-179, S>={MIN_SAT}, V>={MIN_VAL}): {cv2.countNonZero(mask_red):6,} px, "
          f"{len(blobs_hsv)} object(s) {blobs_hsv}")

    # --- 4. Lit vs shadow (only meaningful for the generated sample) ---
    lit_bgr, lit_hsv = ball_stats(img, hsv, LIT_BALL)
    sh_bgr, sh_hsv = ball_stats(img, hsv, SHADOW_BALL)
    print("\n--- Red ball: lit (left) vs shadow (right) ---")
    print(f"lit    B,G,R = {np.round(lit_bgr).astype(int)}   H,S,V = {np.round(lit_hsv).astype(int)}")
    print(f"shadow B,G,R = {np.round(sh_bgr).astype(int)}   H,S,V = {np.round(sh_hsv).astype(int)}")

    # --- 5. Label every pixel by color ---
    segmented = np.full((h, w, 3), 45, np.uint8)  # dark gray = "no strong color"
    print("\n--- Color segmentation (hue ranges) ---")
    for name, ranges in COLOR_RANGES.items():
        m = hue_mask(hsv, ranges)
        segmented[m > 0] = DISPLAY_RGB[name][::-1]  # RGB -> BGR for OpenCV
        blobs = count_blobs(m)
        print(f"{name:<7} ranges={str(ranges):<22} pixels={cv2.countNonZero(m):6,}  objects={len(blobs)}")

    # --- Save every result ---
    results = {
        "hsv_hue": H, "hsv_saturation": S, "hsv_value": V,
        "lab_L": L, "lab_a": A, "lab_b": B,
        "hue_colorized": hue_only,
        "mask_red_naive_bgr": mask_rgb, "mask_red_hsv": mask_red,
        "red_objects": red_objects, "color_segmentation": segmented,
    }
    for name, res in results.items():
        cv2.imwrite(str(OUT / f"{name}.png"), res)

    # --- Summary grid ---
    titles = {
        "hsv_hue": "HSV: Hue (which color)", "hsv_saturation": "HSV: Saturation (how pure)",
        "hsv_value": "HSV: Value (how bright)", "lab_L": "LAB: L (lightness)",
        "lab_a": "LAB: a (green -> red)", "lab_b": "LAB: b (blue -> yellow)",
        "hue_colorized": "Hue only (S, V = 255)", "mask_red_naive_bgr": "Red mask: naive BGR rule",
        "mask_red_hsv": "Red mask: HSV range", "red_objects": "Red objects extracted",
        "color_segmentation": "Color segmentation",
    }
    panels = [("Original", to_rgb(img))] + [(titles[n], to_rgb(r)) for n, r in results.items()]
    fig, axes = plt.subplots(3, 4, figsize=(16, 10))
    for ax, (title, im) in zip(axes.flat, panels):
        ax.imshow(im, cmap="gray" if im.ndim == 2 else None, vmin=0, vmax=255)
        ax.set_title(title, fontsize=11)
        ax.axis("off")
    fig.suptitle("Day 02 - Pixels & Color Spaces", fontsize=16)
    fig.tight_layout()
    fig.savefig(OUT / "day02_summary.png", dpi=100)
    plt.close(fig)

    # --- Micro details ---
    (cx, cy), r = SHADOW_BALL
    px, py = min(cx - r - 4, w - 8), min(cy - 4, h - 8)
    save_pixel_zoom(img, hsv, mask_rgb, mask_red, OUT / "pixel_zoom_hsv.png", px, py)
    print(f"\nPixel zoom patch at x={px}, y={py}: first pixel B,G,R={img[py, px].tolist()} "
          f"H,S,V={hsv[py, px].tolist()}; last pixel B,G,R={img[py + 7, px + 7].tolist()} "
          f"H,S,V={hsv[py + 7, px + 7].tolist()}")
    save_lit_vs_shadow(lit_bgr, lit_hsv, sh_bgr, sh_hsv, OUT / "lit_vs_shadow.png")
    save_hue_histogram(hsv, OUT / "hue_histogram.png")

    print(f"\nSaved {len(results) + 4} images to {OUT}")


if __name__ == "__main__":
    main()
