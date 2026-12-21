"""
Day 09 - Morphology
===================
Goal: clean up binary (black & white) masks with the four basic morphological
operations: erosion, dilation, opening and closing.

What this script does:
  1. Loads an image (your own, or a generated "noisy scan": white shapes on a
     dark background with white specks (salt), black holes (pepper), a crack
     through the rectangle and two circles joined by a thin bridge)
  2. Turns it into a 0/255 mask with Otsu thresholding (Day 05)
  3. Erosion and dilation with a 3x3 kernel, and the effect of the kernel size
  4. Shows the three structuring-element shapes (rect, ellipse, cross)
  5. Opening (removes specks), closing (fills holes and the crack) and both
     together, in both orders, and counts the wrong pixels vs the clean truth
  6. Morphological gradient (outline), top-hat (what opening removed) and
     black-hat (what closing filled)
  7. A big opening that cuts the thin bridge so touching objects separate,
     counted with cv2.connectedComponents
  8. Re-builds erosion and dilation from scratch with NumPy (min / max of the
     neighbourhood) and checks they match cv2.erode / cv2.dilate exactly
  9. Saves micro-detail images: an 8x8 patch of 0/255 values before and after
     erosion / dilation (with the kernel), and a speck removed by opening plus
     a hole filled by closing, pixel by pixel

Usage:
  python Day09_Morphology/main.py                  # generated sample image
  python Day09_Morphology/main.py path/to/img.jpg  # your own image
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

PATCH = 8          # size of the zoomed patches
SEED = 9           # fixed random seed so every run gives the same numbers
N_SALT = 250       # white specks on the background
N_PEPPER = 150     # black holes inside the shapes
BIG_OPEN = 7       # kernel size of the "separate touching objects" opening

# Sample-image geometry
RECT = (250, 50, 420, 190)     # x1, y1, x2, y2 of the rectangle
CRACK_X = 334                  # the crack is 2 columns wide: x = 334 and 335


# ----------------------------------------------------------------------------
# Input
# ----------------------------------------------------------------------------
def make_clean_mask(width: int = 640, height: int = 480) -> np.ndarray:
    """The 'perfect' mask (ground truth): white (255) shapes on black (0)."""
    m = np.zeros((height, width), np.uint8)
    cv2.circle(m, (120, 120), 70, 255, -1)                          # circle
    cv2.rectangle(m, RECT[:2], RECT[2:], 255, -1)                   # rectangle
    cv2.circle(m, (530, 120), 50, 255, 30)                          # ring (outer 65, inner 35)
    cv2.circle(m, (90, 300), 40, 255, -1)                           # dumbbell: two circles...
    cv2.circle(m, (230, 300), 40, 255, -1)
    m[298:302, 90:231] = 255                                        # ...joined by a 4 px bridge
    cv2.putText(m, "MORPH", (300, 335), cv2.FONT_HERSHEY_SIMPLEX, 2.4, 255, 13, cv2.LINE_8)
    tri = np.array([[330, 465], [400, 385], [470, 465]], np.int32)
    cv2.fillPoly(m, [tri], 255)                                     # triangle
    cv2.rectangle(m, (520, 390), (590, 460), 255, -1)               # small square
    # Make sure the mask is strictly 0 / 255 (drawing can leave soft gray edges)
    return np.where(m > 127, 255, 0).astype(np.uint8)


def make_sample_image(clean: np.ndarray) -> np.ndarray:
    """A 'noisy scan' of the clean mask: specks, holes, a crack and sensor noise."""
    rng = np.random.default_rng(SEED)
    h, w = clean.shape
    gray = np.where(clean > 0, 200, 40).astype(np.float32)

    # The crack: 2 dark columns right through the rectangle
    x1, y1, x2, y2 = RECT
    gray[y1:y2 + 1, CRACK_X:CRACK_X + 2] = 40

    # Salt specks only far from the shapes, pepper holes only deep inside them,
    # so they never touch a real edge (1x1 or 2x2 pixels each)
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11))
    far_bg = np.argwhere(cv2.dilate(clean, k) == 0)
    deep_fg = np.argwhere(cv2.erode(clean, k) == 255)
    for pts, value, n in [(far_bg, 220, N_SALT), (deep_fg, 30, N_PEPPER)]:
        for y, x in pts[rng.choice(len(pts), n, replace=False)]:
            s = rng.integers(1, 3)  # 1 or 2
            gray[y:y + s, x:x + s] = value

    gray += rng.normal(0, 8, gray.shape)  # camera noise
    gray = np.clip(gray, 0, 255).astype(np.uint8)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def load_image(argv: list[str]) -> tuple[np.ndarray, np.ndarray | None]:
    """Return (image, clean ground-truth mask or None for your own image)."""
    if len(argv) > 1:
        img = cv2.imread(argv[1])
        if img is None:
            sys.exit(f"Could not read image: {argv[1]}")
        return img, None
    clean = make_clean_mask()
    sample = make_sample_image(clean)
    cv2.imwrite(str(HERE / "sample.png"), sample)
    return sample, clean


# ----------------------------------------------------------------------------
# Morphology from scratch (NumPy)
# ----------------------------------------------------------------------------
def my_morph(mask: np.ndarray, kernel: np.ndarray, op: str) -> np.ndarray:
    """Erosion = MIN of the neighbourhood, dilation = MAX of the neighbourhood.

    Only the positions where kernel == 1 take part. Outside the image we pad
    with a value that can never win (255 for min, 0 for max), which is what
    OpenCV does by default.
    """
    kh, kw = kernel.shape
    pad_val = 255 if op == "erode" else 0
    padded = np.pad(mask, ((kh // 2, kh // 2), (kw // 2, kw // 2)), constant_values=pad_val)
    # windows[y, x] is the kh x kw neighbourhood around pixel (y, x)
    windows = np.lib.stride_tricks.sliding_window_view(padded, (kh, kw))
    values = windows[..., kernel.astype(bool)]        # keep only the kernel's 1s
    return values.min(axis=-1) if op == "erode" else values.max(axis=-1)


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def white_pct(mask: np.ndarray) -> float:
    return 100.0 * np.count_nonzero(mask) / mask.size


def n_objects(mask: np.ndarray) -> int:
    """Number of separate white blobs (label 0 is the background)."""
    n, _ = cv2.connectedComponents(mask)
    return n - 1


def describe(name: str, mask: np.ndarray, truth: np.ndarray | None) -> dict:
    stats = {"white": int(np.count_nonzero(mask)), "pct": white_pct(mask), "objects": n_objects(mask)}
    wrong = "n/a"
    if truth is not None:
        stats["wrong"] = int(np.count_nonzero(mask != truth))
        wrong = f"{stats['wrong']:,}"
    print(f"{name:<22} white={stats['white']:>7,} ({stats['pct']:5.2f} %)  "
          f"objects={stats['objects']:>4}  wrong px vs truth={wrong}")
    return stats


def tiny_blob_points(mask: np.ndarray, min_area: int = 4, max_area: int = 4) -> np.ndarray:
    """Pixels of the small blobs (min_area..max_area px) in a mask, e.g. 2x2 specks.

    Falls back to all white pixels if there are no tiny blobs.
    """
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    small = [i for i in range(1, n) if min_area <= stats[i, cv2.CC_STAT_AREA] <= max_area]
    pts = np.argwhere(np.isin(labels, small))
    return pts if len(pts) else np.argwhere(mask > 0)


def nearest_to(points: np.ndarray, target: tuple[int, int]) -> tuple[int, int]:
    """Point (y, x) from an argwhere array closest to target (y, x)."""
    d = ((points - np.array(target)) ** 2).sum(axis=1)
    y, x = points[int(np.argmin(d))]
    return int(y), int(x)


def patch_origin(cy: int, cx: int, shape: tuple[int, int]) -> tuple[int, int]:
    """Top-left corner of a PATCH x PATCH box centered on (cy, cx), kept inside the image."""
    h, w = shape
    y0 = int(np.clip(cy - PATCH // 2 + 1, 0, h - PATCH))
    x0 = int(np.clip(cx - PATCH // 2 + 1, 0, w - PATCH))
    return y0, x0


def draw_mask_patch(ax, patch: np.ndarray, title: str, changed: np.ndarray | None = None) -> None:
    """8x8 patch of a 0/255 mask with every value written on it.

    Pixels in `changed` get a red border (they flipped compared to the 'before' patch).
    """
    ax.imshow(patch, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    for (yy, xx), v in np.ndenumerate(patch):
        ax.text(xx, yy, str(int(v)), ha="center", va="center", fontsize=9,
                color="black" if v > 128 else "white")
        if changed is not None and changed[yy, xx]:
            ax.add_patch(Rectangle((xx - 0.45, yy - 0.45), 0.9, 0.9, fill=False,
                                   edgecolor="red", linewidth=2))
    ax.set_title(title, fontsize=11)
    ax.set_xticks(range(patch.shape[1]))
    ax.set_yticks(range(patch.shape[0]))


def draw_kernel(ax, kernel: np.ndarray, title: str) -> None:
    ax.imshow(kernel, cmap="Blues", vmin=0, vmax=1.6, interpolation="nearest")
    for (yy, xx), v in np.ndenumerate(kernel):
        ax.text(xx, yy, str(int(v)), ha="center", va="center", fontsize=12,
                color="white" if v else "gray")
    ax.set_title(title, fontsize=11)
    ax.set_xticks([])
    ax.set_yticks([])


def mark_box(ax, rgb: np.ndarray, y0: int, x0: int, title: str) -> None:
    """Show the full image with a red box around the zoomed patch."""
    ax.imshow(rgb)
    ax.add_patch(Rectangle((x0 - 2, y0 - 2), PATCH + 3, PATCH + 3, fill=False,
                           edgecolor="red", linewidth=2))
    ax.set_title(title, fontsize=11)
    ax.axis("off")


# ----------------------------------------------------------------------------
# Micro-detail figures
# ----------------------------------------------------------------------------
def save_zoom_erode_dilate(mask, eroded, dilated, kernel, cy, cx, path: Path) -> tuple[int, int]:
    y0, x0 = patch_origin(cy, cx, mask.shape)
    sl = np.s_[y0:y0 + PATCH, x0:x0 + PATCH]
    before, e, d = mask[sl], eroded[sl], dilated[sl]

    fig, axes = plt.subplots(1, 5, figsize=(25, 5.6),
                             gridspec_kw={"width_ratios": [1.5, 0.6, 1, 1, 1]})
    mark_box(axes[0], cv2.cvtColor(mask, cv2.COLOR_GRAY2RGB), y0, x0,
             f"Mask - red box = {PATCH}x{PATCH} patch at (x={x0}, y={y0})")
    draw_kernel(axes[1], kernel, "3x3 kernel\n(all 1s)")
    draw_mask_patch(axes[2], before, f"Before: {np.count_nonzero(before)} white px")
    draw_mask_patch(axes[3], e, f"Eroded (min): {np.count_nonzero(e)} white px\n"
                                f"red = turned 255 -> 0", changed=e != before)
    draw_mask_patch(axes[4], d, f"Dilated (max): {np.count_nonzero(d)} white px\n"
                                f"red = turned 0 -> 255", changed=d != before)
    fig.suptitle("Micro detail: erosion keeps a pixel white only if ALL its neighbours are white; "
                 "dilation makes it white if ANY neighbour is white", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=100)
    plt.close(fig)
    return x0, y0


def save_zoom_open_close(mask, opened, closed, speck, hole, path: Path) -> list[tuple[int, int]]:
    rgb = cv2.cvtColor(mask, cv2.COLOR_GRAY2RGB)
    fig, axes = plt.subplots(2, 3, figsize=(17, 12.5), gridspec_kw={"width_ratios": [1.5, 1, 1]})
    origins = []
    rows = [(speck, opened, "Opening", "white speck removed"),
            (hole, closed, "Closing", "black hole filled")]
    for row, ((cy, cx), result, name, what) in enumerate(rows):
        y0, x0 = patch_origin(cy, cx, mask.shape)
        origins.append((x0, y0))
        sl = np.s_[y0:y0 + PATCH, x0:x0 + PATCH]
        before, after = mask[sl], result[sl]
        mark_box(axes[row, 0], rgb, y0, x0, f"{name}: patch at (x={x0}, y={y0})")
        draw_mask_patch(axes[row, 1], before, f"Before: {np.count_nonzero(before)} white px")
        draw_mask_patch(axes[row, 2], after, f"After {name.lower()} 3x3: "
                                             f"{np.count_nonzero(after)} white px\nred = {what}",
                        changed=after != before)
    fig.suptitle("Micro detail: opening deletes white specks smaller than the kernel, "
                 "closing fills black holes smaller than the kernel", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=4)
    fig.savefig(path, dpi=100)
    plt.close(fig)
    return origins


def save_structuring_elements(path: Path) -> dict:
    """The three kernel shapes, with their 0/1 values, and what dilating ONE pixel gives."""
    shapes = {"Rect": cv2.MORPH_RECT, "Ellipse": cv2.MORPH_ELLIPSE, "Cross": cv2.MORPH_CROSS}
    dot = np.zeros((15, 15), np.uint8)
    dot[7, 7] = 255
    fig, axes = plt.subplots(2, 3, figsize=(14, 9.5))
    kernels = {}
    for i, (name, shape) in enumerate(shapes.items()):
        k = cv2.getStructuringElement(shape, (7, 7))
        kernels[name] = k
        draw_kernel(axes[0, i], k, f"{name} 7x7: {int(k.sum())} ones")
        stamp = cv2.dilate(dot, k)
        axes[1, i].imshow(stamp, cmap="gray", interpolation="nearest")
        axes[1, i].set_title(f"Dilating ONE white pixel\nstamps the {name.lower()} shape", fontsize=11)
        axes[1, i].set_xticks([])
        axes[1, i].set_yticks([])
    fig.suptitle("Structuring elements (kernels): the shape decides which neighbours count",
                 fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=100)
    plt.close(fig)
    return kernels


def save_kernel_size_effect(mask: np.ndarray, path: Path) -> dict:
    sizes = [3, 9, 15]
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    counts = {}
    for i, s in enumerate(sizes):
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (s, s))
        er, di = cv2.erode(mask, k), cv2.dilate(mask, k)
        counts[s] = (white_pct(er), white_pct(di))
        for row, (res, name) in enumerate([(er, "Erode"), (di, "Dilate")]):
            axes[row, i].imshow(res, cmap="gray")
            axes[row, i].set_title(f"{name} {s}x{s} ellipse: {white_pct(res):.1f} % white", fontsize=11)
            axes[row, i].axis("off")
    fig.suptitle("Bigger kernel = stronger effect (white pixels in the mask: "
                 f"{white_pct(mask):.1f} %)", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=3)
    fig.savefig(path, dpi=100)
    plt.close(fig)
    return counts


def save_labels(mask: np.ndarray, path: Path) -> int:
    """Color every separate blob differently so you can count them."""
    n, labels = cv2.connectedComponents(mask)
    rng = np.random.default_rng(1)
    colors = rng.integers(60, 256, (n, 3), dtype=np.uint8)
    colors[0] = 0
    cv2.imwrite(str(path), colors[labels])
    return n - 1


def save_scores(steps: dict, has_truth: bool, path: Path) -> None:
    names = list(steps)
    fig, axes = plt.subplots(1, 2 if has_truth else 1, figsize=(15 if has_truth else 8, 5.2))
    axes = np.atleast_1d(axes)
    objs = [steps[n]["objects"] for n in names]
    bars = axes[0].bar(names, objs, color="tab:blue")
    axes[0].bar_label(bars, fontsize=10)
    axes[0].set_title("Number of separate white objects (connectedComponents)")
    axes[0].set_ylim(0, max(objs) * 1.15)
    if has_truth:
        wrong = [steps[n]["wrong"] for n in names]
        bars = axes[1].bar(names, wrong, color="tab:red")
        axes[1].bar_label(bars, fmt="{:,.0f}", fontsize=10)
        axes[1].set_title("Wrong pixels compared to the clean mask")
        axes[1].set_ylim(0, max(wrong) * 1.15)
    for ax in axes:
        ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main() -> None:
    OUT.mkdir(exist_ok=True)
    img, truth = load_image(sys.argv)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    print("\n--- Input ---")
    print(f"image shape={img.shape}  gray mean={gray.mean():.1f}")

    # --- 1. Binary mask with Otsu (Day 05) ---
    t, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if white_pct(mask) > 50:  # morphology treats WHITE as the object
        mask = 255 - mask
        print("Mask was mostly white, so it was inverted (objects must be white).")
    print(f"Otsu threshold = {t:.0f}  unique mask values = {np.unique(mask).tolist()}")
    if truth is not None:
        print(f"Clean truth mask: {n_objects(truth)} objects, {white_pct(truth):.2f} % white")

    # --- 2. Erosion and dilation (3x3 square kernel) ---
    k3 = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))  # same as np.ones((3, 3), np.uint8)
    eroded = cv2.erode(mask, k3)
    dilated = cv2.dilate(mask, k3)

    # --- 3. Opening, closing and both ---
    opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k3)     # erode -> dilate
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k3)    # dilate -> erode
    cleaned = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, k3)  # open, then close
    close_first = cv2.morphologyEx(closed, cv2.MORPH_OPEN, k3)

    # --- 4. Gradient, top-hat, black-hat ---
    gradient = cv2.morphologyEx(cleaned, cv2.MORPH_GRADIENT, k3)  # dilate - erode
    top_hat = cv2.morphologyEx(mask, cv2.MORPH_TOPHAT, k3)        # mask - opened
    black_hat = cv2.morphologyEx(mask, cv2.MORPH_BLACKHAT, k3)    # closed - mask

    # --- 5. Separate touching objects with a big opening ---
    k_big = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (BIG_OPEN, BIG_OPEN))
    separated = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, k_big)

    results = {
        "mask_otsu": mask, "eroded": eroded, "dilated": dilated,
        "opened": opened, "closed": closed, "cleaned_open_close": cleaned,
        "cleaned_close_open": close_first, "morph_gradient": gradient,
        "top_hat": top_hat, "black_hat": black_hat, "separated_big_open": separated,
    }
    cv2.imwrite(str(OUT / "gray.png"), gray)
    print("\n--- Results (white pixels, objects, errors) ---")
    steps = {}
    for name, res in results.items():
        stats = describe(name, res, truth)
        cv2.imwrite(str(OUT / f"{name}.png"), res)
        steps[name] = stats
    print(f"top_hat pixels = specks removed by opening: {np.count_nonzero(top_hat):,}")
    print(f"black_hat pixels = holes filled by closing: {np.count_nonzero(black_hat):,}")
    n_lab_clean = save_labels(cleaned, OUT / "labels_cleaned.png")
    n_lab_sep = save_labels(separated, OUT / "labels_separated.png")
    print(f"Objects after cleaning: {n_lab_clean}   after {BIG_OPEN}x{BIG_OPEN} opening: {n_lab_sep}")

    # --- 6. From scratch vs OpenCV ---
    print("\n--- NumPy from scratch vs OpenCV ---")
    k5e = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    for kname, k in [("3x3 rect", k3), ("5x5 ellipse", k5e)]:
        for op, cv_fn in [("erode", cv2.erode), ("dilate", cv2.dilate)]:
            mine, theirs = my_morph(mask, k, op), cv_fn(mask, k)
            diff = int(np.count_nonzero(mine != theirs))
            print(f"{op:<6} {kname:<12} pixels different = {diff}")
    my_open = my_morph(my_morph(mask, k3, "erode"), k3, "dilate")
    print(f"opening (my erode -> my dilate) vs cv2 MORPH_OPEN: "
          f"different = {int(np.count_nonzero(my_open != opened))}")

    # --- 7. Kernels and kernel size ---
    print("\n--- Structuring elements (7x7) ---")
    kernels = save_structuring_elements(OUT / "structuring_elements.png")
    for name, k in kernels.items():
        print(f"{name:<8} ones = {int(k.sum())} of 49")
    print("\n--- Kernel size effect (ellipse) ---")
    for s, (pe, pd) in save_kernel_size_effect(mask, OUT / "kernel_size_effect.png").items():
        print(f"{s:>2}x{s:<2} erode -> {pe:5.2f} % white   dilate -> {pd:5.2f} % white")

    # --- 8. Micro-detail zooms ---
    print("\n--- Micro details ---")
    h, w = mask.shape
    edge_pts = np.argwhere(cv2.morphologyEx(mask, cv2.MORPH_GRADIENT, k3) > 0)
    target = (RECT[1], RECT[0]) if truth is not None else (h // 2, w // 2)  # rectangle's top-left corner
    cy, cx = nearest_to(edge_pts, target)
    x0, y0 = save_zoom_erode_dilate(mask, eroded, dilated, k3, cy + 1, cx + 1,
                                    OUT / "pixel_zoom_erode_dilate.png")
    sl = np.s_[y0:y0 + PATCH, x0:x0 + PATCH]
    print(f"erode/dilate patch at (x={x0}, y={y0}): white px before={np.count_nonzero(mask[sl])}  "
          f"eroded={np.count_nonzero(eroded[sl])}  dilated={np.count_nonzero(dilated[sl])}")

    center = (h // 2, w // 2)
    speck_pts, hole_pts = tiny_blob_points(top_hat), tiny_blob_points(black_hat)
    speck = nearest_to(speck_pts, center) if len(speck_pts) else center
    hole = nearest_to(hole_pts, center) if len(hole_pts) else center
    (sx, sy), (hx, hy) = save_zoom_open_close(mask, opened, closed, speck, hole,
                                              OUT / "pixel_zoom_open_close.png")
    for name, (px, py), res in [("speck", (sx, sy), opened), ("hole", (hx, hy), closed)]:
        s = np.s_[py:py + PATCH, px:px + PATCH]
        print(f"{name} patch at (x={px}, y={py}): white px before={np.count_nonzero(mask[s])}  "
              f"after={np.count_nonzero(res[s])}")

    # --- 9. Scores chart and summary grid ---
    score_steps = {k: steps[k] for k in ["mask_otsu", "opened", "closed",
                                         "cleaned_open_close", "separated_big_open"]}
    save_scores(score_steps, truth is not None, OUT / "cleanup_scores.png")

    panels = [("Original", cv2.cvtColor(img, cv2.COLOR_BGR2RGB)),
              (f"Otsu mask (t={t:.0f})", mask), ("Eroded 3x3", eroded), ("Dilated 3x3", dilated),
              ("Opened 3x3 (specks gone)", opened), ("Closed 3x3 (holes filled)", closed),
              ("Cleaned: open + close", cleaned), ("Morph gradient (outline)", gradient),
              ("Top-hat (removed specks)", top_hat), ("Black-hat (filled holes)", black_hat),
              (f"Opened {BIG_OPEN}x{BIG_OPEN} (bridge cut)", separated),
              (f"Labels: {n_lab_sep} objects",
               cv2.cvtColor(cv2.imread(str(OUT / "labels_separated.png")), cv2.COLOR_BGR2RGB))]
    fig, axes = plt.subplots(3, 4, figsize=(16, 10.5))
    for ax, (title, im) in zip(axes.flat, panels):
        ax.imshow(im, cmap="gray" if im.ndim == 2 else None)
        ax.set_title(title, fontsize=11)
        ax.axis("off")
    fig.suptitle("Day 09 - Morphology", fontsize=16)
    fig.tight_layout()
    fig.savefig(OUT / "day09_summary.png", dpi=100)
    plt.close(fig)

    n_files = len(list(OUT.glob("*.png")))
    print(f"\nSaved {n_files} images to {OUT}")


if __name__ == "__main__":
    main()
