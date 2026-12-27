"""
Day 14 - Image Stitching and Blending
=====================================
Goal: join two overlapping photos into one wide panorama, hide the seam
between them, and paste an object into a photo so that it looks natural.

What this script does:
  1. Takes one wide scene (your own, or a generated one) and "photographs" it
     twice: a left photo, and a right photo that is tilted and brighter
  2. Finds matching points with SIFT + RANSAC (like Day 13) to get the homography
  3. Warps the right photo (Day 11) so it lines up with the left photo
  4. Joins them the simple way and measures the visible seam
  5. Feather blending from scratch with NumPy, compared with cv2.blendLinear
  6. Exposure (gain) compensation: makes both photos equally bright
  7. Multi-band blending with Laplacian pyramids
  8. Crops the black borders, and compares with OpenCV's own cv2.Stitcher
  9. Seamless cloning: pastes a balloon into the sky with cv2.seamlessClone,
     and re-builds the idea (Poisson blending) from scratch with NumPy

Usage:
  python Day14_Stitching_Blending/main.py                  # generated sample
  python Day14_Stitching_Blending/main.py path/to/img.jpg  # your own wide photo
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

PATCH = 8            # size of the zoomed patches
SEED = 14            # fixed random seed so every run gives the same numbers
SCENE_W = 900        # the scene is resized to this width
BRIGHTER = 1.25      # the right photo is 25 % brighter than the left one
RATIO = 0.75         # ratio test from Day 13
LEVELS = 5           # pyramid levels for multi-band blending
POISSON_STEPS = 8000  # repeats of the from-scratch Poisson solver


# ---------------------------------------------------------------- samples
def add_noise(img: np.ndarray, sigma: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noisy = img.astype(np.float32) + rng.normal(0, sigma, img.shape)
    return np.clip(noisy, 0, 255).astype(np.uint8)


def make_scene(width: int = SCENE_W, height: int = 430) -> np.ndarray:
    """A wide landscape: sky, clouds, mountains, houses, stones and bushes."""
    rng = np.random.default_rng(SEED)
    t = np.linspace(0, 1, height)[:, None, None]
    sky = (1 - t) * np.array([190, 130, 70]) + t * np.array([215, 200, 185])   # BGR
    img = np.repeat(sky, width, axis=1).astype(np.float32)

    clouds = np.zeros((height, width), np.float32)
    for _ in range(16):
        cx, cy = int(rng.integers(0, width)), int(rng.integers(20, 130))
        for _ in range(6):
            center = (cx + int(rng.integers(-45, 45)), cy + int(rng.integers(-9, 9)))
            cv2.ellipse(clouds, center, (int(rng.integers(15, 38)), int(rng.integers(6, 13))), 0, 0, 360, 1, -1)
    clouds = cv2.GaussianBlur(clouds, (0, 0), 5)[..., None] * 0.55
    img = (img * (1 - clouds) + 250 * clouds).astype(np.uint8)

    for base, color, step in ((225, (150, 125, 105), 75), (262, (115, 100, 75), 55)):   # mountains
        xs = np.arange(-step, width + 2 * step, step)
        ys = base - rng.integers(0, 80, len(xs))
        pts = [(-step, height)] + list(zip(xs.tolist(), ys.tolist())) + [(width + step, height)]
        cv2.fillPoly(img, [np.array(pts, np.int32)], color, cv2.LINE_AA)
    cv2.rectangle(img, (0, 285), (width, height), (75, 135, 95), -1)                     # grass

    for x in range(15, width, 88):                                                       # houses
        w, h = int(rng.integers(50, 74)), int(rng.integers(55, 100))
        wall = tuple(int(v) for v in rng.integers(90, 225, 3))
        top = 330 - h
        cv2.rectangle(img, (x, top), (x + w, 330), wall, -1)
        roof = np.array([[x - 6, top], [x + w // 2, top - 28], [x + w + 6, top]])
        cv2.fillPoly(img, [roof], (45, 50, int(rng.integers(110, 190))), cv2.LINE_AA)
        # Every house gets its own window size: identical windows confuse the matching
        ww, wh = int(rng.integers(6, 13)), int(rng.integers(7, 15))
        for wy in range(top + 8, 304 - wh, wh + int(rng.integers(6, 12))):
            for wx in range(x + 6, x + w - ww - 2, ww + int(rng.integers(5, 10))):
                lit = rng.random() < 0.5
                cv2.rectangle(img, (wx, wy), (wx + ww, wy + wh), (120, 220, 245) if lit else (70, 55, 45), -1)
        cv2.rectangle(img, (x + w // 2 - 6, 308), (x + w // 2 + 6, 330), (40, 60, 90), -1)
    for _ in range(420):                                                                 # stones, flowers
        x, y, s = int(rng.integers(0, width)), int(rng.integers(334, height)), int(rng.integers(1, 5))
        color = tuple(int(v) for v in rng.integers(40, 235, 3))
        cv2.rectangle(img, (x, y), (x + s, y + int(rng.integers(1, 5))), color, -1)
    for _ in range(26):                                                                  # bushes
        x, y, r = int(rng.integers(0, width)), int(rng.integers(340, 385)), int(rng.integers(6, 15))
        cv2.circle(img, (x, y), r, (45, int(rng.integers(85, 125)), 50), -1, cv2.LINE_AA)
        cv2.circle(img, (x - r // 3, y - r // 3), r // 3, (80, 170, 110), -1, cv2.LINE_AA)
    return cv2.GaussianBlur(img, (3, 3), 0)


def make_balloon(size: int = 120):
    """A small balloon "photo" with its own sky. Returns (photo, rough mask)."""
    img = np.full((size, size, 3), (200, 175, 140), np.uint8)       # a different blue
    c = size // 2
    cv2.ellipse(img, (c, 48), (31, 34), 0, 0, 360, (40, 40, 210), -1, cv2.LINE_AA)
    cv2.ellipse(img, (c, 48), (19, 34), 0, 0, 360, (60, 200, 245), -1, cv2.LINE_AA)
    cv2.ellipse(img, (c, 48), (7, 34), 0, 0, 360, (40, 40, 210), -1, cv2.LINE_AA)
    cv2.line(img, (c - 13, 78), (c - 7, 93), (50, 50, 50), 1, cv2.LINE_AA)
    cv2.line(img, (c + 13, 78), (c + 7, 93), (50, 50, 50), 1, cv2.LINE_AA)
    cv2.rectangle(img, (c - 8, 93), (c + 8, 103), (40, 75, 120), -1)
    mask = np.zeros((size, size), np.uint8)
    cv2.ellipse(mask, (c, 58), (46, 54), 0, 0, 360, 255, -1)        # loose, not exact
    return add_noise(img, 2, SEED), mask


def load_scene(argv: list[str]) -> np.ndarray:
    if len(argv) > 1:
        img = cv2.imread(argv[1])
        if img is None:
            sys.exit(f"Could not read image: {argv[1]}")
        scale = SCENE_W / img.shape[1]
        return cv2.resize(img, None, fx=scale, fy=scale,
                          interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    scene = make_scene()
    cv2.imwrite(str(HERE / "sample.png"), scene)
    return scene


def take_photos(scene: np.ndarray):
    """Cut two overlapping photos. Returns (left, right, corner of left, true homography).

    The true homography maps right-photo pixels to left-photo pixels.
    """
    h, w = scene.shape[:2]
    x0, y0 = round(w * 0.022), round(h * 0.09)
    pw, ph = round(w * 0.533), round(h * 0.84)
    left = add_noise(scene[y0:y0 + ph, x0:x0 + pw], 2, SEED)

    # The right photo sees a slightly rotated, tilted four-sided area
    src = np.float32([[0, 0], [pw, 0], [pw, ph], [0, ph]])
    area = np.float32([[0.411 * w, 0.105 * h], [0.944 * w, 0.035 * h],
                       [0.961 * w, 0.965 * h], [0.394 * w, 0.895 * h]])
    to_scene = cv2.getPerspectiveTransform(src, area)
    right = cv2.warpPerspective(scene, np.linalg.inv(to_scene), (pw, ph), flags=cv2.INTER_LINEAR)
    right = add_noise(cv2.convertScaleAbs(right, alpha=BRIGHTER), 2, SEED + 1)
    shift = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], np.float64)
    return left, right, (x0, y0), shift @ to_scene


# ----------------------------------------------------------- from scratch
def feather_numpy(a, b, wa, wb) -> np.ndarray:
    """Weighted average of two images: (A*wa + B*wb) / (wa + wb)."""
    wa, wb = wa[..., None].astype(np.float32), wb[..., None].astype(np.float32)
    total = a.astype(np.float32) * wa + b.astype(np.float32) * wb
    return np.rint(total / (wa + wb + 1e-5)).astype(np.uint8)     # 1e-5 avoids 0/0


def laplacian_pyramid(img: np.ndarray, levels: int) -> list[np.ndarray]:
    """Split an image into detail layers (fine -> coarse) plus one tiny blurry image."""
    layers, current = [], img.astype(np.float32)
    for _ in range(levels):
        smaller = cv2.pyrDown(current)
        bigger = cv2.pyrUp(smaller, dstsize=(current.shape[1], current.shape[0]))
        layers.append(current - bigger)          # what was lost = the detail
        current = smaller
    return layers + [current]


def rebuild(pyramid: list[np.ndarray]) -> np.ndarray:
    img = pyramid[-1]
    for layer in reversed(pyramid[:-1]):
        img = cv2.pyrUp(img, dstsize=(layer.shape[1], layer.shape[0])) + layer
    return img


def multiband(a, b, use_a: np.ndarray):
    """Blend each detail layer separately. Returns (result, pyramid of A)."""
    pa, pb = laplacian_pyramid(a, LEVELS), laplacian_pyramid(b, LEVELS)
    m = use_a.astype(np.float32)
    mixed = []
    for la, lb in zip(pa, pb):
        mixed.append(la * m[..., None] + lb * (1 - m[..., None]))
        m = cv2.pyrDown(m)                       # the mask gets softer at every level
    return np.clip(np.rint(rebuild(mixed)), 0, 255).astype(np.uint8), pa


def poisson_numpy(source, target, mask, steps: int = POISSON_STEPS):
    """Poisson blending: keep the DETAIL of source and the BORDER colors of target.

    Every pixel inside the mask is replaced again and again by
        (average of its 4 neighbours) + (detail of the source at this pixel)
    until nothing changes. Returns (result, change made by the last step).
    """
    s, f = source.astype(np.float32), target.astype(np.float32).copy()
    middle = (slice(1, -1), slice(1, -1))

    def neighbours(a):                           # average of up, down, left, right
        return (a[:-2, 1:-1] + a[2:, 1:-1] + a[1:-1, :-2] + a[1:-1, 2:]) / 4

    detail = s[middle] - neighbours(s)           # how a pixel differs from its neighbours
    inside = (mask[middle] > 0)[..., None]
    change = 0.0
    for step in range(steps):
        new = np.where(inside, neighbours(f) + detail, f[middle])
        if step == steps - 1:
            change = float(np.abs(new - f[middle]).max())
        f[middle] = new
    return np.clip(np.rint(f), 0, 255).astype(np.uint8), change


# ---------------------------------------------------------------- helpers
def rgb(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def to_gray(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def save(name: str, img: np.ndarray) -> None:
    cv2.imwrite(str(OUT / f"{name}.png"), img)


def find_homography(left, right):
    """SIFT + ratio test + RANSAC. Maps right-photo pixels to left-photo pixels.

    Same steps as Day 13, but with SIFT instead of ORB: it is slower, but it
    places its points more exactly, and here that lines the photos up better.
    """
    sift = cv2.SIFT_create()
    kl, dl = sift.detectAndCompute(to_gray(left), None)
    kr, dr = sift.detectAndCompute(to_gray(right), None)
    if dl is None or dr is None:
        sys.exit("No keypoints found: try a photo with more detail.")
    pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(dr, dl, k=2)
    good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < RATIO * p[1].distance]
    print(f"Keypoints: left {len(kl)}, right {len(kr)}   matches after ratio test: {len(good)}")
    if len(good) < 10:
        sys.exit("Too few matches: try a photo with more detail.")
    src = np.float32([kr[m.queryIdx].pt for m in good])
    dst = np.float32([kl[m.trainIdx].pt for m in good])
    cv2.setRNGSeed(SEED)
    hom, inliers = cv2.findHomography(src, dst, cv2.RANSAC, 2.0)
    if hom is None:
        sys.exit("Could not line up the two photos.")
    inliers = inliers.ravel().astype(bool)
    print(f"RANSAC keeps {inliers.sum()} of {len(good)} matches ({100 * inliers.mean():.1f} %)")
    if inliers.sum() < 15 or inliers.mean() < 0.4:
        sys.exit("The matches do not agree with each other: try a photo with more detail.")
    return hom, src, dst, inliers


def draw_matches(left, right, src, dst, inliers) -> np.ndarray:
    gap = 20
    w = left.shape[1]
    canvas = np.full((left.shape[0], w + gap + right.shape[1], 3), 255, np.uint8)
    canvas[:, :w], canvas[:, w + gap:] = left, right
    for wanted, color in ((False, (60, 60, 255)), (True, (60, 220, 60))):    # green on top
        for (rx, ry), (lx, ly), ok in zip(src, dst, inliers):
            if ok == wanted:
                p1, p2 = (round(float(lx)), round(float(ly))), (round(float(rx)) + w + gap, round(float(ry)))
                cv2.line(canvas, p1, p2, color, 1, cv2.LINE_AA)
    return canvas


def crop_valid(mask: np.ndarray) -> tuple[int, int, int, int]:
    """Shrink a box until it has no empty pixels: always cut the emptiest side."""
    y0, y1, x0, x1 = 0, mask.shape[0], 0, mask.shape[1]
    empty = ~mask
    while empty[y0:y1, x0:x1].any():
        sides = [empty[y0, x0:x1].mean(), empty[y1 - 1, x0:x1].mean(),
                 empty[y0:y1, x0].mean(), empty[y0:y1, x1 - 1].mean()]
        worst = int(np.argmax(sides))
        y0, y1, x0, x1 = y0 + (worst == 0), y1 - (worst == 1), x0 + (worst == 2), x1 - (worst == 3)
    return y0, y1, x0, x1


def show_patch(ax, patch, x0, y0, title, cmap="gray", vmin=0, vmax=255, fmt="{:.0f}") -> None:
    """Zoomed patch with the number written on every pixel."""
    ax.imshow(patch, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
    ax.set_title(title)
    ax.set_xticks(range(patch.shape[1]), range(x0, x0 + patch.shape[1]))
    ax.set_yticks(range(patch.shape[0]), range(y0, y0 + patch.shape[0]))
    ax.set_xlabel("x (column)")
    ax.set_ylabel("y (row)")
    for (yy, xx), v in np.ndenumerate(patch):
        bright = (v - vmin) / (vmax - vmin) > 0.5
        ax.text(xx, yy, fmt.format(float(v)), ha="center", va="center", fontsize=9,
                color="black" if bright else "white")


def boxed(img, x0, y0, size: int = PATCH, pad: int = 4) -> np.ndarray:
    full = rgb(img)
    cv2.rectangle(full, (x0 - pad, y0 - pad), (x0 + size + pad - 1, y0 + size + pad - 1), (255, 0, 0), 2)
    return full


# ----------------------------------------------------- micro-detail images
def save_seam_zoom(hard, feather, final, seam_x, y0, path) -> None:
    """The same 8x8 pixels across the seam, for three ways of joining."""
    x0 = seam_x - PATCH // 2
    fig, axes = plt.subplots(1, 4, figsize=(25, 6.4), width_ratios=[1.5, 1, 1, 1], layout="constrained")
    axes[0].imshow(boxed(hard, x0, y0))
    axes[0].set_title(f"Red box = {PATCH}x{PATCH} patch at (x={x0}, y={y0})")
    print(f"Seam patch at x={x0}, y={y0} (gray values, first row, seam in the middle):")
    for ax, (name, img) in zip(axes[1:], (("Simple join", hard), ("Feather", feather),
                                          ("Gain + feather", final))):
        p = to_gray(img)[y0:y0 + PATCH, x0:x0 + PATCH]
        a, b = p[:, :PATCH // 2].mean(), p[:, PATCH // 2:].mean()
        print(f"  {name:<15} {p[0].tolist()}  left half {a:.1f}, right half {b:.1f}, step {b - a:+.1f}")
        show_patch(ax, p, x0, y0, f"{name}\nleft half {a:.1f} | right half {b:.1f}", vmin=60, vmax=255)
        ax.axvline(PATCH / 2 - 0.5, color="red", linewidth=2)
    fig.suptitle("Micro detail: the pixels across the seam (red line = where the left photo ends)", fontsize=15)
    fig.savefig(path, dpi=85)
    plt.close(fig)


def save_feather_zoom(a, b, alpha, result, x0, y0, path) -> None:
    """A, B, the weight and the result, all as numbers."""
    area = (slice(y0, y0 + PATCH), slice(x0, x0 + PATCH))
    # One channel only (green), so that the formula can be checked by hand
    pa, pb, pw, pr = a[area][..., 1], b[area][..., 1], alpha[area], result[area][..., 1]
    print(f"Feather patch at x={x0}, y={y0}, green channel, first pixel: "
          f"{pw[0, 0]:.3f}*{pa[0, 0]} + {1 - pw[0, 0]:.3f}*{pb[0, 0]} = "
          f"{pw[0, 0] * pa[0, 0] + (1 - pw[0, 0]) * pb[0, 0]:.1f} -> {pr[0, 0]}")
    fig, axes = plt.subplots(1, 5, figsize=(30, 6.2), width_ratios=[1.5, 1, 1, 1, 1], layout="constrained")
    axes[0].imshow(boxed(result, x0, y0))
    axes[0].set_title(f"Red box = {PATCH}x{PATCH} patch at (x={x0}, y={y0})")
    show_patch(axes[1], pa, x0, y0, "A = left photo (green channel)")
    show_patch(axes[2], pb, x0, y0, "B = right photo (green channel)")
    show_patch(axes[3], pw, x0, y0, "w = weight of the left photo", cmap="viridis", vmin=0, vmax=1, fmt="{:.2f}")
    show_patch(axes[4], pr, x0, y0, "Result = w*A + (1-w)*B")
    fig.suptitle("Micro detail: feather blending is a weighted average, pixel by pixel", fontsize=16)
    fig.savefig(path, dpi=75)
    plt.close(fig)


def save_clone_zoom(naive, clone, x0, y0, mask_patch, path) -> None:
    """Pixels on the border of the pasted area: before and after cloning."""
    fig, axes = plt.subplots(1, 3, figsize=(20, 6.4), width_ratios=[1.5, 1, 1], layout="constrained")
    axes[0].imshow(boxed(naive, x0, y0))
    axes[0].set_title(f"Red box = {PATCH}x{PATCH} patch at (x={x0}, y={y0})")
    print(f"Clone patch at x={x0}, y={y0} (gray): inside vs outside the pasted area")
    for ax, (name, img) in zip(axes[1:], (("Simple paste", naive), ("Seamless clone", clone))):
        p = to_gray(img)[y0:y0 + PATCH, x0:x0 + PATCH]
        inside, outside = p[mask_patch].mean(), p[~mask_patch].mean()
        print(f"  {name:<15} inside {inside:.1f}, outside {outside:.1f}, step {inside - outside:+.1f}")
        show_patch(ax, p, x0, y0, f"{name}\ninside {inside:.1f} | outside {outside:.1f}", vmin=100, vmax=200)
        ax.contour(mask_patch.astype(float), levels=[0.5], colors="red", linewidths=2)
    fig.suptitle("Micro detail: the border of the pasted area (red line = edge of the mask)", fontsize=15)
    fig.savefig(path, dpi=90)
    plt.close(fig)


def save_weights(alpha, both, path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.6), layout="constrained")
    im = axes[0].imshow(alpha, cmap="viridis", vmin=0, vmax=1)
    axes[0].set_title("Weight of the LEFT photo (1 = only left, 0 = only right)")
    fig.colorbar(im, ax=axes[0], shrink=0.8)
    row = alpha.shape[0] // 2
    axes[1].plot(alpha[row], label="left photo", color="tab:blue")
    axes[1].plot(np.where(both[row] | (alpha[row] == 0), 1 - alpha[row], 0), label="right photo", color="tab:orange")
    xs = np.flatnonzero(both[row])
    axes[1].axvspan(xs[0], xs[-1], color="gray", alpha=0.2, label="overlap")
    axes[1].set(title=f"Weights along row {row}", xlabel="x (column)", ylabel="weight")
    axes[1].legend(loc="center left")
    fig.savefig(path, dpi=90)
    plt.close(fig)
    print(f"Overlap on row {row}: x={xs[0]} to {xs[-1]} ({len(xs)} px wide)")


def save_profile(images, seam_x, row0, path) -> None:
    """Brightness from left to right in a 10-row strip of sky."""
    fig, ax = plt.subplots(figsize=(11, 4.8), layout="constrained")
    # The lines lie on top of each other in places, so the first ones are drawn thicker
    for (name, img), color, width in zip(images.items(), ("tab:red", "tab:orange", "tab:blue"), (6, 3, 1.5)):
        strip = to_gray(img)[row0:row0 + 10]
        line = strip.mean(axis=0)
        line[cv2.erode(strip, np.ones((10, 5), np.uint8)).min(axis=0) < 20] = np.nan   # skip the black border
        ax.plot(line, label=name, color=color, linewidth=width)
    ax.axvline(seam_x, color="gray", linestyle="--", linewidth=1)
    ax.text(seam_x + 6, 0.03, "left photo ends", color="gray", transform=ax.get_xaxis_transform())
    ax.set(title=f"Brightness across the panorama (mean of rows {row0} to {row0 + 9})",
           xlabel="x (column)", ylabel="gray value")
    ax.legend()
    fig.savefig(path, dpi=95)
    plt.close(fig)


def save_pyramid(pyramid, path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(16, 7.2), layout="constrained")
    for i, (ax, layer) in enumerate(zip(axes.flat, pyramid)):
        h, w = layer.shape[:2]
        if i < len(pyramid) - 1:
            # Detail can be negative, so gray 128 means "no change"
            ax.imshow(rgb(np.clip(layer * 3 + 128, 0, 255).astype(np.uint8)), interpolation="nearest")
            ax.set_title(f"Level {i}: detail (x3), {w}x{h}")
        else:
            ax.imshow(rgb(np.clip(layer, 0, 255).astype(np.uint8)), interpolation="nearest")
            ax.set_title(f"Level {i}: what is left (blurry), {w}x{h}")
        ax.axis("off")
    fig.suptitle("Laplacian pyramid of the left photo: fine detail first, big shapes last", fontsize=14)
    fig.savefig(path, dpi=85)
    plt.close(fig)


# -------------------------------------------------------------------- main
def main() -> None:
    OUT.mkdir(exist_ok=True)
    scene = load_scene(sys.argv)

    # --- 1. Two photos of the same scene ---
    left, right, (sx, sy), true_h = take_photos(scene)
    ph, pw = left.shape[:2]
    print("\n--- 1. Two photos ---")
    print(f"Scene {scene.shape}, left photo {left.shape} mean {left.mean():.1f}, "
          f"right photo {right.shape} mean {right.mean():.1f}")
    save("photo_left", left)
    save("photo_right", right)

    # --- 2. Matching and homography ---
    print("\n--- 2. Matching ---")
    hom, src, dst, inliers = find_homography(left, right)
    save("matches", draw_matches(left, right, src, dst, inliers))
    corners = np.float32([[0, 0], [pw, 0], [pw, ph], [0, ph]]).reshape(-1, 1, 2)
    placed = cv2.perspectiveTransform(corners, hom).reshape(-1, 2)
    truth_c = cv2.perspectiveTransform(corners, true_h).reshape(-1, 2)
    err = np.linalg.norm(placed - truth_c, axis=1)
    print("Homography (right -> left):\n" + np.array2string(hom, precision=5, suppress_small=True))
    print(f"Right photo corners land at {[(round(float(x)), round(float(y))) for x, y in placed]}")
    print(f"Corner error against the truth: mean {err.mean():.2f} px, max {err.max():.2f} px")

    # --- 3. Put both photos on one big canvas ---
    print("\n--- 3. Warping ---")
    every = np.vstack([placed, corners.reshape(-1, 2)])
    x_min, y_min = (int(v) for v in np.floor(every.min(axis=0)))
    x_max, y_max = (int(v) for v in np.ceil(every.max(axis=0)))
    cw, ch = x_max - x_min, y_max - y_min
    if cw > 3 * pw or ch > 3 * ph:
        sys.exit("The match is not reliable: try a photo with more detail.")
    ox, oy = -x_min, -y_min                              # where the left photo starts
    move = np.array([[1, 0, ox], [0, 1, oy], [0, 0, 1]], np.float64)
    big_l = np.zeros((ch, cw, 3), np.uint8)
    big_l[oy:oy + ph, ox:ox + pw] = left
    mask_l = np.zeros((ch, cw), bool)
    mask_l[oy:oy + ph, ox:ox + pw] = True
    big_r = cv2.warpPerspective(right, move @ hom, (cw, ch), flags=cv2.INTER_LINEAR)
    # A full white image warped the same way tells us where the photo is. Only
    # pure 255 counts: the outermost pixels are already mixed with black.
    mask_r = cv2.warpPerspective(np.full((ph, pw), 255, np.uint8), move @ hom, (cw, ch)) == 255
    both = mask_l & mask_r
    print(f"Canvas {cw}x{ch}, left photo starts at ({ox}, {oy})")
    print(f"Overlap: {both.sum():,} px = {100 * both.sum() / (pw * ph):.1f} % of a photo")
    save("warped_right", big_r)
    overlay = np.zeros_like(big_l)
    overlay[mask_l] = (200, 120, 40)
    overlay[mask_r] = (40, 140, 230)
    overlay[both] = (90, 200, 90)
    overlay = cv2.addWeighted(overlay, 0.45, np.where(mask_l[..., None], big_l, big_r), 0.55, 0)
    save("overlap_map", overlay)

    # Truth: the scene itself, moved to the canvas position (left photo's brightness)
    truth = cv2.warpAffine(scene, np.float32([[1, 0, ox - sx], [0, 1, oy - sy]]), (cw, ch))
    covered = mask_l | mask_r
    seam_x = ox + pw                                      # first column after the left photo
    seam_rows = mask_r[:, seam_x] & mask_r[:, seam_x - 1] & mask_l[:, seam_x - 1]
    scores = {}

    def score(name: str, img: np.ndarray) -> None:
        g = to_gray(img).astype(np.float32)
        jump = float(np.abs(g[seam_rows, seam_x] - g[seam_rows, seam_x - 1]).mean())
        error = float(cv2.absdiff(img, truth)[covered].mean())
        scores[name] = (jump, error)
        print(f"{name:<22} jump at the seam {jump:6.2f}   mean error {error:6.2f}")

    # --- 4. Simple join: left photo on top ---
    print("\n--- 4-7. Joining (jump = gray change across the seam) ---")
    score("truth (no seam)", truth)
    hard = big_r.copy()
    hard[mask_l] = big_l[mask_l]
    score("simple join", hard)
    save("join_simple", hard)

    # --- 5. Feather blending ---
    # Weight = distance to the edge of the photo: big in the middle, 0 at the edge
    def edge_distance(m):
        return cv2.distanceTransform(np.pad(m.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]

    dist_l, dist_r = edge_distance(mask_l), edge_distance(mask_r)
    alpha = dist_l / (dist_l + dist_r + 1e-5)
    feather = feather_numpy(big_l, big_r, dist_l, dist_r)
    score("feather", feather)
    save("join_feather", feather)
    cv_blend = cv2.blendLinear(big_l, big_r, dist_l, dist_r)
    diff = cv2.absdiff(feather, cv_blend)
    print(f"  NumPy feather vs cv2.blendLinear: max difference {diff.max()}, "
          f"identical values {100 * (diff == 0).mean():.2f} %")
    save_weights(alpha, both, OUT / "feather_weights.png")

    # --- 6. Exposure (gain) compensation ---
    mean_l, mean_r = float(big_l[both].mean()), float(big_r[both].mean())
    gain = mean_l / mean_r
    print(f"  Overlap means: left {mean_l:.2f}, right {mean_r:.2f} -> gain {gain:.3f} "
          f"(perfect would be 1/{BRIGHTER} = {1 / BRIGHTER:.3f})")
    fixed_r = cv2.convertScaleAbs(big_r, alpha=gain)
    hard_gain = fixed_r.copy()
    hard_gain[mask_l] = big_l[mask_l]
    score("gain + simple join", hard_gain)
    save("join_gain", hard_gain)
    final = feather_numpy(big_l, fixed_r, dist_l, dist_r)
    score("gain + feather", final)
    save("join_gain_feather", final)

    # --- 7. Multi-band blending ---
    # Fill the empty part of each photo with the other one, so no black leaks in
    full_l = np.where(mask_l[..., None], big_l, fixed_r)
    full_r = np.where(mask_r[..., None], fixed_r, big_l)
    bands, pyr = multiband(full_l, full_r, alpha > 0.5)
    bands[~covered] = 0
    score("gain + multi-band", bands)
    save("join_multiband", bands)
    print(f"  Pyramid sizes: {[f'{p.shape[1]}x{p.shape[0]}' for p in pyr]}, "
          f"rebuild error {np.abs(rebuild(pyr) - full_l).max():.4f}")
    save_pyramid(laplacian_pyramid(left, LEVELS), OUT / "laplacian_pyramid.png")

    # --- Micro details of the seam ---
    print("\n--- Micro details ---")
    rows = np.flatnonzero(seam_rows)
    sky_y = int(rows[0] + 30)
    save_seam_zoom(hard, feather, final, seam_x, sky_y, OUT / "pixel_zoom_seam.png")
    mid_y = int(ch * 0.62)                               # a spot with houses, not plain sky
    mid_x = int(np.flatnonzero(both[mid_y]).mean()) - PATCH // 2
    save_feather_zoom(big_l, big_r, alpha, feather, mid_x, mid_y, OUT / "pixel_zoom_feather.png")
    save_profile({"simple join": hard, "feather": feather, "gain + feather": final}, seam_x, sky_y,
                 OUT / "seam_profile.png")

    # --- 8. Crop, and compare with the ready-made Stitcher ---
    print("\n--- 8. Final panorama ---")
    y0, y1, x0, x1 = crop_valid(covered)
    pano = final[y0:y1, x0:x1].copy()
    print(f"Canvas {cw}x{ch} ({100 * (~covered).mean():.1f} % empty) -> cropped {pano.shape[1]}x{pano.shape[0]}")
    save("panorama", pano)
    cv2.setRNGSeed(SEED)
    status, auto = cv2.Stitcher_create(cv2.Stitcher_PANORAMA).stitch([left, right])
    if status == cv2.Stitcher_OK:
        print(f"cv2.Stitcher: OK, {auto.shape[1]}x{auto.shape[0]}, mean {auto.mean():.1f}")
        save("opencv_stitcher", auto)
    else:
        print(f"cv2.Stitcher failed with status {status}")
        auto = None

    # --- 9. Seamless cloning ---
    print("\n--- 9. Seamless cloning ---")
    balloon, bmask = make_balloon()
    save("balloon", balloon)
    save("balloon_mask", bmask)
    bh, bw = bmask.shape
    if pano.shape[0] < bh + 20 or pano.shape[1] < bw + 20:
        sys.exit("The panorama is too small for the balloon: try a taller photo.")
    # Top-left corner of the balloon photo inside the panorama
    bx, by = int(pano.shape[1] * 0.5) - bw // 2, 6
    place = (slice(by, by + bh), slice(bx, bx + bw))
    naive = pano.copy()
    naive[place][bmask > 0] = balloon[bmask > 0]
    save("clone_simple", naive)
    # seamlessClone wants the CENTER of the mask's bounding box, not of the photo
    mx, my, mw, mh = cv2.boundingRect(bmask)
    center = (bx + mx + mw // 2, by + my + mh // 2)
    # Careful: seamlessClone CHANGES the mask it gets, so always give it a copy
    used = bmask.copy()
    normal = cv2.seamlessClone(balloon, pano, used, center, cv2.NORMAL_CLONE)
    mixed = cv2.seamlessClone(balloon, pano, bmask.copy(), center, cv2.MIXED_CLONE)
    print(f"Mask pixels before seamlessClone {(bmask > 0).sum():,}, after {(used > 0).sum():,} (it edits the mask!)")
    save("clone_normal", normal)
    save("clone_mixed", mixed)

    mine = pano.copy()
    # OpenCV shrinks the mask by 3 pixels before solving, so do the same here
    small_mask = cv2.erode(bmask, np.ones((3, 3), np.uint8), iterations=3)
    mine[place], change = poisson_numpy(balloon, pano[place], small_mask)
    save("clone_numpy", mine)
    d = cv2.absdiff(mine, normal)[place][small_mask > 0]
    print(f"NumPy Poisson after {POISSON_STEPS} steps: last change {change:.5f}")
    print(f"NumPy vs cv2.seamlessClone: mean difference {d.mean():.2f}, max {d.max()}, "
          f"within 2 levels {100 * (d <= 2).mean():.1f} %")

    ring_in = (bmask > 0) & (cv2.erode(bmask, np.ones((3, 3), np.uint8)) == 0)
    ring_out = (bmask == 0) & (cv2.dilate(bmask, np.ones((3, 3), np.uint8)) > 0)
    for name, img in (("simple paste", naive), ("NORMAL_CLONE", normal), ("MIXED_CLONE", mixed), ("NumPy Poisson", mine)):
        g = to_gray(img)[place].astype(np.float32)
        red = img[place][48, bw // 2]                      # middle of the balloon
        print(f"  {name:<14} ring just inside {g[ring_in].mean():.1f}, just outside {g[ring_out].mean():.1f}, "
              f"balloon center BGR {tuple(int(v) for v in red)}")
    # Micro patch on the left border of the mask
    zy, zx = my + mh // 2 - PATCH // 2, mx - PATCH // 2
    save_clone_zoom(naive, normal, bx + zx, by + zy, bmask[zy:zy + PATCH, zx:zx + PATCH] > 0,
                    OUT / "pixel_zoom_clone.png")

    # --- Summary grid ---
    panels = [("1. Left photo", left), ("2. Right photo (tilted, brighter)", right),
              ("3. Matches (green = kept)", draw_matches(left, right, src, dst, inliers)),
              ("4. Overlap (green)", overlay), ("5. Simple join: seam visible", hard),
              ("6. Feather", feather), ("7. Gain + feather", final), ("8. Gain + multi-band", bands),
              ("9. Final panorama (cropped)", pano), ("10. Simple paste", naive),
              ("11. Seamless clone", normal), ("12. Mixed clone", mixed)]
    fig, axes = plt.subplots(4, 3, figsize=(18, 15), layout="constrained")
    for ax, (title, im) in zip(axes.flat, panels):
        ax.imshow(rgb(im))
        ax.set_title(f"{title}\n{im.shape[1]}x{im.shape[0]}", fontsize=11)
        ax.axis("off")
    fig.suptitle("Day 14 - Image Stitching and Blending", fontsize=18)
    fig.savefig(OUT / "day14_summary.png", dpi=85)
    plt.close(fig)
    print(f"\nSaved {len(list(OUT.glob('*.png')))} images to {OUT}")


if __name__ == "__main__":
    main()
