"""
Day 13 - Feature Detection and Matching
=======================================
Goal: find special points (corners) in an image, describe each one with a
short code, and use the codes to find the SAME points in another image. The
mini project finds a poster inside a messy scene.

What this script does:
  1. Loads an image of an object (your own, or a generated poster) and builds
     a scene where it is rotated, tilted, smaller, darker and noisier
  2. Harris: compares a flat area, an edge and a corner using gradients
  3. Builds the Harris corner score from scratch with NumPy and compares it
     with cv2.cornerHarris
  4. Shows what the Harris threshold does
  5. FAST: checks the ring of 16 pixels that ORB uses to find corners
  6. ORB: finds keypoints (position, size, angle) and 256-bit descriptors
  7. Matches descriptors by counting different bits (Hamming distance), from
     scratch and with cv2.BFMatcher, then removes bad matches (ratio test)
  8. Uses RANSAC to find the poster in the scene and measures the error
  9. Tests how well ORB survives rotation and scaling

Usage:
  python Day13_Feature_Detection/main.py                  # generated sample
  python Day13_Feature_Detection/main.py path/to/img.jpg  # your own object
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

PATCH = 8          # size of the zoomed patches
SEED = 13          # fixed random seed so every run gives the same numbers
MAX_SIDE = 360     # the object is shrunk to this size so it fits in the scene
SCENE_W, SCENE_H = 640, 480

HARRIS_BLOCK = 3   # gradients are summed over a 3x3 window
HARRIS_K = 0.04    # the usual constant in the Harris formula
RATIO = 0.75       # ratio test: best match must be clearly better than 2nd best
OBJECT_FEATURES = 500   # how many keypoints ORB may keep in the object
SCENE_FEATURES = 2000   # more for the scene: clutter also uses up keypoints
GOOD_PX = 4.0      # a match is "correct" if it lands within 4 px of the truth

# The 16 pixels of the FAST ring, as (dx, dy), clockwise from the top
RING = [(0, -3), (1, -3), (2, -2), (3, -1), (3, 0), (3, 1), (2, 2), (1, 3),
        (0, 3), (-1, 3), (-2, 2), (-3, 1), (-3, 0), (-3, -1), (-2, -2), (-1, -3)]


# ---------------------------------------------------------------- samples
def add_noise(img: np.ndarray, sigma: float) -> np.ndarray:
    rng = np.random.default_rng(SEED)
    noisy = img.astype(np.float32) + rng.normal(0, sigma, img.shape)
    return np.clip(noisy, 0, 255).astype(np.uint8)


def make_poster(width: int = 260, height: int = 340) -> np.ndarray:
    """A poster with many different corners, plus some flat areas."""
    img = np.full((height, width, 3), (215, 235, 245), np.uint8)       # cream (BGR)
    cv2.rectangle(img, (0, 0), (width - 1, 62), (110, 60, 30), -1)     # title bar
    cv2.putText(img, "SPACE", (22, 46), cv2.FONT_HERSHEY_DUPLEX, 1.5, (255, 255, 255), 3, cv2.LINE_AA)
    cv2.rectangle(img, (18, 78), (242, 230), (70, 35, 25), -1)         # night sky
    cv2.circle(img, (185, 125), 30, (90, 190, 240), -1, cv2.LINE_AA)   # planet
    cv2.ellipse(img, (185, 125), (48, 11), -20, 0, 360, (200, 220, 240), 3, cv2.LINE_AA)
    rocket = np.array([[70, 95], [90, 130], [90, 185], [108, 212], [32, 212], [50, 185], [50, 130]])
    cv2.fillPoly(img, [rocket], (230, 230, 230), cv2.LINE_AA)
    cv2.rectangle(img, (60, 135), (80, 155), (60, 60, 220), -1)        # window
    rng = np.random.default_rng(SEED)
    for _ in range(22):                                                # square stars
        x, y, s = int(rng.integers(115, 232)), int(rng.integers(162, 220)), int(rng.integers(2, 6))
        cv2.rectangle(img, (x, y), (x + s, y + s), (int(rng.integers(120, 255)),) * 3, -1)
    cv2.putText(img, "Open Day 13", (20, 262), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (40, 40, 160), 2, cv2.LINE_AA)
    cv2.putText(img, "Hall B  10:30", (20, 290), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (60, 60, 60), 2, cv2.LINE_AA)
    for i in range(12):                                                # ticket code
        if rng.random() < 0.65:
            cv2.rectangle(img, (20 + i * 18, 304), (31 + i * 18, 304 + int(rng.integers(8, 24))), (30, 30, 30), -1)
    return add_noise(cv2.GaussianBlur(img, (3, 3), 0), 2)


def make_scene(obj: np.ndarray):
    """Place the object in a cluttered scene. Returns (scene, true homography)."""
    rng = np.random.default_rng(SEED + 1)
    scene = np.full((SCENE_H, SCENE_W, 3), (150, 165, 170), np.uint8)
    for i in range(45):                                                # clutter
        x, y = int(rng.integers(0, SCENE_W)), int(rng.integers(0, SCENE_H))
        color = tuple(int(v) for v in rng.integers(30, 240, 3))
        s = int(rng.integers(12, 50))
        if i % 3 == 0:
            cv2.circle(scene, (x, y), s // 2, color, -1, cv2.LINE_AA)
        elif i % 3 == 1:
            box = cv2.boxPoints(((x, y), (s, s * 1.5), float(rng.integers(0, 90))))
            cv2.fillPoly(scene, [box.astype(np.int32)], color, cv2.LINE_AA)
        else:
            cv2.putText(scene, "Day" if i % 2 else "SALE", (x - 30, y), cv2.FONT_HERSHEY_SIMPLEX,
                        0.9, color, 2, cv2.LINE_AA)

    # Where the 4 object corners land: rotate, shrink, then push two corners a
    # little to imitate a camera that looks from the side (perspective).
    h, w = obj.shape[:2]
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    m = cv2.getRotationMatrix2D((w / 2, h / 2), 25, 0.85)
    dst = (m[:, :2] @ src.T).T + m[:, 2] + (330 - w / 2, 240 - h / 2)
    dst[1] += (-8, 14)
    dst[2] += (-10, -8)
    true_h = cv2.getPerspectiveTransform(src, np.float32(dst))
    warped = cv2.warpPerspective(obj, true_h, (SCENE_W, SCENE_H), flags=cv2.INTER_AREA)
    mask = cv2.warpPerspective(np.full((h, w), 255, np.uint8), true_h, (SCENE_W, SCENE_H))
    scene[mask > 127] = warped[mask > 127]
    scene = cv2.convertScaleAbs(scene, alpha=0.8, beta=5)              # darker room
    return add_noise(scene, 5), true_h


def load_object(argv: list[str]) -> np.ndarray:
    if len(argv) > 1:
        img = cv2.imread(argv[1])
        if img is None:
            sys.exit(f"Could not read image: {argv[1]}")
        scale = MAX_SIDE / max(img.shape[:2])
        if scale < 1:
            img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        return img
    return make_poster()


# ----------------------------------------------------------- from scratch
def harris_numpy(gray: np.ndarray):
    """Harris score for every pixel. Returns (R, Sxx, Syy, Sxy)."""
    g = np.pad(gray.astype(np.float64), 1, mode="reflect")
    # Sobel gradients written with slices: right minus left, bottom minus top
    ix = (g[:-2, 2:] + 2 * g[1:-1, 2:] + g[2:, 2:]) - (g[:-2, :-2] + 2 * g[1:-1, :-2] + g[2:, :-2])
    iy = (g[2:, :-2] + 2 * g[2:, 1:-1] + g[2:, 2:]) - (g[:-2, :-2] + 2 * g[:-2, 1:-1] + g[:-2, 2:])
    scale = 1.0 / (4 * HARRIS_BLOCK * 255)     # same scaling as OpenCV (keeps numbers small)
    ix, iy = ix * scale, iy * scale

    def window_sum(a):                         # sum over the 3x3 neighbourhood
        p = np.pad(a, 1, mode="reflect")
        h, w = a.shape
        return sum(p[dy:dy + h, dx:dx + w] for dy in range(3) for dx in range(3))

    sxx, syy, sxy = window_sum(ix * ix), window_sum(iy * iy), window_sum(ix * iy)
    det = sxx * syy - sxy ** 2
    trace = sxx + syy
    return det - HARRIS_K * trace ** 2, sxx, syy, sxy


def hamming_numpy(d1: np.ndarray, d2: np.ndarray) -> np.ndarray:
    """Number of different bits between every descriptor in d1 and every one in d2."""
    bits1 = np.unpackbits(d1, axis=1).astype(np.int32)   # 32 bytes -> 256 bits
    bits2 = np.unpackbits(d2, axis=1).astype(np.int32)
    # different bits = ones in a + ones in b - 2 * (ones in both)
    return bits1.sum(1)[:, None] + bits2.sum(1)[None, :] - 2 * bits1 @ bits2.T


def longest_arc(flags) -> int:
    """Longest run of True on a ring (the end connects back to the start)."""
    best = run = 0
    for f in list(flags) * 2:
        run = run + 1 if f else 0
        best = max(best, run)
    return min(best, len(flags))


# ---------------------------------------------------------------- helpers
def rgb(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def save(name: str, img: np.ndarray) -> None:
    cv2.imwrite(str(OUT / f"{name}.png"), img)


def patch_start(center: int, limit: int, size: int = PATCH) -> int:
    return int(np.clip(center - size // 2, 0, limit - size))


def show_patch(ax, patch, x0, y0, title, cmap="gray", vmin=0, vmax=255, fontsize=10) -> None:
    """Zoomed patch with the number written on every pixel."""
    ax.imshow(patch, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
    ax.set_title(title)
    ax.set_xticks(range(patch.shape[1]), range(x0, x0 + patch.shape[1]))
    ax.set_yticks(range(patch.shape[0]), range(y0, y0 + patch.shape[0]))
    ax.set_xlabel("x (column)")
    ax.set_ylabel("y (row)")
    for (yy, xx), v in np.ndenumerate(patch):
        bright = (v - vmin) / max(vmax - vmin, 1e-9) > 0.5
        ax.text(xx, yy, str(int(round(float(v)))), ha="center", va="center", fontsize=fontsize,
                color="black" if bright else "white")


def corner_points(score: np.ndarray, fraction: float) -> np.ndarray:
    """(x, y) of pixels above fraction*max that are also the best in their 7x7 area."""
    local_max = cv2.dilate(score, np.ones((7, 7), np.uint8))
    ys, xs = np.nonzero((score > fraction * score.max()) & (score == local_max))
    return np.column_stack([xs, ys])


def draw_points(img, points, color=(0, 0, 255), radius=4) -> np.ndarray:
    out = img.copy()
    for x, y in points:
        cv2.circle(out, (int(x), int(y)), radius, color, 1, cv2.LINE_AA)
    return out


def project(points: np.ndarray, hom: np.ndarray) -> np.ndarray:
    return cv2.perspectiveTransform(np.float32(points).reshape(-1, 1, 2), hom).reshape(-1, 2)


def match_error(matches, kp1, kp2, true_h) -> np.ndarray:
    """Distance in px between where each match landed and where it should be."""
    if not matches:
        return np.empty(0)
    src = np.float32([kp1[m.queryIdx].pt for m in matches])
    dst = np.float32([kp2[m.trainIdx].pt for m in matches])
    return np.linalg.norm(project(src, true_h) - dst, axis=1)


def ratio_matches(d1, d2) -> list:
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(d1, d2, k=2)
    return [p[0] for p in pairs if len(p) == 2 and p[0].distance < RATIO * p[1].distance]


def draw_matches(obj, kp1, scene, kp2, matches, good) -> np.ndarray:
    """Object left, scene right. Green lines = correct, red lines = wrong."""
    h = max(obj.shape[0], scene.shape[0])
    w1 = obj.shape[1]
    canvas = np.full((h, w1 + scene.shape[1], 3), 40, np.uint8)
    canvas[:obj.shape[0], :w1] = obj
    canvas[:scene.shape[0], w1:] = scene
    for wanted, color in ((False, (60, 60, 255)), (True, (60, 220, 60))):   # green on top
        for m, ok in zip(matches, good):
            if bool(ok) == wanted:
                x1, y1 = kp1[m.queryIdx].pt
                x2, y2 = kp2[m.trainIdx].pt
                cv2.line(canvas, (round(x1), round(y1)), (round(x2) + w1, round(y2)), color, 1, cv2.LINE_AA)
    return canvas


# ----------------------------------------------------- micro-detail images
def save_corner_types(obj, gray, score, sxx, syy, sxy, path) -> None:
    """Flat area, edge and corner: same formula, very different scores."""
    b = 8                                                     # stay away from the border
    inner = (slice(b, -b), slice(b, -b))
    trace = sxx + syy
    spots = {"flat": trace[inner].argmin(), "edge": score[inner].argmin(), "corner": score[inner].argmax()}
    fig, axes = plt.subplots(1, 4, figsize=(23, 6.6), layout="constrained")
    full = rgb(obj)
    print(f"{'place':<8}{'(x, y)':<13}{'Sxx':>8}{'Syy':>8}{'Sxy':>9}{'L1':>9}{'L2':>9}{'R':>10}")
    for ax, (name, idx) in zip(axes[1:], spots.items()):
        y, x = (int(v) + b for v in np.unravel_index(idx, score[inner].shape))
        m = np.array([[sxx[y, x], sxy[y, x]], [sxy[y, x], syy[y, x]]])
        l2, l1 = np.linalg.eigvalsh(m)                        # smaller first
        print(f"{name:<8}{f'({x}, {y})':<13}{m[0, 0]:8.4f}{m[1, 1]:8.4f}{m[0, 1]:9.4f}"
              f"{l1:9.4f}{l2:9.4f}{score[y, x]:10.5f}")
        x0, y0 = patch_start(x, gray.shape[1]), patch_start(y, gray.shape[0])
        cv2.rectangle(full, (x0 - 2, y0 - 2), (x0 + PATCH + 1, y0 + PATCH + 1), (255, 0, 0), 2)
        # Labels go above / below the box so that neighbours do not overlap
        tx = int(np.clip(x0 - 14, 2, max(2, gray.shape[1] - 62)))
        ty = y0 + 26 if name == "flat" else y0 - 7
        for color, thick in (((0, 0, 0), 4), ((255, 255, 0), 1)):
            cv2.putText(full, name, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, thick, cv2.LINE_AA)
        show_patch(ax, gray[y0:y0 + PATCH, x0:x0 + PATCH], x0, y0,
                   f"{name.upper()}: L1={l1:.4f}, L2={l2:.4f}\nR = {score[y, x]:.5f}")
        ax.add_patch(plt.Rectangle((x - x0 - 1.5, y - y0 - 1.5), 3, 3, fill=False,
                                   edgecolor="red", linewidth=2.5))
    axes[0].imshow(full)
    axes[0].set_title("Red boxes = the three patches")
    fig.suptitle("Micro detail: flat, edge or corner? (red square = the 3x3 window that is summed)", fontsize=15)
    fig.savefig(path, dpi=90)
    plt.close(fig)


def save_harris_zoom(obj, gray, score, path) -> None:
    b = 8
    y, x = (int(v) + b for v in np.unravel_index(score[b:-b, b:-b].argmax(), score[b:-b, b:-b].shape))
    x0, y0 = patch_start(x, gray.shape[1]), patch_start(y, gray.shape[0])
    s = score[y0:y0 + PATCH, x0:x0 + PATCH] * 1000
    print(f"Best corner at ({x}, {y}), patch at x={x0}, y={y0}: R*1000 from {s.min():.2f} to {s.max():.0f}, "
          f"gray there = {gray[y, x]}")
    fig, axes = plt.subplots(1, 3, figsize=(18, 6.6), layout="constrained")
    full = rgb(obj)
    cv2.rectangle(full, (x0 - 2, y0 - 2), (x0 + PATCH + 1, y0 + PATCH + 1), (255, 0, 0), 2)
    axes[0].imshow(full)
    axes[0].set_title(f"Red box = {PATCH}x{PATCH} patch at (x={x0}, y={y0})")
    show_patch(axes[1], gray[y0:y0 + PATCH, x0:x0 + PATCH], x0, y0, "Gray values")
    show_patch(axes[2], s, x0, y0, "Harris score R x 1000", cmap="inferno", vmin=s.min(), vmax=s.max())
    fig.suptitle("Micro detail: the score is highest where two edges meet", fontsize=15)
    fig.savefig(path, dpi=100)
    plt.close(fig)


def save_fast_zoom(obj, gray, kps, path, t: int = 20) -> None:
    """The ring of 16 pixels around one keypoint."""
    # Octave 0 = found on the full-size image, so the pixel position is exact
    kp = max((k for k in kps if k.octave == 0), key=lambda k: k.response, default=None)
    if kp is None:
        return
    x, y = int(round(kp.pt[0])), int(round(kp.pt[1]))
    center = int(gray[y, x])
    ring = np.array([int(gray[y + dy, x + dx]) for dx, dy in RING])
    brighter, darker = ring > center + t, ring < center - t
    print(f"FAST ring at ({x}, {y}): center={center}, ring={ring.tolist()}")
    print(f"  brighter than {center + t}: {brighter.sum()} (longest arc {longest_arc(brighter)}), "
          f"darker than {center - t}: {darker.sum()} (longest arc {longest_arc(darker)}); need 9 in a row")
    size = 9
    x0, y0 = x - size // 2, y - size // 2
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 7), layout="constrained")
    full = rgb(obj)
    cv2.rectangle(full, (x0 - 2, y0 - 2), (x0 + size + 1, y0 + size + 1), (255, 0, 0), 2)
    axes[0].imshow(full)
    axes[0].set_title(f"Red box = {size}x{size} patch at (x={x0}, y={y0})")
    show_patch(axes[1], gray[y0:y0 + size, x0:x0 + size], x0, y0,
               f"Center (red) = {center}. Ring: orange = brighter by >{t},\nblue = darker by >{t}, gray = similar")
    axes[1].add_patch(plt.Rectangle((3.5, 3.5), 1, 1, fill=False, edgecolor="red", linewidth=3.5))
    for (dx, dy), br, da in zip(RING, brighter, darker):
        color = "darkorange" if br else "deepskyblue" if da else "gray"
        axes[1].add_patch(plt.Rectangle((4 + dx - 0.44, 4 + dy - 0.44), 0.88, 0.88, fill=False,
                                        edgecolor=color, linewidth=3))
    fig.suptitle("Micro detail: FAST looks at a ring of 16 pixels", fontsize=15)
    fig.savefig(path, dpi=100)
    plt.close(fig)


def save_descriptor_zoom(d1, d2, good_match, all_dist, path) -> None:
    """Two matching descriptors as 16x16 bits, and the bits that differ."""
    q, t = good_match.queryIdx, good_match.trainIdx
    a = np.unpackbits(d1[q]).reshape(16, 16)
    b = np.unpackbits(d2[t]).reshape(16, 16)
    diff = a ^ b
    print(f"Descriptor example: object keypoint #{q} vs scene keypoint #{t}")
    print(f"  first 4 bytes: object {d1[q][:4].tolist()}, scene {d2[t][:4].tolist()}")
    print(f"  first byte in bits: {d1[q][0]:08b} vs {d2[t][0]:08b}")
    print(f"  different bits = {diff.sum()} of 256; average distance to all scene keypoints = {all_dist[q].mean():.1f}")
    fig, axes = plt.subplots(1, 3, figsize=(18, 6.6), layout="constrained")
    for ax, bits, title, cmap in ((axes[0], a, "Object keypoint: 256 bits", "gray"),
                                  (axes[1], b, "Same point in the scene: 256 bits", "gray"),
                                  (axes[2], diff, f"XOR: {diff.sum()} bits are different (1 = different)", "inferno")):
        ax.imshow(bits, cmap=cmap, vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(title)
        ax.set_xticks(range(0, 16, 2))
        ax.set_yticks(range(0, 16, 2))
        ax.set_xlabel("bit in the row (one row = 2 bytes)")
        for (yy, xx), v in np.ndenumerate(bits):
            ax.text(xx, yy, str(int(v)), ha="center", va="center", fontsize=8, color="black" if v else "white")
    fig.suptitle("Micro detail: a descriptor is 256 yes/no answers", fontsize=15)
    fig.savefig(path, dpi=90)
    plt.close(fig)


def save_distance_histogram(dist_good, dist_bad, path) -> None:
    fig, ax = plt.subplots(figsize=(10, 4.5))
    bins = np.arange(0, 129, 4)
    ax.hist([dist_good, dist_bad], bins=bins, stacked=True, color=["tab:green", "tab:red"],
            label=[f"correct matches ({len(dist_good)})", f"wrong matches ({len(dist_bad)})"])
    ax.set_xlabel("Hamming distance (number of different bits)")
    ax.set_ylabel("Number of matches")
    ax.set_title("Best match of every object keypoint: small distance = usually correct")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


# --------------------------------------------------------- robustness test
def robustness(gray, orb, kp1, d1, path) -> None:
    """Rotate / resize the object and check how many matches are still correct."""
    h, w = gray.shape

    def test(angle, scale):
        side = int(np.ceil(np.hypot(h, w) * max(scale, 1))) + 40
        # Whole-pixel shift, so "angle 0, scale 1" is an exact copy of the object
        m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)
        m[:, 2] += ((side - w) // 2, (side - h) // 2)
        flags = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
        if scale < 1:                          # blur first, so shrinking does not alias
            sigma = 0.5 / scale
            src = cv2.GaussianBlur(gray, (0, 0), sigma)
        else:
            src = gray
        moved = cv2.warpAffine(src, m, (side, side), flags=flags, borderValue=128)
        kp2, d2 = orb.detectAndCompute(moved, None)
        if d2 is None or len(kp2) < 2:
            return 0, 0
        matches = ratio_matches(d1, d2)
        err = match_error(matches, kp1, kp2, np.vstack([m, [0, 0, 1]]))
        return int((err < GOOD_PX).sum()), len(matches)

    angles = list(range(0, 181, 30))
    scales = [0.25, 0.35, 0.5, 0.7, 1.0, 1.4, 2.0]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.6), sharey=True)
    for ax, values, unit in ((axes[0], angles, "angle"), (axes[1], scales, "scale")):
        results = [test(v, 1.0) if unit == "angle" else test(0, v) for v in values]
        print(f"{unit}: " + ", ".join(f"{v} -> {c}/{n}" for v, (c, n) in zip(values, results)))
        xs = np.arange(len(values))
        ax.bar(xs, [c for c, _ in results], color="tab:green", width=0.65)
        for x, (c, n) in zip(xs, results):
            ax.text(x, c + 5, f"{c}\nof {n}", ha="center", va="bottom", fontsize=9)
        ax.set_xticks(xs, [f"{v}°" if unit == "angle" else f"x{v}" for v in values])
        ax.set_xlabel("rotation" if unit == "angle" else "size")
        ax.set_title("Rotating the object" if unit == "angle" else "Resizing the object")
        ax.margins(y=0.18)
    axes[0].set_ylabel("Correct matches")
    fig.suptitle("How well does ORB survive changes? (correct matches of all matches kept)")
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


# ------------------------------------------------------------------- main
def main() -> None:
    OUT.mkdir(exist_ok=True)
    obj = load_object(sys.argv)
    scene, true_h = make_scene(obj)
    if len(sys.argv) == 1:
        cv2.imwrite(str(HERE / "sample.png"), obj)
        cv2.imwrite(str(HERE / "sample_scene.png"), scene)
    gray = cv2.cvtColor(obj, cv2.COLOR_BGR2GRAY)
    scene_gray = cv2.cvtColor(scene, cv2.COLOR_BGR2GRAY)
    print("\n--- Images ---")
    print(f"Object {obj.shape}, mean gray {gray.mean():.1f}   Scene {scene.shape}, mean gray {scene_gray.mean():.1f}")

    # --- 1. Harris from scratch vs OpenCV ---
    print("\n--- Harris corners ---")
    mine, sxx, syy, sxy = harris_numpy(gray)
    score = cv2.cornerHarris(gray, blockSize=HARRIS_BLOCK, ksize=3, k=HARRIS_K)
    if score.max() <= 0:
        sys.exit("This image has no corners at all. Try a photo with more detail.")
    print(f"R from {score.min():.5f} to {score.max():.5f}")
    print(f"NumPy vs OpenCV: max difference = {np.abs(mine - score).max():.2e}")
    save_corner_types(obj, gray, mine, sxx, syy, sxy, OUT / "pixel_zoom_corner_types.png")

    fig, ax = plt.subplots(figsize=(7, 7.4))
    lim = float(np.percentile(np.abs(score), 99.5))
    im = ax.imshow(score, cmap="RdBu_r", vmin=-lim, vmax=lim)
    ax.set_title("Harris score: red = corner (R > 0), blue = edge (R < 0), white = flat")
    ax.title.set_fontsize(10)
    fig.colorbar(im, ax=ax, shrink=0.8, label="R")
    fig.tight_layout()
    fig.savefig(OUT / "harris_response.png", dpi=100)
    plt.close(fig)
    save_harris_zoom(obj, gray, score, OUT / "pixel_zoom_harris.png")

    levels = (0.01, 0.2, 0.5)
    fig, axes = plt.subplots(1, 3, figsize=(15, 6.8))
    corners = {}
    for ax, f in zip(axes, levels):
        corners[f] = corner_points(score, f)
        print(f"threshold {f} x max: {(score > f * score.max()).sum():,} pixels -> {len(corners[f])} corners")
        ax.imshow(rgb(draw_points(obj, corners[f])))
        ax.set_title(f"R > {f} x max: {len(corners[f])} corners")
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUT / "harris_thresholds.png", dpi=90)
    plt.close(fig)
    harris_img = draw_points(obj, corners[0.01])
    save("harris_corners", harris_img)

    # --- 2. ORB keypoints ---
    print("\n--- ORB keypoints ---")
    orb = cv2.ORB_create(nfeatures=OBJECT_FEATURES)
    orb_scene = cv2.ORB_create(nfeatures=SCENE_FEATURES)
    kp1, d1 = orb.detectAndCompute(gray, None)
    kp2, d2 = orb_scene.detectAndCompute(scene_gray, None)
    if d1 is None or d2 is None or len(kp1) < 4 or len(kp2) < 4:
        sys.exit("ORB found too few keypoints. Try a photo with more detail.")
    print(f"Object: {len(kp1)} keypoints, descriptors {d1.shape} {d1.dtype}   Scene: {len(kp2)} keypoints")
    print(f"Memory per descriptor: {d1.shape[1]} bytes = {d1.shape[1] * 8} bits")
    octaves = np.bincount([k.octave for k in kp1], minlength=8)
    print(f"Object keypoints per pyramid level 0..7: {octaves.tolist()}")
    top = max(kp1, key=lambda k: k.response)
    print(f"Strongest keypoint: position ({top.pt[0]:.1f}, {top.pt[1]:.1f}), size {top.size:.1f}, "
          f"angle {top.angle:.1f} deg, level {top.octave}")
    rich = cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
    strongest = sorted(kp1, key=lambda k: -k.response)[:80]
    kp_obj = cv2.drawKeypoints(obj, strongest, None, (0, 200, 0), rich)
    kp_scene = cv2.drawKeypoints(scene, kp2, None, (0, 255, 255))
    save("orb_keypoints_object", kp_obj)
    save("orb_keypoints_scene", kp_scene)
    save_fast_zoom(obj, gray, kp1, OUT / "pixel_zoom_fast.png")

    # --- 3. Matching ---
    print("\n--- Matching (Hamming distance) ---")
    dist = hamming_numpy(d1, d2)
    all_matches = cv2.BFMatcher(cv2.NORM_HAMMING).match(d1, d2)
    cv_dist = np.array([m.distance for m in all_matches])
    print(f"Distance table {dist.shape} = {dist.size:,} comparisons")
    print(f"NumPy vs BFMatcher: same best distance for {np.mean(dist.min(1) == cv_dist) * 100:.1f} % of keypoints")
    good_all = match_error(all_matches, kp1, kp2, true_h) < GOOD_PX
    print(f"All best matches:  {len(all_matches)}, correct {good_all.sum()} ({good_all.mean() * 100:.1f} %)")
    if good_all.any() and (~good_all).any():
        print(f"  mean distance: correct {cv_dist[good_all].mean():.1f} bits, wrong {cv_dist[~good_all].mean():.1f} bits")
    save_distance_histogram(cv_dist[good_all], cv_dist[~good_all], OUT / "distance_histogram.png")

    kept = ratio_matches(d1, d2)
    good_kept = match_error(kept, kp1, kp2, true_h) < GOOD_PX
    if len(kept) < 4:
        sys.exit("Fewer than 4 matches survived the ratio test, so the object cannot be located.")
    print(f"After ratio test:  {len(kept)}, correct {good_kept.sum()} ({good_kept.mean() * 100:.1f} %)")
    for label, ok in (("kept", True), ("rejected", False)):
        kept_ids = {m.queryIdx for m in kept}
        q = next((m.queryIdx for m in all_matches if (m.queryIdx in kept_ids) == ok), None)
        if q is not None:
            best, second = np.sort(dist[q])[:2]
            print(f"  {label} example: keypoint #{q}, best {best}, second {second}, ratio {best / max(second, 1):.2f}")
    all_img = draw_matches(obj, kp1, scene, kp2, all_matches, good_all)
    ratio_img = draw_matches(obj, kp1, scene, kp2, kept, good_kept)
    save("matches_all", all_img)
    save("matches_ratio", ratio_img)
    best_match = min(kept, key=lambda m: m.distance)
    save_descriptor_zoom(d1, d2, best_match, dist, OUT / "pixel_zoom_descriptor.png")

    # --- 4. Find the object with RANSAC ---
    print("\n--- Finding the object (homography + RANSAC) ---")
    src = np.float32([kp1[m.queryIdx].pt for m in kept])
    dst = np.float32([kp2[m.trainIdx].pt for m in kept])
    cv2.setRNGSeed(SEED)
    found_h, inlier_mask = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
    if found_h is None:
        sys.exit("RANSAC could not find a consistent position for the object.")
    inlier_mask = inlier_mask.ravel().astype(bool)
    inliers = [m for m, ok in zip(kept, inlier_mask) if ok]
    good_in = match_error(inliers, kp1, kp2, true_h) < GOOD_PX
    print(f"RANSAC inliers:    {len(inliers)} of {len(kept)}, correct {good_in.sum()} ({good_in.mean() * 100:.1f} %)")
    if len(inliers) < 15:
        print("  Few inliers: do not trust the position (the object needs more texture).")
    save("matches_ransac", draw_matches(obj, kp1, scene, kp2, inliers, good_in))
    h, w = gray.shape
    box = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    found, true = project(box, found_h), project(box, true_h)
    errors = np.linalg.norm(found - true, axis=1)
    for name, f, t, e in zip(("top-left", "top-right", "bottom-right", "bottom-left"), found, true, errors):
        print(f"  {name:<13} found ({f[0]:.1f}, {f[1]:.1f})  true ({t[0]:.1f}, {t[1]:.1f})  error {e:.2f} px")
    print(f"  mean corner error = {errors.mean():.2f} px")
    result = scene.copy()
    cv2.polylines(result, [found.round().astype(np.int32)], True, (0, 255, 0), 4, cv2.LINE_AA)
    save("object_found", result)

    # --- 5. Robustness ---
    print("\n--- Robustness (correct / kept matches) ---")
    robustness(gray, orb_scene, kp1, d1, OUT / "robustness.png")

    # --- Summary grid ---
    heat = cv2.applyColorMap(cv2.convertScaleAbs(np.clip(score, 0, lim), alpha=255 / lim), cv2.COLORMAP_INFERNO)
    panels = [("Object", obj), ("Harris score (corners glow)", heat),
              (f"Harris corners: {len(corners[0.01])}", harris_img), ("ORB: 80 strongest keypoints", kp_obj),
              ("Scene", scene), (f"All matches: {good_all.mean() * 100:.0f} % correct", all_img),
              (f"Ratio test: {good_kept.mean() * 100:.0f} % correct", ratio_img), ("Object found", result)]
    fig, axes = plt.subplots(2, 4, figsize=(20, 9.6), height_ratios=(1.25, 1))
    for ax, (title, im) in zip(axes.flat, panels):
        ax.imshow(rgb(im))
        ax.set_title(title, fontsize=13)
        ax.axis("off")
    fig.suptitle("Day 13 - Feature Detection and Matching", fontsize=18)
    fig.tight_layout()
    fig.savefig(OUT / "day13_summary.png", dpi=100)
    plt.close(fig)
    print(f"\nSaved {len(list(OUT.glob('*.png')))} images to {OUT}")


if __name__ == "__main__":
    main()
