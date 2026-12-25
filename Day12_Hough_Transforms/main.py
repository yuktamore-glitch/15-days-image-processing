"""
Day 12 - Hough Transforms
=========================
Goal: find perfect SHAPES (straight lines and circles) in an edge image by
letting every edge pixel VOTE. The mini projects are a lane line detector and
a coin finder.

What this script does:
  1. Loads an image (your own, or a generated road scene with a solid left
     lane line, a dashed right lane line and some distracting edges)
  2. Finds edges with Canny and keeps only the road area (region of interest)
  3. Line voting: one pixel (x, y) votes for every line through it, using
     rho = x*cos(theta) + y*sin(theta). Real lines collect many votes.
  4. Builds the vote table (accumulator) from scratch with NumPy and compares
     it with OpenCV's votes
  5. cv2.HoughLines (endless lines) vs cv2.HoughLinesP (short segments)
  6. Lane detector: split segments into left / right by slope, then fit one
     line per side
  7. Circles: cv2.HoughCircles on a tray of coins, 3 strictness levels, and a
     from-scratch vote table for one known radius
  8. Saves micro-detail images: edge pixel values, and the real vote counts
     around a line peak and around a circle peak

Usage:
  python Day12_Hough_Transforms/main.py                  # generated samples
  python Day12_Hough_Transforms/main.py path/to/img.jpg  # your own photo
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

PATCH = 8       # size of the zoomed patches
SEED = 12       # fixed random seed so every run gives the same numbers
MAX_SIDE = 800  # bigger photos are shrunk so the script stays fast

# Center lines of the two painted lanes in the sample: (bottom point, top point)
TRUE_LEFT = ((120, 399), (300, 170))
TRUE_RIGHT = ((540, 399), (345, 170))

# Coins in the second sample: (center x, center y, radius)
TRUE_COINS = [(80, 85, 45), (200, 75, 32), (310, 90, 38), (90, 225, 34),
              (205, 215, 45), (320, 230, 26), (415, 160, 32)]


# ---------------------------------------------------------------- samples
def add_noise(img: np.ndarray, sigma: float) -> np.ndarray:
    rng = np.random.default_rng(SEED)
    noisy = img.astype(np.float32) + rng.normal(0, sigma, img.shape)
    return np.clip(noisy, 0, 255).astype(np.uint8)


def paint_stripe(img, line, t0: float, t1: float) -> None:
    """Paint part of a lane line. It gets thinner far away, like on a real road."""
    (xb, yb), (xt, yt) = line

    def edge_points(t):
        x, y = xb + t * (xt - xb), yb + t * (yt - yb)
        half = 6 * (1 - t) + 1.5 * t        # half width: 6 px near, 1.5 px far
        return (x - half, y), (x + half, y)

    a, b = edge_points(t0)
    c, d = edge_points(t1)
    cv2.fillPoly(img, [np.array([a, b, d, c]).round().astype(np.int32)], (245, 245, 245))


def make_road(width: int = 640, height: int = 400) -> np.ndarray:
    """A road going to the horizon, with things that also make straight edges."""
    img = np.zeros((height, width, 3), np.uint8)
    img[:160] = (225, 190, 150)                                       # sky (BGR)
    img[160:] = (70, 130, 80)                                         # grass
    cv2.fillPoly(img, [np.array([[0, 160], [110, 70], [230, 160]])], (130, 120, 110))
    cv2.fillPoly(img, [np.array([[420, 160], [530, 90], [639, 160]])], (130, 120, 110))
    cv2.fillPoly(img, [np.array([[-60, 400], [270, 160], [370, 160], [700, 400]])], (85, 80, 80))
    cv2.rectangle(img, (590, 60), (600, 230), (50, 60, 90), -1)       # a pole
    paint_stripe(img, TRUE_LEFT, 0, 1)                                # solid line
    for t in np.arange(0, 1, 0.25):                                   # dashed line
        paint_stripe(img, TRUE_RIGHT, t, t + 0.14)
    return add_noise(cv2.GaussianBlur(img, (3, 3), 0), 5)


def make_coins(width: int = 480, height: int = 300) -> np.ndarray:
    """Coins of several sizes plus a square that must NOT be called a circle."""
    img = np.full((height, width, 3), (120, 85, 60), np.uint8)
    for i, (x, y, r) in enumerate(TRUE_COINS):
        color = (90, 180, 215) if i % 2 else (195, 200, 205)          # gold / silver
        cv2.circle(img, (x, y), r, color, -1, cv2.LINE_AA)
    cv2.rectangle(img, (385, 220), (445, 280), (200, 200, 200), -1)
    return add_noise(cv2.GaussianBlur(img, (3, 3), 0), 6)


def load_images(argv: list[str]):
    """Return (road image, circle image, is_sample)."""
    if len(argv) > 1:
        img = cv2.imread(argv[1])
        if img is None:
            sys.exit(f"Could not read image: {argv[1]}")
        scale = MAX_SIDE / max(img.shape[:2])
        if scale < 1:
            img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        return img, img.copy(), False
    road, coins = make_road(), make_coins()
    cv2.imwrite(str(HERE / "sample.png"), road)
    cv2.imwrite(str(HERE / "sample_coins.png"), coins)
    return road, coins, True


# ----------------------------------------------------------- from scratch
def hough_lines_numpy(edges: np.ndarray):
    """Vote table for lines. Row = rho (1 px steps), column = theta (1 degree steps)."""
    h, w = edges.shape
    max_rho = h + w                                   # rho can never be larger
    ys, xs = np.nonzero(edges)                        # only edge pixels vote
    acc = np.zeros((2 * max_rho + 1, 180), np.int32)
    for deg in range(180):
        t = np.deg2rad(deg)
        rho = np.rint(xs * np.cos(t) + ys * np.sin(t)).astype(int)
        # rho can be negative, so shift by max_rho to get a valid row number
        acc[:, deg] = np.bincount(rho + max_rho, minlength=2 * max_rho + 1)
    return acc, max_rho


def hough_circle_numpy(edges: np.ndarray, radius: float) -> np.ndarray:
    """Vote table for circles with ONE known radius. Each cell = a possible center."""
    h, w = edges.shape
    ys, xs = np.nonzero(edges)
    acc = np.zeros((h, w), np.int32)
    for deg in range(0, 360, 2):                      # walk around the edge pixel
        t = np.deg2rad(deg)
        cx = np.rint(xs - radius * np.cos(t)).astype(int)
        cy = np.rint(ys - radius * np.sin(t)).astype(int)
        ok = (cx >= 0) & (cx < w) & (cy >= 0) & (cy < h)
        np.add.at(acc, (cy[ok], cx[ok]), 1)           # +1 vote (repeats allowed)
    return acc


# ---------------------------------------------------------------- helpers
def rgb(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def save(name: str, img: np.ndarray) -> None:
    cv2.imwrite(str(OUT / f"{name}.png"), img)


def region_of_interest(shape) -> np.ndarray:
    """White trapezoid where the road should be; black everywhere else."""
    h, w = shape
    pts = np.array([[0.07 * w, h], [0.42 * w, 0.45 * h],
                    [0.59 * w, 0.45 * h], [0.953 * w, h]]).round().astype(np.int32)
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [pts], 255)
    return mask


def draw_polar_lines(img, lines, color=(0, 0, 255)) -> np.ndarray:
    """Draw endless (rho, theta) lines."""
    out = img.copy()
    for rho, theta in lines:
        a, b = np.cos(theta), np.sin(theta)
        x0, y0 = a * rho, b * rho          # closest point of the line to the corner
        p1 = (int(x0 - 2000 * b), int(y0 + 2000 * a))   # walk along the line
        p2 = (int(x0 + 2000 * b), int(y0 - 2000 * a))
        cv2.line(out, p1, p2, color, 2, cv2.LINE_AA)
    return out


def fit_lane(segments):
    """One line x = m*y + c from many segments; longer segments count more."""
    if not segments:
        return None
    ys, xs, weights = [], [], []
    for x1, y1, x2, y2 in segments:
        length = float(np.hypot(x2 - x1, y2 - y1))
        xs += [x1, x2]
        ys += [y1, y2]
        weights += [length, length]
    return np.polyfit(ys, xs, 1, w=np.sqrt(weights))


def write_values(ax, patch, fontsize=10) -> None:
    """Write the number on every pixel, in a color that stays readable."""
    lo, hi = float(patch.min()), float(patch.max())
    for (yy, xx), v in np.ndenumerate(patch):
        bright = (v - lo) / max(hi - lo, 1) > 0.5
        ax.text(xx, yy, str(int(v)), ha="center", va="center", fontsize=fontsize,
                color="black" if bright else "white")


def patch_start(center: int, limit: int) -> int:
    return int(np.clip(center - PATCH // 2, 0, limit - PATCH))


# ----------------------------------------------------- micro-detail images
def save_edge_zoom(road, gray, edges, center, path) -> None:
    x0, y0 = patch_start(center[0], gray.shape[1]), patch_start(center[1], gray.shape[0])
    g = gray[y0:y0 + PATCH, x0:x0 + PATCH]
    e = edges[y0:y0 + PATCH, x0:x0 + PATCH]
    print(f"Edge patch at x={x0}, y={y0}: {np.count_nonzero(e)} of 64 pixels are edges, "
          f"gray {g.min()}..{g.max()}")

    fig, axes = plt.subplots(1, 3, figsize=(18, 6.8), layout="constrained")
    full = rgb(road)
    cv2.rectangle(full, (x0 - 4, y0 - 4), (x0 + PATCH + 3, y0 + PATCH + 3), (255, 0, 0), 2)
    axes[0].imshow(full)
    axes[0].set_title(f"Road - red box = {PATCH}x{PATCH} patch at (x={x0}, y={y0})")
    for ax, patch, title in ((axes[1], g, "Gray values: dark road to white paint"),
                             (axes[2], e, "Canny edges: only the 255 pixels vote")):
        ax.imshow(patch, cmap="gray", interpolation="nearest")
        ax.set_title(title)
        ax.set_xticks(range(PATCH), range(x0, x0 + PATCH))
        ax.set_yticks(range(PATCH), range(y0, y0 + PATCH))
        ax.set_xlabel("x (column)")
        ax.set_ylabel("y (row)")
        write_values(ax, patch)
    fig.suptitle("Micro detail: which pixels are allowed to vote", fontsize=15)
    fig.savefig(path, dpi=100)
    plt.close(fig)


def save_voting_curves(road, edges, rho, deg, path) -> None:
    """Three pixels on one line -> three curves that cross at the same point."""
    ys, xs = np.nonzero(edges)
    t = np.deg2rad(deg)
    on_line = np.rint(xs * np.cos(t) + ys * np.sin(t)).astype(int) == rho
    lx, ly = xs[on_line], ys[on_line]
    order = np.argsort(ly)
    picks = order[[len(order) // 10, len(order) // 2, len(order) * 9 // 10]]
    colors = ["tab:red", "tab:green", "tab:blue"]

    fig, axes = plt.subplots(1, 2, figsize=(16, 5.8))
    axes[0].imshow(rgb(road))
    axes[0].set_title("3 edge pixels on the same line")
    degs = np.arange(180)
    print("Voting example, rho = x*cos(theta) + y*sin(theta) "
          f"at theta = {deg} deg (cos={np.cos(t):.4f}, sin={np.sin(t):.4f}):")
    for i, color in zip(picks, colors):
        x, y = int(lx[i]), int(ly[i])
        value = x * np.cos(t) + y * np.sin(t)
        print(f"  pixel ({x}, {y}) -> rho = {value:.2f} -> votes in row {round(value)}")
        axes[0].plot(x, y, "o", color=color, markersize=11, markeredgecolor="white")
        curve = x * np.cos(np.deg2rad(degs)) + y * np.sin(np.deg2rad(degs))
        axes[1].plot(degs, curve, color=color, linewidth=2, label=f"pixel ({x}, {y})")
    axes[1].plot(deg, rho, "o", markersize=16, markerfacecolor="none",
                 markeredgecolor="black", markeredgewidth=2)
    axes[1].annotate(f"all 3 cross at\ntheta={deg}, rho={rho}", xy=(deg, rho),
                     xytext=(deg + 8, rho - 420), arrowprops={"arrowstyle": "->"}, fontsize=11)
    axes[1].set_xlabel("theta (degrees)")
    axes[1].set_ylabel("rho (pixels)")
    axes[1].set_title("Each pixel becomes one curve of votes")
    axes[1].legend(loc="lower left")
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def save_accumulator(acc, max_rho, peaks, path) -> None:
    fig, ax = plt.subplots(figsize=(11, 7))
    im = ax.imshow(np.sqrt(acc), cmap="inferno", aspect="auto", interpolation="nearest",
                   extent=(-0.5, 179.5, max_rho + 0.5, -max_rho - 0.5))
    for rho, deg in peaks:
        ax.plot(deg, rho, "o", markersize=16, markerfacecolor="none",
                markeredgecolor="cyan", markeredgewidth=2)
        ax.annotate(f"{acc[rho + max_rho, deg]} votes\n(rho={rho}, theta={deg})", xy=(deg, rho),
                    xytext=(12, 14), textcoords="offset points", color="white", fontsize=10)
    used = np.nonzero(acc.any(axis=1))[0] - max_rho
    ax.set_ylim(used.max() + 20, used.min() - 20)
    ax.set_xlabel("theta (degrees)")
    ax.set_ylabel("rho (pixels)")
    ax.set_title("Vote table (accumulator): bright = many votes, circles = strongest line per side")
    fig.colorbar(im, ax=ax, label="square root of votes (makes weak votes visible)")
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def save_vote_zoom(acc, max_rho, rho, deg, path) -> None:
    row0 = patch_start(rho + max_rho, acc.shape[0])
    col0 = patch_start(deg, 180)
    patch = acc[row0:row0 + PATCH, col0:col0 + PATCH]
    print(f"Votes around the peak: max={patch.max()}, patch mean={patch.mean():.1f}")

    fig, axes = plt.subplots(1, 2, figsize=(15, 6.6))
    axes[0].imshow(np.sqrt(acc), cmap="inferno", aspect="auto", interpolation="nearest",
                   extent=(-0.5, 179.5, max_rho + 0.5, -max_rho - 0.5))
    # The real patch is tiny here, so the red box is drawn a little larger
    axes[0].add_patch(plt.Rectangle((col0 - 2.5, row0 - max_rho - 12), PATCH + 4, PATCH + 24,
                                    fill=False, edgecolor="red", linewidth=2))
    used = np.nonzero(acc.any(axis=1))[0] - max_rho
    axes[0].set_ylim(used.max() + 20, used.min() - 20)
    axes[0].set_title("Vote table - red box = where the patch is")
    axes[1].imshow(patch, cmap="inferno", interpolation="nearest")
    axes[1].set_title("Zoom: number of votes in every cell")
    axes[1].set_xticks(range(PATCH), range(col0, col0 + PATCH))
    axes[1].set_yticks(range(PATCH), range(row0 - max_rho, row0 - max_rho + PATCH))
    for ax in axes:
        ax.set_xlabel("theta (degrees)")
        ax.set_ylabel("rho (pixels)")
    write_values(axes[1], patch, 12)
    fig.suptitle("Micro detail: a line is the cell with the most votes", fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=100)
    plt.close(fig)


def save_circle_votes(coins, acc, peak, radius, path) -> None:
    px, py = peak
    x0, y0 = patch_start(px, acc.shape[1]), patch_start(py, acc.shape[0])
    patch = acc[y0:y0 + PATCH, x0:x0 + PATCH]
    fig, axes = plt.subplots(1, 3, figsize=(19, 5.6))
    full = rgb(coins)
    cv2.circle(full, (px, py), int(round(radius)), (0, 255, 0), 2)
    cv2.rectangle(full, (x0 - 1, y0 - 1), (x0 + PATCH, y0 + PATCH), (255, 0, 0), 2)
    axes[0].imshow(full)
    axes[0].set_title(f"Coin with radius {radius:.0f} - red box = patch")
    axes[1].imshow(acc, cmap="inferno")
    axes[1].add_patch(plt.Rectangle((x0 - 2, y0 - 2), PATCH + 4, PATCH + 4, fill=False,
                                    edgecolor="red", linewidth=2))
    axes[1].set_title(f"Votes for circle centers (radius {radius:.0f} only)")
    axes[2].imshow(patch, cmap="inferno", interpolation="nearest")
    axes[2].set_title(f"Zoom: peak = {patch.max()} votes at ({px}, {py})")
    axes[2].set_xticks(range(PATCH), range(x0, x0 + PATCH))
    axes[2].set_yticks(range(PATCH), range(y0, y0 + PATCH))
    write_values(axes[2], patch)
    for ax in axes:
        ax.set_xlabel("x (column)")
        ax.set_ylabel("y (row)")
    fig.suptitle("Micro detail: a circle center is where the votes pile up", fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=100)
    plt.close(fig)


# ------------------------------------------------------------------- main
def detect_circles(gray, strictness: float) -> np.ndarray:
    """Return an (N, 3) array of x, y, radius (empty when nothing is found)."""
    short = min(gray.shape)
    found = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, dp=1, minDist=short // 6,
                             param1=120, param2=strictness,
                             minRadius=short // 15, maxRadius=short // 5)
    return np.empty((0, 3)) if found is None else found.reshape(-1, 3)


def draw_circles(img, circles) -> np.ndarray:
    out = img.copy()
    for x, y, r in circles:
        c = (int(round(x)), int(round(y)))
        cv2.circle(out, c, int(round(r)), (0, 255, 0), 3, cv2.LINE_AA)
        cv2.circle(out, c, 3, (0, 0, 255), -1)
    return out


def main() -> None:
    OUT.mkdir(exist_ok=True)
    road, coins, is_sample = load_images(sys.argv)
    h, w = road.shape[:2]
    panels = [("Original", road)]

    # --- 1. Edges + region of interest ---
    print("\n--- Edges ---")
    gray = cv2.cvtColor(road, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 60, 150)
    mask = region_of_interest(gray.shape)
    roi = cv2.bitwise_and(edges, mask)
    print(f"Image {w}x{h}, shape={road.shape}")
    print(f"Edge pixels: {np.count_nonzero(edges):,} in the full image, "
          f"{np.count_nonzero(roi):,} inside the region of interest")
    save("edges", edges)
    tint = road.copy()
    tint[mask == 0] //= 3                       # darken everything we ignore
    save("roi", tint)
    save("edges_roi", roi)
    panels += [("Canny edges", edges), ("Region of interest", tint), ("Edges in region", roi)]
    if not roi.any():
        sys.exit("No edges inside the road region, so there is nothing to vote. Try another photo.")

    # --- 2. Vote table from scratch vs OpenCV ---
    print("\n--- Line voting (from scratch vs OpenCV) ---")
    acc, max_rho = hough_lines_numpy(roi)
    print(f"Vote table shape (rho x theta) = {acc.shape}, total votes = {acc.sum():,} "
          f"(= {np.count_nonzero(roi):,} pixels x 180 angles)")
    # Lines leaning "/" have theta below 90, lines leaning "\" have theta above 90
    peaks = []
    for name, lo, hi in (("left  /", 10, 80), ("right \\", 100, 170)):
        r, c = np.unravel_index(acc[:, lo:hi].argmax(), acc[:, lo:hi].shape)
        peaks.append((int(r) - max_rho, int(c) + lo))
        print(f"Strongest {name} line: rho={peaks[-1][0]}, theta={peaks[-1][1]} deg, "
              f"votes={acc[r, c + lo]}")

    threshold = 60
    cv_lines = cv2.HoughLinesWithAccumulator(roi, 1, np.pi / 180, threshold)
    cv_lines = np.empty((0, 3)) if cv_lines is None else cv_lines.reshape(-1, 3)
    if len(cv_lines):
        mine = np.array([acc[int(round(r)) + max_rho, int(round(np.rad2deg(t)))]
                         for r, t, _ in cv_lines])
        diff = np.abs(mine - cv_lines[:, 2])
        print(f"NumPy votes vs OpenCV votes on {len(cv_lines)} lines: "
              f"max difference = {diff.max():.0f}, identical = {np.mean(diff == 0) * 100:.1f} %")

    best_rho, best_deg = peaks[0]
    ys, xs = np.nonzero(roi)
    t = np.deg2rad(best_deg)
    on_line = np.rint(xs * np.cos(t) + ys * np.sin(t)).astype(int) == best_rho
    if on_line.sum() >= 3:
        lx, ly = xs[on_line], ys[on_line]
        mid = np.argsort(ly)[len(ly) // 2]
        save_edge_zoom(road, gray, roi, (int(lx[mid]), int(ly[mid])), OUT / "pixel_zoom_edges.png")
        save_voting_curves(road, roi, best_rho, best_deg, OUT / "voting_curves.png")
    save_accumulator(acc, max_rho, peaks, OUT / "accumulator.png")
    save_vote_zoom(acc, max_rho, best_rho, best_deg, OUT / "pixel_zoom_votes.png")

    # --- 3. HoughLines: endless lines, full image vs region ---
    print("\n--- cv2.HoughLines (endless lines) ---")
    drawn = {}
    for name, src in (("full image", edges), ("region only", roi)):
        lines = cv2.HoughLines(src, 1, np.pi / 180, threshold)
        lines = np.empty((0, 2)) if lines is None else lines.reshape(-1, 2)
        print(f"{name}: {len(lines)} lines with at least {threshold} votes")
        drawn[name] = draw_polar_lines(road, lines)
    save("hough_lines_full", drawn["full image"])
    save("hough_lines_roi", drawn["region only"])
    panels += [("HoughLines, full image", drawn["full image"]),
               ("HoughLines, region only", drawn["region only"])]

    # --- 4. HoughLinesP: real segments with end points ---
    print("\n--- cv2.HoughLinesP (segments) ---")
    segments = cv2.HoughLinesP(roi, 1, np.pi / 180, threshold=20, minLineLength=20, maxLineGap=10)
    segments = np.empty((0, 4), int) if segments is None else segments.reshape(-1, 4)
    left, right, ignored = [], [], []
    for x1, y1, x2, y2 in segments.tolist():
        slope = (y2 - y1) / (x2 - x1) if x2 != x1 else np.inf
        # y grows downward: the left lane "/" has a NEGATIVE slope in images
        group = ignored if abs(slope) < 0.5 else left if slope < 0 else right
        group.append((x1, y1, x2, y2))
    print(f"{len(segments)} segments: {len(left)} left, {len(right)} right, {len(ignored)} ignored")
    seg_img = road.copy()
    for group, color in ((left, (0, 0, 255)), (right, (255, 0, 0)), (ignored, (0, 255, 255))):
        for x1, y1, x2, y2 in group:
            cv2.line(seg_img, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
    save("hough_segments", seg_img)
    panels.append(("HoughLinesP segments", seg_img))

    # --- 5. Lane lines: one averaged line per side ---
    print("\n--- Lane lines ---")
    lane = road.copy()
    y_bottom, y_top = h - 1, int(0.45 * h)
    fits = {"left": fit_lane(left), "right": fit_lane(right)}
    ends = {}
    for name, fit in fits.items():
        if fit is None:
            print(f"{name}: no segments found")
            continue
        xb, xt = np.polyval(fit, [y_bottom, y_top])
        ends[name] = (int(round(xb)), int(round(xt)))
        print(f"{name}: x = {fit[0]:.3f}*y + {fit[1]:.1f}  -> from ({xb:.1f}, {y_bottom}) "
              f"to ({xt:.1f}, {y_top})")
        if is_sample:
            (bx, by), (tx, ty) = TRUE_LEFT if name == "left" else TRUE_RIGHT
            true_x = [bx + (tx - bx) * (y - by) / (ty - by) for y in (y_bottom, y_top)]
            print(f"       true x = {true_x[0]:.1f} and {true_x[1]:.1f}  -> error "
                  f"{abs(xb - true_x[0]):.1f} px (bottom), {abs(xt - true_x[1]):.1f} px (top)")
    if len(ends) == 2 and not (ends["left"][0] < ends["right"][0] and ends["left"][1] < ends["right"][1]):
        print("The two lines cross, so this does not look like a lane (is the photo a road?)")
    elif len(ends) == 2:
        (lb, lt), (rb, rt) = ends["left"], ends["right"]
        fill = lane.copy()
        cv2.fillPoly(fill, [np.array([[lb, y_bottom], [lt, y_top], [rt, y_top], [rb, y_bottom]])],
                     (0, 200, 0))
        lane = cv2.addWeighted(fill, 0.35, lane, 0.65, 0)
        center = (lb + rb) / 2
        print(f"Lane width at the bottom = {rb - lb} px, lane center x = {center:.1f}, "
              f"image center x = {w / 2:.1f} -> offset {w / 2 - center:+.1f} px")
    for xb, xt in ends.values():
        cv2.line(lane, (xb, y_bottom), (xt, y_top), (0, 0, 255), 5, cv2.LINE_AA)
    save("lane_lines", lane)
    panels.append(("Lane lines found", lane))

    # --- 6. Circles ---
    print("\n--- cv2.HoughCircles ---")
    coin_gray = cv2.medianBlur(cv2.cvtColor(coins, cv2.COLOR_BGR2GRAY), 5)
    levels = (8, 30, 70)
    found = {p: detect_circles(coin_gray, p) for p in levels}
    fig, axes = plt.subplots(1, 3, figsize=(18, 4.6))
    for ax, p in zip(axes, levels):
        print(f"param2={p}: {len(found[p])} circles")
        ax.imshow(rgb(draw_circles(coins, found[p])))
        ax.set_title(f"param2 = {p}: {len(found[p])} circles")
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUT / "circles_param2.png", dpi=100)
    plt.close(fig)

    circles = found[30]
    circle_img = draw_circles(coins, circles)
    save("circles", circle_img)
    panels += [("Coins", coins), ("HoughCircles", circle_img)]
    if is_sample:
        print("  true (x, y, r)      found (x, y, r)")
        for tx, ty, tr in TRUE_COINS:
            i = np.hypot(circles[:, 0] - tx, circles[:, 1] - ty).argmin()
            x, y, r = circles[i]
            print(f"  ({tx}, {ty}, {tr})  ->  ({x:.1f}, {y:.1f}, {r:.1f})  "
                  f"center error {np.hypot(x - tx, y - ty):.1f} px")

    # --- 7. Circle votes from scratch, for one radius ---
    if len(circles):
        print("\n--- Circle voting from scratch ---")
        cx, cy, cr = max(circles, key=lambda c: c[2])   # use the biggest circle
        radius = int(round(cr))
        coin_edges = cv2.Canny(coin_gray, 60, 120)
        save("coin_edges", coin_edges)
        votes = hough_circle_numpy(coin_edges, radius)
        py, px = (int(v) for v in np.unravel_index(votes.argmax(), votes.shape))
        near = circles[np.hypot(circles[:, 0] - px, circles[:, 1] - py).argmin()]
        print(f"Edge pixels: {np.count_nonzero(coin_edges):,}, radius used: {radius}")
        print(f"NumPy peak: {votes.max()} votes at ({px}, {py}); nearest OpenCV circle: "
              f"({near[0]:.1f}, {near[1]:.1f}, r={near[2]:.1f}); distance "
              f"{np.hypot(near[0] - px, near[1] - py):.1f} px")
        save_circle_votes(coins, votes, (px, py), radius, OUT / "pixel_zoom_circle_votes.png")

    # --- Summary grid ---
    fig, axes = plt.subplots(2, 5, figsize=(20, 7.2))
    for ax in axes.flat:
        ax.axis("off")
    for ax, (title, im) in zip(axes.flat, panels):
        ax.imshow(im if im.ndim == 2 else rgb(im), cmap="gray" if im.ndim == 2 else None)
        ax.set_title(title, fontsize=12)
    fig.suptitle("Day 12 - Hough Transforms", fontsize=17)
    fig.tight_layout()
    fig.savefig(OUT / "day12_summary.png", dpi=100)
    plt.close(fig)
    print(f"\nSaved {len(list(OUT.glob('*.png')))} images to {OUT}")


if __name__ == "__main__":
    main()
