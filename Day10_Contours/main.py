"""
Day 10 - Contours
=================
Goal: find the outlines (contours) of objects in a binary mask, then draw,
measure, classify and count them. The mini project is a coin counter that
adds up the value of the coins on a table.

What this script does:
  1. Loads an image (your own, or a generated "table top": 8 coins of 4 sizes,
     a washer and a hex nut (both with a hole), a rotated eraser, a triangle
     and 5 tiny dust specks on a wooden background)
  2. Makes a 0/255 mask: grayscale -> Gaussian blur -> Otsu threshold (Day 05)
  3. cv2.findContours with RETR_EXTERNAL (outer outlines only) vs RETR_TREE
     (outlines + holes, with the parent/child hierarchy)
  4. Removes tiny dust specks with an area filter
  5. Measures every object: area, perimeter, centroid (moments), bounding box,
     rotated box, enclosing circle, circularity, roundness and solidity
  6. Classifies shapes with cv2.approxPolyDP (triangle, rectangle, hexagon,
     circle) and shows how the epsilon value changes the polygon
  7. Compares CHAIN_APPROX_NONE (every border pixel) vs CHAIN_APPROX_SIMPLE
  8. Coin counter: round objects with no hole are coins; the radius tells
     the value (1, 2, 5 or 10 Rs), and the script prints the total
  9. Re-builds area (shoelace formula), perimeter and centroid from scratch
     with NumPy and compares them with cv2.contourArea / arcLength / moments
 10. Saves micro-detail images: the contour points drawn on the 0/255 pixels
     of a coin edge, and a dust speck showing why contour area < pixel count

Usage:
  python Day10_Contours/main.py                  # generated sample image
  python Day10_Contours/main.py path/to/img.jpg  # your own image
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
SEED = 10          # fixed random seed so every run gives the same numbers
MIN_AREA = 100     # contours smaller than this (in px^2) are treated as dust
EPS_FRAC = 0.02    # approxPolyDP epsilon = 2 % of the perimeter

# Coin radius (px) -> value (Rs). Only meaningful for the generated sample.
COIN_SIZES = {22: 1, 28: 2, 34: 5, 40: 10}

# (center x, center y, radius) of the coins in the sample
COINS = [(80, 80, 22), (190, 85, 28), (320, 90, 34), (460, 95, 40),
         (85, 215, 34), (215, 225, 22), (95, 380, 40), (240, 385, 28)]
SPECKS = [(255, 150, 5), (160, 300, 6), (520, 175, 7), (300, 290, 5), (600, 320, 6)]  # x, y, size


# ----------------------------------------------------------------------------
# Input
# ----------------------------------------------------------------------------
def make_sample_image(width: int = 640, height: int = 480) -> np.ndarray:
    """A table top seen from above, made only with OpenCV/NumPy drawing."""
    rng = np.random.default_rng(SEED)
    # Wooden background: brown with soft horizontal "grain" stripes
    yy = np.arange(height, dtype=np.float32)[:, None]
    grain = 8 * np.sin(yy / 6.0) + 4 * np.sin(yy / 2.3)
    img = np.zeros((height, width, 3), np.float32)
    img[:] = (40, 70, 110)                       # B, G, R  (brown wood)
    img += grain[..., None]

    def coin(cx, cy, r, color):
        cv2.circle(img, (cx, cy), r, color, -1, cv2.LINE_8)
        darker = tuple(c * 0.85 for c in color)
        cv2.circle(img, (cx, cy), int(r * 0.72), darker, 2, cv2.LINE_8)    # embossed rim

    for i, (cx, cy, r) in enumerate(COINS):
        color = (200, 200, 205) if i % 2 == 0 else (90, 185, 225)         # silver / gold
        coin(cx, cy, r, color)

    # Washer: a round object with a hole (NOT a coin)
    cv2.circle(img, (580, 90), 40, (185, 185, 190), -1, cv2.LINE_8)
    cv2.circle(img, (580, 90), 16, (40, 70, 110), -1, cv2.LINE_8)
    # Hex nut with a round hole
    hexagon = np.array([[440 + 55 * np.cos(a), 390 + 55 * np.sin(a)]
                        for a in np.deg2rad(np.arange(0, 360, 60))], np.int32)
    cv2.fillPoly(img, [hexagon], (170, 175, 180))
    cv2.circle(img, (440, 390), 20, (40, 70, 110), -1, cv2.LINE_8)
    # Rotated eraser (rectangle) and a triangle
    box = cv2.boxPoints(((390, 235), (130, 60), 25)).astype(np.int32)
    cv2.fillPoly(img, [box], (120, 120, 235))
    tri = np.array([[540, 290], [600, 190], [625, 290]], np.int32)
    cv2.fillPoly(img, [tri], (60, 200, 140))
    # Tiny dust specks
    for x, y, s in SPECKS:
        img[y:y + s, x:x + s] = (235, 235, 235)

    img += rng.normal(0, 5, img.shape)          # a little camera noise
    return np.clip(img, 0, 255).astype(np.uint8)


def load_image(argv: list[str]) -> tuple[np.ndarray, bool]:
    if len(argv) > 1:
        img = cv2.imread(argv[1])
        if img is None:
            sys.exit(f"Could not read image: {argv[1]}")
        return img, False
    sample = make_sample_image()
    cv2.imwrite(str(HERE / "sample.png"), sample)
    return sample, True


# ----------------------------------------------------------------------------
# From-scratch geometry (NumPy)
# ----------------------------------------------------------------------------
def my_area(pts: np.ndarray) -> float:
    """Shoelace formula: area = 1/2 * |sum(x_i * y_{i+1} - x_{i+1} * y_i)|."""
    x, y = pts[:, 0].astype(np.float64), pts[:, 1].astype(np.float64)
    return 0.5 * abs(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def my_perimeter(pts: np.ndarray) -> float:
    """Sum of the lengths of all edges, including the closing edge back to the start."""
    d = np.diff(np.vstack([pts, pts[:1]]).astype(np.float64), axis=0)
    return float(np.sum(np.hypot(d[:, 0], d[:, 1])))


def my_centroid(pts: np.ndarray) -> tuple[float, float]:
    """Polygon centroid: Cx = 1/(6A) * sum((x_i + x_{i+1}) * cross_i), same for y."""
    x, y = pts[:, 0].astype(np.float64), pts[:, 1].astype(np.float64)
    x1, y1 = np.roll(x, -1), np.roll(y, -1)
    cross = x * y1 - x1 * y
    a = cross.sum() / 2
    return float(((x + x1) * cross).sum() / (6 * a)), float(((y + y1) * cross).sum() / (6 * a))


# ----------------------------------------------------------------------------
# Measuring and classifying
# ----------------------------------------------------------------------------
def measure(cnt: np.ndarray) -> dict:
    area = cv2.contourArea(cnt)
    perim = cv2.arcLength(cnt, True)
    m = cv2.moments(cnt)
    cx, cy = m["m10"] / m["m00"], m["m01"] / m["m00"]
    x, y, w, h = cv2.boundingRect(cnt)
    (ex, ey), radius = cv2.minEnclosingCircle(cnt)
    hull_area = cv2.contourArea(cv2.convexHull(cnt))
    approx = cv2.approxPolyDP(cnt, EPS_FRAC * perim, True)
    return {
        "area": area, "perim": perim, "cx": cx, "cy": cy, "bbox": (x, y, w, h),
        "rect": cv2.minAreaRect(cnt), "circle": ((ex, ey), radius),
        "circularity": 4 * np.pi * area / perim ** 2,          # 1.0 = perfect circle
        "roundness": area / (np.pi * radius ** 2),            # area / enclosing circle area
        "solidity": area / hull_area,                         # 1.0 = no dents
        "vertices": len(approx), "approx": approx,
    }


def classify(info: dict, has_hole: bool) -> str:
    if info["roundness"] > 0.9:
        return "washer" if has_hole else "circle"
    v = info["vertices"]
    if v == 3:
        return "triangle"
    if v == 4:
        (_, _), (rw, rh), _ = info["rect"]
        return "square" if 0.9 < rw / rh < 1.1 else "rectangle"
    if v == 6:
        return "hexagon" + (" (nut)" if has_hole else "")
    return f"{v}-gon"


def coin_value(radius: float) -> tuple[int, int]:
    """Nearest known coin size -> (size, value)."""
    size = min(COIN_SIZES, key=lambda r: abs(r - radius))
    return size, COIN_SIZES[size]


# ----------------------------------------------------------------------------
# Drawing helpers
# ----------------------------------------------------------------------------
def put_label(img: np.ndarray, text: str, org: tuple[int, int], color=(255, 255, 255), scale=0.45) -> None:
    """White text with a black outline so it is readable on any background."""
    if org[1] > img.shape[0] - 20:   # caption at the bottom: put it on a black bar
        cv2.rectangle(img, (0, img.shape[0] - 34), (img.shape[1], img.shape[0]), (0, 0, 0), -1)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def rgb(img: np.ndarray) -> np.ndarray:
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def mark_box(ax, image: np.ndarray, y0: int, x0: int, title: str) -> None:
    full = rgb(image if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)).copy()
    cv2.rectangle(full, (x0 - 3, y0 - 3), (x0 + PATCH + 2, y0 + PATCH + 2), (255, 0, 0), 2)
    ax.imshow(full)
    ax.set_title(title, fontsize=11)
    ax.axis("off")


def draw_mask_patch(ax, patch: np.ndarray, title: str) -> None:
    ax.imshow(patch, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    for (yy, xx), v in np.ndenumerate(patch):
        ax.text(xx, yy - 0.3, str(int(v)), ha="center", va="center", fontsize=8,
                color="black" if v > 128 else "white")
    ax.set_xticks(range(patch.shape[1]))
    ax.set_yticks(range(patch.shape[0]))
    ax.set_xlabel("x (column)")
    ax.set_ylabel("y (row)")
    ax.set_title(title, fontsize=11)


def points_in_patch(cnt: np.ndarray, y0: int, x0: int) -> np.ndarray:
    pts = cnt.reshape(-1, 2)
    keep = (pts[:, 0] >= x0) & (pts[:, 0] < x0 + PATCH) & (pts[:, 1] >= y0) & (pts[:, 1] < y0 + PATCH)
    return np.where(keep)[0]


# ----------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------
def save_zoom_contour(img, mask, cnt_none, cnt_simple, path: Path) -> tuple[int, int, int, int]:
    """Contour points of a coin's top edge drawn on the 0/255 mask pixels."""
    pts = cnt_none.reshape(-1, 2)
    top = pts[np.argmin(pts[:, 1])]                     # first point on the top edge
    y0, x0 = int(top[1]) - 2, int(top[0]) - 1
    patch = mask[y0:y0 + PATCH, x0:x0 + PATCH]
    idx_none = points_in_patch(cnt_none, y0, x0)
    idx_simple = points_in_patch(cnt_simple, y0, x0)

    fig, axes = plt.subplots(1, 3, figsize=(18, 6.3))
    mark_box(axes[0], img, y0, x0, f"Red box = {PATCH}x{PATCH} patch on a coin's top edge (x={x0}, y={y0})")
    for ax, cnt, idx, name in [(axes[1], cnt_none, idx_none, "CHAIN_APPROX_NONE"),
                               (axes[2], cnt_simple, idx_simple, "CHAIN_APPROX_SIMPLE")]:
        draw_mask_patch(ax, patch, f"{name}: {len(idx)} points in this patch\n"
                                   f"({len(cnt)} points for the whole coin)")
        p = cnt.reshape(-1, 2)[idx] - (x0, y0)  # dots = contour points
        ax.plot(p[:, 0], p[:, 1], "-", color="tab:red", linewidth=1.5, alpha=0.7)
        ax.plot(p[:, 0], p[:, 1], "o", color="tab:red", markersize=9)
    fig.suptitle("Micro detail: a contour is a list of (x, y) points on the outer white pixels",
                 fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=100)
    plt.close(fig)
    return x0, y0, len(idx_none), len(idx_simple)


def save_zoom_area(img, mask, speck_cnt, path: Path) -> dict:
    """A tiny dust speck: pixel count vs contour area (the contour runs through pixel centers)."""
    x, y, w, h = cv2.boundingRect(speck_cnt)
    y0, x0 = y - (PATCH - h) // 2, x - (PATCH - w) // 2
    patch = mask[y0:y0 + PATCH, x0:x0 + PATCH]
    pixels = int(np.count_nonzero(mask[y:y + h, x:x + w]))
    area = cv2.contourArea(speck_cnt)

    fig, axes = plt.subplots(1, 2, figsize=(13, 6.3))
    mark_box(axes[0], img, y0, x0, f"Red box = dust speck at (x={x}, y={y})")
    draw_mask_patch(axes[1], patch, f"White pixels = {pixels}, but contourArea = {area:.0f}")
    p = speck_cnt.reshape(-1, 2) - (x0, y0)
    poly = np.vstack([p, p[:1]])
    axes[1].fill(poly[:, 0], poly[:, 1], color="tab:red", alpha=0.25)
    axes[1].plot(poly[:, 0], poly[:, 1], "-o", color="tab:red", linewidth=2, markersize=7)
    axes[1].text(0.5, -0.17, f"The contour joins the CENTERS of the border pixels -> a {w - 1}x{h - 1} square,"
                 f" not {w}x{h}.\nHalf of every border pixel is outside the polygon.",
                 transform=axes[1].transAxes, ha="center", va="top", fontsize=10)
    fig.suptitle("Micro detail: why contour area is smaller than the pixel count", fontsize=15)
    fig.tight_layout(rect=(0, 0.02, 1, 0.94))
    fig.savefig(path, dpi=100)
    plt.close(fig)
    return {"x": x, "y": y, "w": w, "h": h, "pixels": pixels, "area": area}


def save_epsilon_effect(mask, cnts: list[tuple[str, np.ndarray]], path: Path) -> dict:
    fracs = [0.005, 0.02, 0.05, 0.1]
    result = {}
    fig, axes = plt.subplots(len(cnts), len(fracs), figsize=(16, 4.8 * len(cnts)))
    for row, (name, cnt) in enumerate(cnts):
        x, y, w, h = cv2.boundingRect(cnt)
        pad = 8
        crop = cv2.cvtColor(mask[y - pad:y + h + pad, x - pad:x + w + pad], cv2.COLOR_GRAY2RGB) // 3
        perim = cv2.arcLength(cnt, True)
        for col, f in enumerate(fracs):
            approx = cv2.approxPolyDP(cnt, f * perim, True).reshape(-1, 2) - (x - pad, y - pad)
            result[(name, f)] = len(approx)
            ax = axes[row, col]
            ax.imshow(crop)
            poly = np.vstack([approx, approx[:1]])
            ax.plot(poly[:, 0], poly[:, 1], "-o", color="tab:orange", linewidth=2, markersize=5)
            ax.set_title(f"{name}: eps = {f:g} x P = {f * perim:.1f} px\n-> {len(approx)} vertices",
                         fontsize=11)
            ax.axis("off")
    fig.suptitle("approxPolyDP: bigger epsilon = fewer, straighter edges", fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=3)
    fig.savefig(path, dpi=100)
    plt.close(fig)
    return result


def save_chain_approx(mask, cnt_none, cnt_simple, cnt_box_none, cnt_box_simple, path: Path) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(18, 5))
    for ax, cnt, title in [(axes[0], cnt_none, "Coin - NONE"), (axes[1], cnt_simple, "Coin - SIMPLE"),
                           (axes[2], cnt_box_none, "Eraser - NONE"),
                           (axes[3], cnt_box_simple, "Eraser - SIMPLE")]:
        ref = cnt_none if "Coin" in title else cnt_box_none
        x, y, w, h = cv2.boundingRect(ref)
        pad = 6
        ax.imshow(mask[y - pad:y + h + pad, x - pad:x + w + pad] // 3, cmap="gray", vmin=0, vmax=255)
        p = cnt.reshape(-1, 2) - (x - pad, y - pad)
        ax.plot(p[:, 0], p[:, 1], ".", color="tab:red", markersize=3)
        ax.set_title(f"{title}\n{len(cnt)} points", fontsize=12)
        ax.axis("off")
    fig.suptitle("CHAIN_APPROX_NONE keeps every border pixel; SIMPLE keeps only the ends of "
                 "straight runs", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(path, dpi=100)
    plt.close(fig)


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main() -> None:
    OUT.mkdir(exist_ok=True)
    img, is_sample = load_image(sys.argv)
    h, w = img.shape[:2]

    print("\n--- Image ---")
    print(f"shape={img.shape}  dtype={img.dtype}")

    # --- 1. Mask: gray -> blur -> Otsu ---
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    t, mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if np.count_nonzero(mask) > mask.size / 2:   # contours want WHITE objects on BLACK
        mask = 255 - mask
        print("Mask was mostly white -> inverted it")
    print(f"gray mean={gray.mean():.1f}  Otsu threshold t={t:.0f}  "
          f"white pixels={np.count_nonzero(mask):,} ({100 * np.count_nonzero(mask) / mask.size:.2f} %)")
    cv2.imwrite(str(OUT / "gray.png"), gray)
    cv2.imwrite(str(OUT / "mask.png"), mask)

    # --- 2. Find contours: EXTERNAL vs TREE ---
    ext, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    tree, hier = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
    hier = hier[0]                                   # rows of [next, prev, first_child, parent]
    holes = [i for i in range(len(tree)) if hier[i][3] != -1]
    print("\n--- findContours ---")
    print(f"RETR_EXTERNAL: {len(ext)} contours   RETR_TREE: {len(tree)} contours "
          f"({len(tree) - len(holes)} outer + {len(holes)} holes)")

    vis_ext = img.copy()
    cv2.drawContours(vis_ext, ext, -1, (0, 255, 0), 2)
    put_label(vis_ext, f"RETR_EXTERNAL: {len(ext)} contours", (10, h - 12), scale=0.6)
    cv2.imwrite(str(OUT / "contours_external.png"), vis_ext)

    vis_tree = img.copy()
    for i, c in enumerate(tree):
        is_hole = hier[i][3] != -1
        cv2.drawContours(vis_tree, [c], -1, (0, 0, 255) if is_hole else (0, 255, 0), 2)
        if is_hole:
            x, y, cw, ch = cv2.boundingRect(c)
            put_label(vis_tree, f"hole (parent {hier[i][3]})", (min(x - 30, w - 125), y - 6), (120, 160, 255))
            print(f"  contour {i:2d} is a hole -> hierarchy {hier[i].tolist()}  "
                  f"(parent = contour {hier[i][3]})")
    put_label(vis_tree, f"RETR_TREE: {len(tree)} contours (green = outer, red = hole)", (10, h - 12), scale=0.6)
    cv2.imwrite(str(OUT / "contours_tree.png"), vis_tree)

    # --- 3. Area filter: drop dust ---
    areas = [cv2.contourArea(c) for c in ext]
    small = [a for a in areas if a < MIN_AREA]
    objs = [c for c, a in zip(ext, areas) if a >= MIN_AREA]
    print(f"\n--- Area filter (area >= {MIN_AREA}) ---")
    print(f"before: {len(ext)}  removed {len(small)} dust specks (areas {sorted(small)})  after: {len(objs)}")
    vis_filter = img.copy()
    for c, a in zip(ext, areas):
        if a < MIN_AREA:
            x, y, cw, ch = cv2.boundingRect(c)
            cv2.rectangle(vis_filter, (x - 6, y - 6), (x + cw + 5, y + ch + 5), (0, 0, 255), 2)
            put_label(vis_filter, f"{a:.0f}", (x + cw + 8, y + ch), (120, 160, 255))
        else:
            cv2.drawContours(vis_filter, [c], -1, (0, 255, 0), 2)
    put_label(vis_filter, f"kept {len(objs)} (green)  removed {len(small)} (red, area < {MIN_AREA})",
              (10, h - 12), scale=0.6)
    cv2.imwrite(str(OUT / "area_filter.png"), vis_filter)

    # Sort objects top-to-bottom, left-to-right so the numbers are easy to follow
    objs.sort(key=lambda c: (cv2.boundingRect(c)[1] // 80, cv2.boundingRect(c)[0]))

    # Which outer contours have a hole? (match each object to its TREE outline by its centroid)
    hole_parents = {hier[i][3] for i in holes}
    def has_hole(cnt):
        x, y, cw, ch = cv2.boundingRect(cnt)
        return any(cv2.boundingRect(tree[p]) == (x, y, cw, ch) for p in hole_parents)

    # --- 4. Measure ---
    infos = [measure(c) for c in objs]
    print("\n--- Measurements ---")
    print(f"{'#':>2} {'area':>8} {'perim':>7} {'centroid':>15} {'bbox w x h':>11} "
          f"{'radius':>6} {'circ':>5} {'round':>5} {'solid':>5} {'vert':>4}")
    for i, d in enumerate(infos):
        x, y, bw, bh = d["bbox"]
        print(f"{i:2d} {d['area']:8.1f} {d['perim']:7.1f} ({d['cx']:6.1f},{d['cy']:6.1f}) "
              f"{bw:5d} x {bh:<4d} {d['circle'][1]:6.1f} {d['circularity']:5.2f} {d['roundness']:5.2f} "
              f"{d['solidity']:5.2f} {d['vertices']:4d}")

    vis_meas = img.copy()
    for i, (c, d) in enumerate(zip(objs, infos)):
        x, y, bw, bh = d["bbox"]
        cv2.rectangle(vis_meas, (x, y), (x + bw, y + bh), (255, 200, 0), 1)             # upright box
        cv2.drawContours(vis_meas, [cv2.boxPoints(d["rect"]).astype(np.int32)], -1, (0, 0, 255), 1)
        (ex, ey), r = d["circle"]
        cv2.circle(vis_meas, (round(ex), round(ey)), round(r), (0, 255, 255), 1)
        cv2.circle(vis_meas, (round(d["cx"]), round(d["cy"])), 3, (255, 0, 255), -1)    # centroid
        put_label(vis_meas, f"#{i} A={d['area']:.0f}", (x, y - 5))
    put_label(vis_meas, "cyan = bounding box, red = rotated box, yellow = enclosing circle, "
              "pink = centroid", (10, h - 12), scale=0.45)
    cv2.imwrite(str(OUT / "measurements.png"), vis_meas)

    # --- 5. Shapes ---
    labels = [classify(d, has_hole(c)) for c, d in zip(objs, infos)]
    print("\n--- Shapes (approxPolyDP, eps = "
          f"{EPS_FRAC} x perimeter) ---")
    vis_shapes = img.copy()
    for i, (c, d, lab) in enumerate(zip(objs, infos, labels)):
        cv2.drawContours(vis_shapes, [d["approx"]], -1, (0, 255, 0), 2)
        for p in d["approx"].reshape(-1, 2):
            cv2.circle(vis_shapes, tuple(int(v) for v in p), 3, (0, 0, 255), -1)
        put_label(vis_shapes, lab, (round(d["cx"]) - 25, round(d["cy"]) + 4))
        print(f"  #{i:2d}: {d['vertices']:2d} vertices, roundness {d['roundness']:.2f} -> {lab}")
    cv2.imwrite(str(OUT / "shapes_labeled.png"), vis_shapes)

    # --- 6. approxPolyDP epsilon ---
    coin_idx = [i for i, lab in enumerate(labels) if lab == "circle"]
    nut_idx = [i for i, lab in enumerate(labels) if lab.startswith("hexagon")]
    biggest_coin = max(coin_idx, key=lambda i: infos[i]["area"]) if coin_idx else 0
    eps_cnts = [("coin", objs[biggest_coin])] + ([("nut", objs[nut_idx[0]])] if nut_idx else [])
    eps = save_epsilon_effect(mask, eps_cnts, OUT / "approx_epsilon.png")
    print("\n--- approxPolyDP epsilon effect (vertices) ---")
    for (name, f), n in eps.items():
        print(f"  {name}: eps = {f:g} x P -> {n} vertices")

    # --- 7. CHAIN_APPROX_NONE vs SIMPLE ---
    ext_simple, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    def match(cnt, pool):
        return min(pool, key=lambda p: np.hypot(*(np.array(cv2.boundingRect(p)[:2]) - cv2.boundingRect(cnt)[:2])))
    total_none = sum(len(c) for c in ext)
    total_simple = sum(len(c) for c in ext_simple)
    print("\n--- Chain approximation ---")
    print(f"all contours: NONE = {total_none:,} points   SIMPLE = {total_simple:,} points "
          f"({100 * (1 - total_simple / total_none):.1f} % fewer)")
    coin_none = objs[biggest_coin]
    coin_simple = match(coin_none, ext_simple)
    rect_idx = [i for i, lab in enumerate(labels) if lab in ("rectangle", "square")]
    box_none = objs[rect_idx[0]] if rect_idx else coin_none
    box_simple = match(box_none, ext_simple)
    print(f"biggest coin: NONE = {len(coin_none)}  SIMPLE = {len(coin_simple)}   "
          f"eraser: NONE = {len(box_none)}  SIMPLE = {len(box_simple)}")
    print(f"contourArea is the same for both: coin {cv2.contourArea(coin_none):.1f} vs "
          f"{cv2.contourArea(coin_simple):.1f}")
    save_chain_approx(mask, coin_none, coin_simple, box_none, box_simple, OUT / "chain_approx.png")

    # --- 8. Coin counter ---
    print("\n--- Coin counter ---")
    vis_coins = img.copy()
    total, counts = 0, {}
    for i, (c, d, lab) in enumerate(zip(objs, infos, labels)):
        (ex, ey), r = d["circle"]
        if lab != "circle":
            cv2.drawContours(vis_coins, [c], -1, (0, 0, 255), 2)
            tx = int(min(max(ex - 40, 2), w - 85))
            put_label(vis_coins, "not a coin", (tx, int(ey - 2)), (150, 170, 255))
            put_label(vis_coins, f"({lab.split()[0]})", (tx, int(ey + 14)), (150, 170, 255))
            continue
        size, value = coin_value(r)
        total += value
        counts[value] = counts.get(value, 0) + 1
        cv2.circle(vis_coins, (round(ex), round(ey)), round(r), (0, 255, 0), 2)
        put_label(vis_coins, f"{value} Rs", (round(ex) - 18, round(ey) + 5), scale=0.55)
        print(f"  #{i:2d}: radius {r:5.1f} px -> nearest size {size} px -> {value} Rs")
    n_coins = sum(counts.values())
    summary = "  ".join(f"{n} x {v} Rs" for v, n in sorted(counts.items()))
    print(f"coins: {n_coins}   {summary}   TOTAL = {total} Rs")
    put_label(vis_coins, f"{n_coins} coins = {total} Rs   ({summary})", (10, h - 11), (0, 255, 255), 0.6)
    cv2.imwrite(str(OUT / "coin_counter.png"), vis_coins)

    # --- 9. From scratch vs OpenCV ---
    print("\n--- From scratch (NumPy) vs OpenCV ---")
    d_area = max(abs(my_area(c.reshape(-1, 2)) - cv2.contourArea(c)) for c in ext)
    d_per = max(abs(my_perimeter(c.reshape(-1, 2)) - cv2.arcLength(c, True)) for c in ext)
    d_cen = 0.0
    for c in objs:
        m = cv2.moments(c)
        mx, my = my_centroid(c.reshape(-1, 2))
        d_cen = max(d_cen, abs(mx - m["m10"] / m["m00"]), abs(my - m["m01"] / m["m00"]))
    print(f"shoelace area  vs cv2.contourArea : max difference = {d_area:.2e}  over {len(ext)} contours")
    print(f"edge-sum perim vs cv2.arcLength   : max difference = {d_per:.2e}")
    print(f"polygon centroid vs cv2.moments   : max difference = {d_cen:.2e} px")
    c0 = objs[biggest_coin]
    filled = np.zeros_like(mask)
    cv2.drawContours(filled, [c0], -1, 255, -1)
    r0 = infos[biggest_coin]["circle"][1]
    print(f"biggest coin: contourArea = {cv2.contourArea(c0):.1f}  filled pixels = "
          f"{np.count_nonzero(filled):,}  pi*r^2 (r=40) = {np.pi * 40 ** 2:.1f}  enclosing r = {r0:.2f}")

    # --- 10. Micro details ---
    zx, zy, n_none, n_simple = save_zoom_contour(img, mask, coin_none, coin_simple,
                                                 OUT / "pixel_zoom_contour.png")
    print(f"\npixel_zoom_contour: patch at (x={zx}, y={zy})  NONE points = {n_none}  "
          f"SIMPLE points = {n_simple}")
    print(f"first 6 contour points of the biggest coin (x, y): {coin_none.reshape(-1, 2)[:6].tolist()}")
    dust = [c for c, a in zip(ext, areas) if a < MIN_AREA]
    if dust:
        def is_clean_square(c):  # every pixel inside its bounding box is white
            x, y, cw, ch = cv2.boundingRect(c)
            return np.count_nonzero(mask[y:y + ch, x:x + cw]) == cw * ch and max(cw, ch) <= PATCH - 2
        clean = [c for c in dust if is_clean_square(c)] or dust
        speck = min(clean, key=cv2.contourArea)
        z = save_zoom_area(img, mask, speck, OUT / "pixel_zoom_area.png")
        print(f"pixel_zoom_area: speck at (x={z['x']}, y={z['y']}) {z['w']}x{z['h']}  "
              f"pixels = {z['pixels']}  contourArea = {z['area']:.0f}  points = {speck.reshape(-1, 2).tolist()}")

    # --- Summary grid ---
    panels = [("Original", rgb(img)), ("Otsu mask", mask),
              ("RETR_TREE (red = holes)", rgb(vis_tree)), ("Area filter (red = dust)", rgb(vis_filter)),
              ("Measurements", rgb(vis_meas)), ("Shapes (approxPolyDP)", rgb(vis_shapes)),
              ("Coin counter", rgb(vis_coins))]
    fig, axes = plt.subplots(2, 4, figsize=(20, 9.6))
    for ax in axes.flat:
        ax.axis("off")
    for ax, (title, im) in zip(axes.flat, panels):
        ax.imshow(im, cmap="gray" if im.ndim == 2 else None)
        ax.set_title(title, fontsize=12)
    ax = axes.flat[7]
    ax.text(0.02, 0.95, "Results", fontsize=14, weight="bold", va="top")
    lines = [f"Otsu threshold: {t:.0f}",
             f"EXTERNAL: {len(ext)}   TREE: {len(tree)}",
             f"dust removed: {len(small)} -> {len(objs)} objects",
             f"coins: {n_coins}   total: {total} Rs",
             f"SIMPLE uses {100 * (1 - total_simple / total_none):.0f} % fewer points",
             f"NumPy vs OpenCV area diff: {d_area:.0f}"]
    for k, line in enumerate(lines):
        ax.text(0.02, 0.8 - k * 0.13, line, fontsize=12, va="top")
    fig.suptitle("Day 10 - Contours: find, measure, classify and count objects", fontsize=16)
    fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=2.5)
    fig.savefig(OUT / "day10_summary.png", dpi=100)
    plt.close(fig)

    print(f"\nSaved {len(list(OUT.glob('*.png')))} images to {OUT}")


if __name__ == "__main__":
    main()
