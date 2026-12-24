"""
Day 11 - Geometric Transforms
=============================
Goal: move pixels to NEW places (instead of changing their values) with
affine and perspective warps. The mini project is a document scanner that
turns a photo of a tilted page into a flat, top-down "scan".

What this script does:
  1. Loads an image (your own, or a generated photo of an invoice lying
     tilted on a desk, with uneven lighting and a little noise)
  2. Affine warps with cv2.warpAffine and a 2x3 matrix:
     translation, rotation + scale, shear, and a warp from 3 point pairs
  3. Affine vs perspective on a square grid: affine keeps parallel lines
     parallel, perspective (3x3 matrix, 4 point pairs) does not
  4. Interpolation: nearest vs bilinear when rotating (pixel-level zoom)
  5. Document scanner:
       gray -> blur -> Otsu mask -> biggest contour -> approxPolyDP (4 corners)
       -> order corners (TL, TR, BR, BL) -> getPerspectiveTransform
       -> warpPerspective -> adaptive threshold for a clean black/white scan
  6. Re-builds from scratch with NumPy and compares with OpenCV:
       the rotation matrix, getPerspectiveTransform (an 8x8 linear system)
       and warpPerspective (inverse mapping + bilinear interpolation)
  7. Saves micro-detail images: nearest vs bilinear pixel values after a
     rotation, and a worked bilinear example for ONE output pixel

Usage:
  python Day11_Geometric_Transforms/main.py                  # generated sample
  python Day11_Geometric_Transforms/main.py path/to/img.jpg  # your own photo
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

PATCH = 8        # size of the zoomed patches
SEED = 11        # fixed random seed so every run gives the same numbers
DOC_W, DOC_H = 300, 420   # size of the flat invoice in the sample (A4-like ratio)

# Where the 4 corners of the invoice land in the 640x480 sample photo (TL, TR, BR, BL)
TRUE_CORNERS = np.float32([[215, 40], [455, 75], [420, 445], [150, 405]])


# ----------------------------------------------------------------------------
# Input
# ----------------------------------------------------------------------------
def make_flat_document() -> np.ndarray:
    """A simple invoice drawn with OpenCV: the 'ground truth' flat page."""
    doc = np.full((DOC_H, DOC_W, 3), 245, np.uint8)
    ink = (40, 35, 30)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(doc, "INVOICE #1124", (22, 45), font, 0.9, ink, 2, cv2.LINE_AA)
    cv2.line(doc, (22, 58), (278, 58), ink, 2)
    cv2.putText(doc, "Date: 24-12-2026", (22, 85), font, 0.45, ink, 1, cv2.LINE_AA)
    cv2.putText(doc, "To: Day 11 Studio", (22, 105), font, 0.45, ink, 1, cv2.LINE_AA)

    # A small table
    x0, y0, x1, y1 = 22, 125, 278, 285
    cv2.rectangle(doc, (x0, y0), (x1, y1), ink, 2)
    for y in range(y0 + 32, y1, 32):
        cv2.line(doc, (x0, y), (x1, y), ink, 1)
    cv2.line(doc, (180, y0), (180, y1), ink, 1)
    rows = [("Item", "Price"), ("Camera", "1,200"), ("Lens", "800"), ("Tripod", "300"), ("Cable", "150")]
    for i, (item, price) in enumerate(rows):
        yy = y0 + 22 + 32 * i
        th = 2 if i == 0 else 1
        cv2.putText(doc, item, (30, yy), font, 0.5, ink, th, cv2.LINE_AA)
        cv2.putText(doc, price, (190, yy), font, 0.5, ink, th, cv2.LINE_AA)

    cv2.putText(doc, "TOTAL: 2,450 Rs", (22, 320), font, 0.7, ink, 2, cv2.LINE_AA)
    # A wavy signature and a red stamp
    xs = np.arange(40, 170)
    ys = (370 + 10 * np.sin((xs - 40) / 9.0) * np.cos((xs - 40) / 23.0)).astype(np.int32)
    cv2.polylines(doc, [np.stack([xs, ys], 1)], False, (120, 40, 20), 2, cv2.LINE_AA)
    cv2.circle(doc, (235, 370), 32, (40, 40, 200), 3, cv2.LINE_AA)
    cv2.putText(doc, "PAID", (209, 377), font, 0.6, (40, 40, 200), 2, cv2.LINE_AA)
    return doc


def make_sample_image(width: int = 640, height: int = 480) -> tuple[np.ndarray, np.ndarray]:
    """A photo of the invoice lying tilted on a dark desk, with uneven light."""
    rng = np.random.default_rng(SEED)
    doc = make_flat_document()

    # Dark desk with soft wood grain
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    desk = np.zeros((height, width, 3), np.float32)
    desk[:] = (45, 60, 80)
    desk += (6 * np.sin(xx / 7.0 + yy / 40.0))[..., None]

    # Put the page on the desk with a perspective warp (this is what a camera does)
    src = np.float32([[0, 0], [DOC_W - 1, 0], [DOC_W - 1, DOC_H - 1], [0, DOC_H - 1]])
    m = cv2.getPerspectiveTransform(src, TRUE_CORNERS)
    page = cv2.warpPerspective(doc, m, (width, height), flags=cv2.INTER_LINEAR).astype(np.float32)
    alpha = cv2.warpPerspective(np.full((DOC_H, DOC_W), 1.0, np.float32), m, (width, height))[..., None]
    img = alpha * page + (1 - alpha) * desk

    # Uneven lighting: bright top-left, darker bottom-right (a lamp on the left)
    light = 1.0 - 0.28 * (xx / width * 0.6 + yy / height * 0.4)
    img *= light[..., None]
    img += rng.normal(0, 3, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8), doc


def load_image(argv: list[str]) -> tuple[np.ndarray, np.ndarray | None]:
    """Return (image, flat_truth). flat_truth is only known for the sample."""
    if len(argv) > 1:
        img = cv2.imread(argv[1])  # OpenCV loads as BGR!
        if img is None:
            sys.exit(f"Could not read image: {argv[1]}")
        return img, None
    sample, truth = make_sample_image()
    cv2.imwrite(str(HERE / "sample.png"), sample)
    return sample, truth


def make_grid(size: int = 300, step: int = 30) -> np.ndarray:
    """A square checker-grid with colored corners for the affine vs perspective demo."""
    g = np.full((size, size, 3), 255, np.uint8)
    for i in range(0, size + 1, step):
        p = min(i, size - 1)
        cv2.line(g, (p, 0), (p, size - 1), (60, 60, 60), 2)
        cv2.line(g, (0, p), (size - 1, p), (60, 60, 60), 2)
    for (cx, cy), col in zip([(15, 15), (size - 16, 15), (size - 16, size - 16), (15, size - 16)],
                             [(0, 0, 230), (0, 170, 0), (230, 0, 0), (0, 200, 230)]):
        cv2.circle(g, (cx, cy), 10, col, -1)
    return g


# ----------------------------------------------------------------------------
# From scratch (NumPy)
# ----------------------------------------------------------------------------
def my_rotation_matrix(center: tuple[float, float], angle_deg: float, scale: float) -> np.ndarray:
    """Same formula OpenCV documents for getRotationMatrix2D."""
    cx, cy = center
    a = scale * np.cos(np.radians(angle_deg))
    b = scale * np.sin(np.radians(angle_deg))
    return np.array([[a, b, (1 - a) * cx - b * cy],
                     [-b, a, b * cx + (1 - a) * cy]])


def my_perspective_matrix(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Solve for the 3x3 homography H (with H[2,2] = 1) from 4 point pairs.

    Each pair (x, y) -> (u, v) gives two equations:
      u = (h0 x + h1 y + h2) / (h6 x + h7 y + 1)
      v = (h3 x + h4 y + h5) / (h6 x + h7 y + 1)
    Multiply out -> 8 linear equations, 8 unknowns -> np.linalg.solve.
    """
    a, rhs = [], []
    for (x, y), (u, v) in zip(src, dst):
        a.append([x, y, 1, 0, 0, 0, -u * x, -u * y]); rhs.append(u)
        a.append([0, 0, 0, x, y, 1, -v * x, -v * y]); rhs.append(v)
    h = np.linalg.solve(np.array(a, np.float64), np.array(rhs, np.float64))
    return np.append(h, 1.0).reshape(3, 3)


def my_warp_perspective(gray: np.ndarray, h: np.ndarray, size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Inverse mapping: for EVERY output pixel, ask 'where in the source do I come from?'
    and read that (fractional) position with bilinear interpolation."""
    w_out, h_out = size
    ys, xs = np.mgrid[0:h_out, 0:w_out]
    pts = np.stack([xs.ravel(), ys.ravel(), np.ones(xs.size)]).astype(np.float64)
    src = np.linalg.inv(h) @ pts
    u, v = src[0] / src[2], src[1] / src[2]          # fractional source x, y
    x0, y0 = np.floor(u).astype(int), np.floor(v).astype(int)
    fx, fy = u - x0, v - y0
    valid = (x0 >= 0) & (y0 >= 0) & (x0 + 1 < gray.shape[1]) & (y0 + 1 < gray.shape[0])
    x0c, y0c = np.clip(x0, 0, gray.shape[1] - 2), np.clip(y0, 0, gray.shape[0] - 2)
    g = gray.astype(np.float64)
    val = ((1 - fx) * (1 - fy) * g[y0c, x0c] + fx * (1 - fy) * g[y0c, x0c + 1]
           + (1 - fx) * fy * g[y0c + 1, x0c] + fx * fy * g[y0c + 1, x0c + 1])
    out = np.where(valid, np.rint(val), 0).astype(np.uint8)
    return out.reshape(h_out, w_out), valid.reshape(h_out, w_out)


def clean_border(bw: np.ndarray, margin: int = 3) -> None:
    """The outermost pixels of the warp mix page and desk, which the threshold turns
    into a dashed black frame. Paint a thin margin white (in place)."""
    bw[:margin, :] = bw[-margin:, :] = 255
    bw[:, :margin] = bw[:, -margin:] = 255


def order_corners(pts: np.ndarray) -> np.ndarray:
    """Sort 4 points as TL, TR, BR, BL.
    TL has the smallest x+y, BR the largest; TR has the smallest y-x, BL the largest."""
    pts = pts.reshape(4, 2).astype(np.float32)
    s, d = pts.sum(1), pts[:, 1] - pts[:, 0]
    return np.float32([pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]])


# ----------------------------------------------------------------------------
# Plot helpers
# ----------------------------------------------------------------------------
def rgb(img: np.ndarray) -> np.ndarray:
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def show_values(ax, patch: np.ndarray, title: str, fontsize: float = 9) -> None:
    """Draw a small gray patch big, with its number written on every pixel."""
    ax.imshow(patch, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    for (yy, xx), v in np.ndenumerate(patch):
        ax.text(xx, yy, str(int(v)), ha="center", va="center", fontsize=fontsize,
                color="black" if v > 128 else "white")
    ax.set_xticks(range(patch.shape[1]))
    ax.set_yticks(range(patch.shape[0]))
    ax.set_xlabel("x (column)")
    ax.set_ylabel("y (row)")
    ax.set_title(title, fontsize=11)


def save_two(before: np.ndarray, after: np.ndarray, t1: str, t2: str, path: Path, suptitle: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    for ax, im, t in zip(axes, [before, after], [t1, t2]):
        ax.imshow(rgb(im), cmap="gray" if im.ndim == 2 else None)
        ax.set_title(f"{t}\n{im.shape[1]}x{im.shape[0]}", fontsize=11)
        ax.axis("off")
    fig.suptitle(suptitle, fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=100, bbox_inches="tight")
    plt.close(fig)


def save_interp_zoom(gray: np.ndarray, angle: float, path: Path) -> dict:
    """Rotate with nearest vs bilinear and compare the SAME 8x8 output patch."""
    h, w = gray.shape
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    near = cv2.warpAffine(gray, m, (w, h), flags=cv2.INTER_NEAREST)
    lin = cv2.warpAffine(gray, m, (w, h), flags=cv2.INTER_LINEAR)

    # Choose the patch on the strongest edge near the middle (text on the page)
    edge = np.abs(cv2.Sobel(lin, cv2.CV_32F, 1, 0)) + np.abs(cv2.Sobel(lin, cv2.CV_32F, 0, 1))
    region = np.zeros_like(edge)
    region[h // 4: 3 * h // 4, w // 4: 3 * w // 4] = edge[h // 4: 3 * h // 4, w // 4: 3 * w // 4]
    cy, cx = np.unravel_index(np.argmax(cv2.blur(region, (PATCH, PATCH))), region.shape)
    y0, x0 = cy - PATCH // 2, cx - PATCH // 2
    pn, pl = near[y0:y0 + PATCH, x0:x0 + PATCH], lin[y0:y0 + PATCH, x0:x0 + PATCH]

    fig, axes = plt.subplots(1, 4, figsize=(24, 7.0))
    full = cv2.cvtColor(lin, cv2.COLOR_GRAY2RGB)
    cv2.rectangle(full, (x0 - 2, y0 - 2), (x0 + PATCH + 1, y0 + PATCH + 1), (255, 0, 0), 2)
    axes[0].imshow(full)
    axes[0].set_title(f"Rotated {angle:g} deg - red box = {PATCH}x{PATCH} patch at (x={x0}, y={y0})", fontsize=11)
    axes[0].axis("off")
    show_values(axes[1], pn, "INTER_NEAREST: copies the closest source pixel")
    show_values(axes[2], pl, "INTER_LINEAR: weighted mix of 4 source pixels")
    diff = np.abs(pn.astype(int) - pl.astype(int)).astype(np.uint8)
    show_values(axes[3], diff, "|nearest - linear| (bright = big disagreement)")
    fig.suptitle("Micro detail: the same 8x8 output pixels with two interpolation methods", fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=100, bbox_inches="tight")
    plt.close(fig)
    return {"x": x0, "y": y0, "patch_diff_mean": diff.mean(), "patch_diff_max": int(diff.max()),
            "img_diff_mean": np.abs(near.astype(int) - lin.astype(int)).mean(),
            "near_unique": len(np.unique(pn)), "lin_unique": len(np.unique(pl))}


def save_bilinear_zoom(img: np.ndarray, gray: np.ndarray, h_mat: np.ndarray, warped: np.ndarray,
                       path: Path) -> dict:
    """Follow ONE output pixel of the scan back into the photo and do its bilinear sum by hand."""
    # Pick an output pixel on a text edge (a mid-gray value), inside the title
    cand = np.argwhere((warped[25:60, 20:200] > 100) & (warped[25:60, 20:200] < 160))
    oy, ox = (cand[len(cand) // 2] + [25, 20]).tolist()
    p = np.linalg.inv(h_mat) @ np.array([ox, oy, 1.0])
    u, v = p[0] / p[2], p[1] / p[2]
    xi, yi = int(np.floor(u)), int(np.floor(v))
    fx, fy = u - xi, v - yi
    q = gray[yi:yi + 2, xi:xi + 2].astype(float)
    weights = np.array([[(1 - fx) * (1 - fy), fx * (1 - fy)], [(1 - fx) * fy, fx * fy]])
    by_hand = float((q * weights).sum())

    # 8x8 source patch around the point, plus where the neighbouring output pixels land
    x0, y0 = xi - PATCH // 2 + 1, yi - PATCH // 2 + 1
    patch = gray[y0:y0 + PATCH, x0:x0 + PATCH]
    nb = []
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            r = np.linalg.inv(h_mat) @ np.array([ox + dx, oy + dy, 1.0])
            nb.append((r[0] / r[2] - x0, r[1] / r[2] - y0))

    fig, axes = plt.subplots(1, 3, figsize=(22, 7.8), gridspec_kw={"width_ratios": [1.3, 1, 0.9]})
    full = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).copy()
    cv2.rectangle(full, (x0 - 2, y0 - 2), (x0 + PATCH + 1, y0 + PATCH + 1), (255, 0, 0), 2)
    axes[0].imshow(full)
    axes[0].set_title(f"Photo - red box = {PATCH}x{PATCH} source patch at (x={x0}, y={y0})", fontsize=11)
    axes[0].axis("off")

    show_values(axes[1], patch, "Source patch (gray). Blue dots = where 3x3 output pixels land")
    nbx, nby = zip(*nb)
    axes[1].plot(nbx, nby, "o", color="deepskyblue", markersize=7, markeredgecolor="black")
    axes[1].plot(u - x0, v - y0, "o", color="red", markersize=11, markeredgecolor="white")
    axes[1].add_patch(plt.Rectangle((xi - x0 - 0.5, yi - y0 - 0.5), 2, 2, fill=False, edgecolor="yellow", lw=3))

    cv_val = int(warped[oy, ox])
    lines = [
        f"Output pixel (x={ox}, y={oy}) of the scan",
        "",
        "1) Inverse map with H^-1:",
        f"   source (u, v) = ({u:.2f}, {v:.2f})   <- red dot",
        f"   x0 = {xi}, y0 = {yi}",
        f"   fx = {fx:.2f}, fy = {fy:.2f}",
        "",
        "2) The 4 neighbours (yellow box):",
        f"   {int(q[0, 0]):3d}  {int(q[0, 1]):3d}",
        f"   {int(q[1, 0]):3d}  {int(q[1, 1]):3d}",
        "",
        "3) Weights (1-fx)(1-fy), fx(1-fy), ...:",
        f"   {weights[0, 0]:.3f}  {weights[0, 1]:.3f}",
        f"   {weights[1, 0]:.3f}  {weights[1, 1]:.3f}   (sum = 1)",
        "",
        f"4) Sum = {by_hand:.2f}  -> round -> {round(by_hand)}",
        f"   cv2.warpPerspective gave: {cv_val}",
    ]
    axes[2].axis("off")
    axes[2].text(0.0, 0.97, "\n".join(lines), va="top", ha="left", family="monospace", fontsize=12.5)
    axes[2].set_title("Bilinear interpolation worked by hand", fontsize=12)
    fig.suptitle("Micro detail: every scan pixel is read from a FRACTIONAL position in the photo", fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=100, bbox_inches="tight")
    plt.close(fig)
    return {"ox": ox, "oy": oy, "u": u, "v": v, "fx": fx, "fy": fy, "q": q.astype(int).tolist(),
            "w": weights, "by_hand": by_hand, "cv": cv_val, "x0": x0, "y0": y0}


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main() -> None:
    OUT.mkdir(exist_ok=True)
    img, truth = load_image(sys.argv)
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    np.set_printoptions(precision=3, suppress=True)
    print("\n--- Image ---")
    print(f"shape={img.shape}  dtype={img.dtype}  gray mean={gray.mean():.1f}")

    # ---- 1. Translation: x' = x + tx, y' = y + ty --------------------------
    tx, ty = 60, 40
    m_t = np.float32([[1, 0, tx], [0, 1, ty]])
    translated = cv2.warpAffine(img, m_t, (w, h), borderValue=(0, 0, 0))
    cv2.imwrite(str(OUT / "translate.png"), translated)
    same = np.array_equal(translated[ty:, tx:], img[:h - ty, :w - tx])
    black = (translated.sum(2) == 0).mean() * 100
    print("\n--- 1. Translation ---")
    print(f"M =\n{m_t}")
    print(f"pixel (100, 100) -> (160, 140): {img[100, 100].tolist()} == {translated[140, 160].tolist()}   "
          f"whole shifted block identical: {same}   new black border = {black:.1f} % of pixels")

    # ---- 2. Rotation + scale -----------------------------------------------
    angle, scale = 30, 0.8
    m_r = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)
    my_r = my_rotation_matrix((w / 2, h / 2), angle, scale)
    rotated = cv2.warpAffine(img, m_r, (w, h), borderValue=(0, 0, 0))
    cv2.imwrite(str(OUT / "rotate_scale.png"), rotated)
    print("\n--- 2. Rotation + scale ---")
    print(f"cv2.getRotationMatrix2D(center=({w / 2:g}, {h / 2:g}), {angle}, {scale}) =\n{m_r}")
    print(f"my formula max difference = {np.abs(m_r - my_r).max():.2e}")
    print(f"a = s*cos(30) = {scale * np.cos(np.radians(angle)):.3f}   b = s*sin(30) = {scale * np.sin(np.radians(angle)):.3f}")
    print(f"center ({w / 2:g}, {h / 2:g}) maps to {(m_r @ [w / 2, h / 2, 1]).round(2).tolist()} (it stays put)")

    # ---- 3. Shear: x' = x + k*y ---------------------------------------------
    k = 0.3
    m_s = np.float32([[1, k, 0], [0, 1, 0]])
    sheared = cv2.warpAffine(img, m_s, (int(w + k * h), h), borderValue=(0, 0, 0))
    cv2.imwrite(str(OUT / "shear.png"), sheared)
    print("\n--- 3. Shear ---")
    print(f"M =\n{m_s}\nnew width = w + k*h = {w} + {k}*{h} = {sheared.shape[1]}   "
          f"bottom row moves right by {k * (h - 1):.1f} px, top row by 0")

    # ---- 4. Affine from 3 point pairs ---------------------------------------
    src3 = np.float32([[0, 0], [w - 1, 0], [0, h - 1]])
    dst3 = np.float32([[60, 90], [w - 70, 20], [120, h - 50]])
    m_a = cv2.getAffineTransform(src3, dst3)
    aff = cv2.warpAffine(img, m_a, (w, h), borderValue=(0, 0, 0))
    a_src, a_dst = img.copy(), aff.copy()
    for (p, q_), col in zip(zip(src3, dst3), [(0, 0, 255), (0, 200, 0), (255, 0, 0)]):
        cv2.circle(a_src, tuple(int(c) for c in p), 12, col, -1)
        cv2.circle(a_dst, tuple(int(c) for c in q_), 12, col, -1)
    fourth = m_a @ [w - 1, h - 1, 1]
    save_two(a_src, a_dst, "Source: 3 colored points", "After getAffineTransform + warpAffine",
             OUT / "affine_3pt.png", "Affine warp from 3 point pairs (red, green, blue dots)")
    print("\n--- 4. Affine from 3 points ---")
    print(f"src = {src3.tolist()}\ndst = {dst3.tolist()}\nM =\n{m_a}")
    print(f"4th corner ({w - 1}, {h - 1}) is not chosen, it is forced to {fourth.round(1).tolist()} "
          f"(= dst1 + dst2 - dst0 = {(dst3[1] + dst3[2] - dst3[0]).tolist()})")

    # ---- 5. Affine vs perspective on a grid ---------------------------------
    grid = make_grid()
    s = grid.shape[0]
    sq = np.float32([[0, 0], [s - 1, 0], [s - 1, s - 1], [0, s - 1]])
    aff_dst = np.float32([[40, 30], [300, 60], [340, 330], [80, 300]])     # 4th = 1 + 2 - 0 (parallelogram)
    per_dst = np.float32([[110, 40], [270, 40], [370, 330], [10, 330]])    # trapezoid (like a road)
    m_ga = cv2.getAffineTransform(sq[[0, 1, 3]], aff_dst[[0, 1, 3]])
    m_gp = cv2.getPerspectiveTransform(sq, per_dst)
    g_aff = cv2.warpAffine(grid, m_ga, (380, 360), borderValue=(200, 200, 200))
    g_per = cv2.warpPerspective(grid, m_gp, (380, 360), borderValue=(200, 200, 200))

    def edge_angles(pts):
        tl, tr, br, bl = pts
        ang = lambda a, b: np.degrees(np.arctan2(b[1] - a[1], b[0] - a[0]))
        return ang(bl, tl), ang(br, tr), np.linalg.norm(tr - tl), np.linalg.norm(br - bl)

    a_pts = cv2.transform(sq[None], m_ga)[0]
    p_pts = cv2.perspectiveTransform(sq[None], m_gp)[0]
    la, ra, ta, ba = edge_angles(a_pts)
    lp, rp, tp, bp = edge_angles(p_pts)
    fig, axes = plt.subplots(1, 3, figsize=(17, 6))
    for ax, im, t in zip(axes, [grid, g_aff, g_per],
                         ["Original square grid", f"Affine (2x3): left edge {la:.1f} deg, right {ra:.1f} deg\n"
                          f"top {ta:.0f} px, bottom {ba:.0f} px -> still parallel",
                          f"Perspective (3x3): left edge {lp:.1f} deg, right {rp:.1f} deg\n"
                          f"top {tp:.0f} px, bottom {bp:.0f} px -> lines converge"]):
        ax.imshow(rgb(im))
        ax.set_title(t, fontsize=11)
        ax.axis("off")
    fig.suptitle("Affine keeps parallel lines parallel. Perspective does not.", fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(OUT / "affine_vs_perspective.png", dpi=100)
    plt.close(fig)
    print("\n--- 5. Affine vs perspective (300x300 grid) ---")
    print(f"affine     : left edge {la:.1f} deg, right edge {ra:.1f} deg, top {ta:.1f} px, bottom {ba:.1f} px")
    print(f"perspective: left edge {lp:.1f} deg, right edge {rp:.1f} deg, top {tp:.1f} px, bottom {bp:.1f} px")
    print(f"perspective matrix (bottom row is what affine does not have):\n{m_gp}")

    # ---- 6. Interpolation micro detail --------------------------------------
    z = save_interp_zoom(gray, 15, OUT / "pixel_zoom_interpolation.png")
    print("\n--- 6. Interpolation (rotate 15 deg) ---")
    print(f"patch at (x={z['x']}, y={z['y']}): nearest has {z['near_unique']} different values, "
          f"linear has {z['lin_unique']}")
    print(f"|nearest - linear| in the patch: mean {z['patch_diff_mean']:.1f}, max {z['patch_diff_max']}   "
          f"whole image mean {z['img_diff_mean']:.2f}")

    # ---- 7. Document scanner -------------------------------------------------
    print("\n--- 7. Document scanner ---")
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    t, mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    cv2.imwrite(str(OUT / "doc_mask.png"), mask)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    biggest = max(cnts, key=cv2.contourArea)
    area_pct = cv2.contourArea(biggest) / (h * w) * 100
    peri = cv2.arcLength(biggest, True)
    approx = cv2.approxPolyDP(biggest, 0.02 * peri, True)
    print(f"Otsu threshold t = {t:.0f}   contours: {len(cnts)}   biggest covers {area_pct:.1f} % "
          f"of the image   approxPolyDP (2 % of {peri:.0f} px) -> {len(approx)} corners")
    if area_pct < 10:
        print("No big page found -> using the whole image")
        approx = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    elif len(approx) != 4:
        print("Not exactly 4 corners -> using cv2.minAreaRect instead")
        approx = cv2.boxPoints(cv2.minAreaRect(biggest))
    corners = order_corners(approx)
    names = ["TL", "TR", "BR", "BL"]
    print("ordered corners: " + "  ".join(f"{n}={c.round().astype(int).tolist()}" for n, c in zip(names, corners)))
    if truth is not None:
        err = np.linalg.norm(corners - TRUE_CORNERS, axis=1)
        print("error vs true corners (px): " + "  ".join(f"{n}={e:.1f}" for n, e in zip(names, err)))

    vis = img.copy()
    cv2.drawContours(vis, [biggest], -1, (0, 200, 255), 2)
    for n, c, col in zip(names, corners, [(0, 0, 255), (0, 200, 0), (255, 0, 0), (255, 0, 255)]):
        cx, cy = (int(round(v)) for v in c)
        cv2.circle(vis, (cx, cy), 8, col, -1)
        txt = f"{n} ({cx},{cy})"
        tx_ = min(max(cx - 40, 5), w - 120)
        ty_ = cy - 14 if n in ("TL", "TR") else cy + 24   # top labels above, bottom labels below
        cv2.putText(vis, txt, (tx_, ty_), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(vis, txt, (tx_, ty_), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(str(OUT / "doc_corners.png"), vis)

    tl, tr, br, bl = corners
    out_w = int(round(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))))
    out_h = int(round(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))))
    dst4 = np.float32([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]])
    m_p = cv2.getPerspectiveTransform(corners, dst4)
    warped = cv2.warpPerspective(img, m_p, (out_w, out_h), flags=cv2.INTER_LINEAR)
    cv2.imwrite(str(OUT / "warped.png"), warped)
    print(f"top {np.linalg.norm(tr - tl):.1f} / bottom {np.linalg.norm(br - bl):.1f} -> width {out_w}   "
          f"left {np.linalg.norm(bl - tl):.1f} / right {np.linalg.norm(br - tr):.1f} -> height {out_h}")
    print(f"perspective matrix H =\n{m_p}")
    wg = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    third = out_w // 3
    print(f"warped page brightness: left third {wg[:, :third].mean():.1f}  right third "
          f"{wg[:, -third:].mean():.1f}  (uneven light is still there)")

    scanned = cv2.adaptiveThreshold(cv2.GaussianBlur(wg, (3, 3), 0), 255,
                                    cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 25, 12)
    clean_border(scanned)
    cv2.imwrite(str(OUT / "scanned.png"), scanned)
    print(f"scanned (adaptive threshold 25 / C=12): {(scanned == 0).mean() * 100:.1f} % black ink pixels")

    # ---- 8. Compare with the ground truth (sample only) ----------------------
    if truth is not None:
        sq_doc = np.float32([[0, 0], [DOC_W - 1, 0], [DOC_W - 1, DOC_H - 1], [0, DOC_H - 1]])
        m_true_size = cv2.getPerspectiveTransform(corners, sq_doc)
        scan_t = cv2.adaptiveThreshold(
            cv2.GaussianBlur(cv2.warpPerspective(gray, m_true_size, (DOC_W, DOC_H)), (3, 3), 0),
            255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 25, 12)
        clean_border(scan_t)
        truth_bw = np.where(cv2.cvtColor(truth, cv2.COLOR_BGR2GRAY) > 128, 255, 0).astype(np.uint8)
        wrong = scan_t != truth_bw
        err_vis = cv2.cvtColor(truth_bw, cv2.COLOR_GRAY2BGR) // 2 + 120
        err_vis[wrong & (scan_t == 0)] = (0, 0, 255)       # extra ink in the scan -> red
        err_vis[wrong & (scan_t == 255)] = (255, 120, 0)   # missing ink in the scan -> blue
        cv2.imwrite(str(OUT / "scan_error.png"), err_vis)
        print("\n--- 8. Scan vs ground truth (both 300x420, black/white) ---")
        print(f"pixels that agree: {(~wrong).mean() * 100:.2f} %   wrong: {wrong.sum():,} of {wrong.size:,} "
              f"(extra ink {(wrong & (scan_t == 0)).sum():,}, missing ink {(wrong & (scan_t == 255)).sum():,})")

    # ---- 9. From scratch vs OpenCV -------------------------------------------
    my_h = my_perspective_matrix(corners, dst4)
    mine, valid = my_warp_perspective(gray, my_h, (out_w, out_h))
    cv_w = cv2.warpPerspective(gray, m_p, (out_w, out_h), flags=cv2.INTER_LINEAR)
    d = np.abs(mine.astype(int) - cv_w.astype(int))[valid]
    print("\n--- 9. From scratch (NumPy) vs OpenCV ---")
    print(f"my 8x8 solve vs cv2.getPerspectiveTransform: max difference = {np.abs(my_h - m_p).max():.2e}")
    print(f"my warp vs cv2.warpPerspective ({valid.sum():,} pixels): identical {(d == 0).mean() * 100:.2f} %  "
          f"within 1 {(d <= 1).mean() * 100:.2f} %  max diff {d.max()}  mean diff {d.mean():.3f}")
    print("(OpenCV rounds the bilinear weights to 1/32 steps for speed, so tiny 1-level differences are normal)")

    b = save_bilinear_zoom(img, gray, m_p, cv_w, OUT / "pixel_zoom_bilinear.png")
    print(f"\npixel_zoom_bilinear: output ({b['ox']}, {b['oy']}) -> source ({b['u']:.2f}, {b['v']:.2f})  "
          f"fx={b['fx']:.2f} fy={b['fy']:.2f}  neighbours {b['q']}")
    print(f"  weights {b['w'].round(3).tolist()}  by hand {b['by_hand']:.2f} -> {round(b['by_hand'])}   "
          f"cv2 {b['cv']}   patch at (x={b['x0']}, y={b['y0']})")

    # ---- Summary grid ---------------------------------------------------------
    panels = [("Original photo", img), (f"Translate (+{tx}, +{ty})", translated),
              (f"Rotate {angle} deg, scale {scale}", rotated), (f"Shear k={k}", sheared),
              ("Affine from 3 points", aff), ("Perspective grid", g_per),
              (f"Otsu page mask (t={t:.0f})", mask), ("4 ordered corners", vis),
              (f"Warped top-down {out_w}x{out_h}", warped), ("Scanned (adaptive threshold)", scanned)]
    if truth is not None:
        panels += [("Ground truth page", truth), ("Scan errors (red extra, blue missing)", err_vis)]
    rows = (len(panels) + 3) // 4
    fig, axes = plt.subplots(rows, 4, figsize=(18, 5 * rows))
    for ax in axes.flat:
        ax.axis("off")
    for ax, (title, im) in zip(axes.flat, panels):
        ax.imshow(rgb(im), cmap="gray" if im.ndim == 2 else None)
        ax.set_title(title, fontsize=12)
    fig.suptitle("Day 11 - Geometric Transforms: affine & perspective warps -> document scanner", fontsize=17)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(OUT / "day11_summary.png", dpi=90)
    plt.close(fig)

    print(f"\nSaved {len(list(OUT.glob('*.png')))} images to {OUT}")


if __name__ == "__main__":
    main()
