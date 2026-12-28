"""
Day 15 - Capstone: Mini Photo Editor
====================================
Goal: put the whole challenge together in one small app that finds faces,
turns a photo into a cartoon, and applies photo edits one after another.

What this script does:
  1. Finds faces with classic tools only: skin color (Day 2), morphology
     (Day 9), contours (Day 10), and a check that there are two eyes
  2. Measures how good the found boxes are, and shows when the method fails
  3. Makes a cartoon: bilateral filter (Day 6) + 16 colors with k-means
     + black outlines from adaptive thresholding (Day 5)
  4. Builds k-means from scratch with NumPy and compares it with cv2.kmeans
  5. Mini editor: contrast, warm, sharpen, vignette, sketch, cartoon,
     privacy (hides faces) and negative. Edits can be chained like a recipe

Usage:
  python Day15_Capstone_Photo_Editor/main.py                          # generated sample
  python Day15_Capstone_Photo_Editor/main.py path/to/img.jpg          # your own photo
  python Day15_Capstone_Photo_Editor/main.py img.jpg privacy cartoon  # your own recipe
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

SEED = 15            # fixed random seed so every run gives the same numbers
PATCH = 8            # size of the zoomed patches
MAX_WIDTH = 720      # bigger photos are made smaller first (faster)
COLORS = 16          # number of colors in the cartoon
BLOCKS = 9           # a hidden face is about 9 big squares wide

# Skin color range in YCrCb: Y = brightness, Cr = redness, Cb = blueness.
# Light and dark skin differ mostly in Y, so Y only gets a low minimum.
SKIN_LOW = (60, 135, 77)
SKIN_HIGH = (255, 173, 127)

DEFAULT_RECIPE = ["contrast", "warm", "sharpen", "vignette"]

# The true face boxes (x, y, w, h) of the generated sample, used only for scoring
TRUE_FACES = [(102, 131, 96, 124), (302, 111, 96, 124), (502, 141, 96, 124)]


# ---------------------------------------------------------------- sample
def draw_person(img, cx, cy, skin, hair, shirt, long_hair) -> None:
    """Draw one person. (cx, cy) is the middle of the face. All colors are BGR."""
    aa = cv2.LINE_AA
    darker = tuple(int(v * 0.8) for v in skin)
    if long_hair:
        cv2.ellipse(img, (cx, cy + 12), (64, 88), 0, 0, 360, hair, -1, aa)
    cv2.ellipse(img, (cx, cy + 190), (92, 105), 0, 180, 360, shirt, -1, aa)     # body
    cv2.rectangle(img, (cx - 92, cy + 190), (cx + 92, img.shape[0]), shirt, -1)
    cv2.rectangle(img, (cx - 20, cy + 45), (cx + 20, cy + 84), darker, -1)      # neck
    cv2.ellipse(img, (cx, cy + 90), (30, 12), 0, 0, 360, (235, 235, 235), -1, aa)  # collar
    cv2.ellipse(img, (cx, cy - 12), (54, 66), 0, 180, 360, hair, -1, aa)        # hair on top
    cv2.ellipse(img, (cx, cy), (48, 62), 0, 0, 360, skin, -1, aa)               # face
    cv2.ellipse(img, (cx, cy - 38), (44, 26), 0, 180, 360, hair, -1, aa)        # fringe
    for side in (-1, 1):
        ex = cx + side * 19
        cv2.ellipse(img, (ex, cy - 8), (10, 6), 0, 0, 360, (245, 245, 245), -1, aa)
        cv2.circle(img, (ex, cy - 8), 5, (45, 35, 30), -1, aa)
        cv2.line(img, (ex - 11, cy - 22), (ex + 11, cy - 23), hair, 3, aa)
    cv2.line(img, (cx, cy), (cx - 4, cy + 14), darker, 2, aa)
    cv2.line(img, (cx - 4, cy + 14), (cx + 4, cy + 15), darker, 2, aa)
    cv2.ellipse(img, (cx, cy + 26), (18, 10), 0, 10, 170, (60, 50, 150), 3, aa)


def make_sample(width: int = 720, height: int = 440) -> np.ndarray:
    """Three people in a park, plus two skin-colored things that are NOT faces."""
    t = np.linspace(0, 1, height)[:, None, None]
    sky = (1 - t) * np.array([225, 170, 110]) + t * np.array([240, 225, 205])
    img = np.repeat(sky, width, axis=1).astype(np.uint8)
    rng = np.random.default_rng(SEED)
    for x in range(-20, width + 40, 38):                                        # trees
        r = int(rng.integers(34, 58))
        cv2.circle(img, (x, 250), r, (60, int(rng.integers(105, 150)), 70), -1, cv2.LINE_AA)
    cv2.rectangle(img, (0, 265), (width, height), (85, 165, 110), -1)           # grass

    draw_person(img, 150, 193, (165, 190, 232), (35, 38, 45), (170, 90, 50), False)
    draw_person(img, 350, 173, (105, 145, 198), (28, 28, 32), (70, 70, 190), True)
    draw_person(img, 550, 203, (62, 88, 135), (25, 25, 28), (60, 190, 230), False)

    cv2.rectangle(img, (20, 40), (170, 84), (95, 140, 190), -1)                 # wooden sign
    cv2.putText(img, "PARK", (52, 73), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (40, 60, 80), 3, cv2.LINE_AA)
    cv2.circle(img, (664, 90), 42, (90, 150, 215), -1, cv2.LINE_AA)             # ball in the air
    cv2.ellipse(img, (664, 60), (44, 30), 0, 20, 160, (50, 70, 110), 3, cv2.LINE_AA)

    # Light from the left + a little camera noise, so it is less perfect
    light = np.linspace(1.06, 0.92, width)[None, :, None]
    noisy = img * light + rng.normal(0, 4, img.shape)
    return np.clip(noisy, 0, 255).astype(np.uint8)


def load_image(argv: list[str]) -> np.ndarray:
    if len(argv) > 1:
        img = cv2.imread(argv[1])
        if img is None:
            sys.exit(f"Could not read image: {argv[1]}")
        if img.shape[1] > MAX_WIDTH:
            scale = MAX_WIDTH / img.shape[1]
            img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        return img
    sample = make_sample()
    cv2.imwrite(str(HERE / "sample.png"), sample)
    return sample


# -------------------------------------------------------- face detection
def skin_masks(img: np.ndarray):
    """Returns (raw mask, cleaned mask). White = the color looks like skin."""
    ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
    raw = cv2.inRange(ycrcb, SKIN_LOW, SKIN_HIGH)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    return raw, cv2.morphologyEx(raw, cv2.MORPH_OPEN, kernel)     # removes specks


def has_two_eyes(contour, clean: np.ndarray, box) -> bool:
    """Eyes and eyebrows are not skin colored, so they are HOLES in the mask.

    Look for one hole on the left and one on the right at about the same height.
    """
    x, y, w, h = box
    filled = np.zeros_like(clean)
    cv2.drawContours(filled, [contour], -1, 255, -1)
    holes = cv2.bitwise_and(filled, cv2.bitwise_not(clean))[y:y + h, x:x + w]
    n, _, stats, centers = cv2.connectedComponentsWithStats(holes)
    left, right = [], []
    for i in range(1, n):                                         # 0 is the background
        cx, cy = centers[i][0] / w, centers[i][1] / h             # position from 0 to 1
        if stats[i, cv2.CC_STAT_AREA] >= 0.003 * w * h and 0.15 < cy < 0.6:
            if 0.1 < cx < 0.45:
                left.append(cy)
            elif 0.55 < cx < 0.9:
                right.append(cy)
    return any(abs(a - b) < 0.1 for a in left for b in right)


def find_faces(img: np.ndarray):
    """Returns (faces, all candidates). A candidate is (box, reason it was accepted/rejected)."""
    _, clean = skin_masks(img)
    contours, _ = cv2.findContours(clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    faces, candidates = [], []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if cv2.contourArea(c) < 0.004 * clean.size:
            continue                                              # too small to be a face
        ratio = h / w
        if not 0.8 <= ratio <= 2.2:
            reason = f"no: shape {ratio:.2f}"
        else:
            h = min(h, round(1.35 * w))                           # cut off the neck
            if has_two_eyes(c, clean, (x, y, w, h)):
                reason = "FACE"
                faces.append((x, y, w, h))
            else:
                reason = "no: 2 eyes missing"
        candidates.append(((x, y, w, h), reason, ratio, cv2.contourArea(c)))
    return sorted(faces), sorted(candidates, key=lambda c: c[0])


def iou(a, b) -> float:
    """Overlap of two boxes: shared area / total area. 1 = perfect, 0 = no overlap."""
    w = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    h = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    shared = max(0, w) * max(0, h)
    return shared / (a[2] * a[3] + b[2] * b[3] - shared)


def gray_world(img: np.ndarray) -> np.ndarray:
    """White balance: scale the channels so that B, G and R get the same mean."""
    means = img.reshape(-1, 3).mean(axis=0)
    return np.clip(np.rint(img * (means.mean() / means)), 0, 255).astype(np.uint8)


# --------------------------------------------------------------- cartoon
def nearest_center(pixels: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """For every pixel: the number of the closest color."""
    distances = np.stack([((pixels - c) ** 2).sum(axis=1) for c in centers])
    return distances.argmin(axis=0)


def start_labels(pixels: np.ndarray, k: int) -> np.ndarray:
    """First guess: sort the pixels by brightness and cut them into k equal groups."""
    order = pixels.sum(axis=1).argsort(kind="stable")
    labels = np.empty(len(pixels), np.int32)
    labels[order] = np.arange(len(pixels)) * k // len(pixels)
    return labels


def kmeans_numpy(pixels: np.ndarray, k: int, max_steps: int = 300):
    """K-means from scratch. Returns (k colors, number of steps)."""
    labels = start_labels(pixels, k)
    centers = np.zeros((k, 3), np.float32)
    for step in range(1, max_steps + 1):
        for i in range(k):                                        # 1) average of each group
            if (labels == i).any():
                centers[i] = pixels[labels == i].mean(axis=0, dtype=np.float64)
        new = nearest_center(pixels, centers)                     # 2) regroup the pixels
        if (new == labels).all():                                 # nothing moved: done
            break
        labels = new
    return centers, step


def outlines(img: np.ndarray) -> np.ndarray:
    """Black lines where a pixel is darker than its neighbourhood (Day 5)."""
    gray = cv2.medianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), 5)
    return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 9, 4)


def cartoon_steps(img: np.ndarray) -> dict:
    """Returns every stage of the cartoon effect."""
    smooth = img
    for _ in range(4):                                            # several weak passes look better
        smooth = cv2.bilateralFilter(smooth, 9, 20, 7)
    pixels = smooth.reshape(-1, 3).astype(np.float32)
    rng = np.random.default_rng(SEED)
    some = pixels[rng.choice(len(pixels), min(20000, len(pixels)), replace=False)]  # faster
    centers, steps = kmeans_numpy(some, COLORS)
    labels = nearest_center(pixels, centers)
    flat = np.rint(centers).astype(np.uint8)[labels].reshape(img.shape)
    lines = outlines(img)
    return {"smooth": smooth, "flat": flat, "lines": lines,
            "cartoon": cv2.bitwise_and(flat, flat, mask=lines),
            "centers": centers, "labels": labels, "steps": steps, "some": some}


# ---------------------------------------------------------- editor tools
# Every tool takes (image, faces) and returns a new image of the same size.
def tool_contrast(img, faces):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)                    # Day 4: CLAHE on L only
    lab[..., 0] = cv2.createCLAHE(2.0, (8, 8)).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def tool_warm(img, faces):
    return np.clip(np.rint(img * np.array([0.88, 1.0, 1.10])), 0, 255).astype(np.uint8)


def tool_sharpen(img, faces):
    blur = cv2.GaussianBlur(img, (0, 0), 2)                       # Day 7: unsharp mask
    return cv2.addWeighted(img, 1.6, blur, -0.6, 0)


def tool_vignette(img, faces):
    h, w = img.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    distance = np.hypot((xx - w / 2) / (w / 2), (yy - h / 2) / (h / 2))   # 0 center, 1.41 corner
    return np.rint(img * (1 - 0.3 * distance ** 2)[..., None]).astype(np.uint8)


def tool_sketch(img, faces):
    gray = cv2.medianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), 3)
    sketch = cv2.divide(gray, cv2.GaussianBlur(gray, (0, 0), 8), scale=256)    # Day 8
    return cv2.cvtColor(sketch, cv2.COLOR_GRAY2BGR)


def tool_cartoon(img, faces):
    return cartoon_steps(img)["cartoon"]


def tool_privacy(img, faces):
    out = img.copy()
    for x, y, w, h in faces:
        face = out[y:y + h, x:x + w]                              # a view: edits change out
        tiny = cv2.resize(face, (BLOCKS, max(1, round(BLOCKS * h / w))), interpolation=cv2.INTER_AREA)
        face[:] = cv2.resize(tiny, (w, h), interpolation=cv2.INTER_NEAREST)
    return out


def tool_negative(img, faces):
    return 255 - img


TOOLS = {"contrast": tool_contrast, "warm": tool_warm, "sharpen": tool_sharpen,
         "vignette": tool_vignette, "sketch": tool_sketch, "cartoon": tool_cartoon,
         "privacy": tool_privacy, "negative": tool_negative}


# --------------------------------------------------------------- helpers
def rgb(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def save(name: str, img: np.ndarray) -> None:
    cv2.imwrite(str(OUT / f"{name}.png"), img)


def label(img, text, x, y, color) -> None:
    """Text on a dark strip, so it can be read on any background."""
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    x = min(max(0, x), max(0, img.shape[1] - tw - 6))
    y = max(th + 8, y)
    cv2.rectangle(img, (x, y - th - 8), (x + tw + 6, y), (30, 30, 30), -1)
    cv2.putText(img, text, (x + 3, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)


def draw_boxes(img, items) -> np.ndarray:
    out = img.copy()
    for (x, y, w, h), text in items:
        color = (80, 255, 80) if text.lower().startswith("face") else (90, 110, 255)
        cv2.rectangle(out, (x, y), (x + w - 1, y + h - 1), color, 2)
        label(out, text, x, y - 2, color)
    return out


def show_patch(ax, patch, x0, y0, title, vmin=0, vmax=255) -> None:
    """Zoomed gray patch with the number written on every pixel."""
    ax.imshow(patch, cmap="gray", vmin=vmin, vmax=vmax, interpolation="nearest")
    for (yy, xx), v in np.ndenumerate(patch):
        ax.text(xx, yy, str(int(v)), ha="center", va="center", fontsize=9,
                color="black" if (v - vmin) / (vmax - vmin) > 0.5 else "white")
    patch_axes(ax, x0, y0, title)


def show_color_patch(ax, patch, x0, y0, title) -> None:
    """Zoomed color patch with R, G, B written on every pixel."""
    ax.imshow(rgb(patch), interpolation="nearest")
    for yy in range(PATCH):
        for xx in range(PATCH):
            b, g, r = (int(v) for v in patch[yy, xx])
            ax.text(xx, yy, f"{r}\n{g}\n{b}", ha="center", va="center", fontsize=7.5,
                    color="black" if 0.114 * b + 0.587 * g + 0.299 * r > 128 else "white")
    patch_axes(ax, x0, y0, title)


def patch_axes(ax, x0, y0, title) -> None:
    ax.set_title(title)
    ax.set_xticks(range(PATCH), range(x0, x0 + PATCH))
    ax.set_yticks(range(PATCH), range(y0, y0 + PATCH))
    ax.set_xlabel("x (column)")
    ax.set_ylabel("y (row)")


def show_location(ax, img, x0, y0) -> None:
    full = rgb(img)
    cv2.rectangle(full, (x0 - 4, y0 - 4), (x0 + PATCH + 3, y0 + PATCH + 3), (255, 0, 0), 2)
    ax.imshow(full)
    ax.set_title(f"Red box = {PATCH}x{PATCH} patch at (x={x0}, y={y0})")
    ax.axis("off")


def eye_patch(img, faces) -> tuple[int, int]:
    """Top-left corner of a patch on the edge of the first face's left eye."""
    h, w = img.shape[:2]
    if faces:
        x, y, fw, fh = faces[0]
        x0, y0 = x + round(0.19 * fw), y + round(0.22 * fh)
    else:
        x0, y0 = w // 2, h // 2
    return min(x0, w - PATCH), min(y0, h - PATCH)


# ----------------------------------------------------- micro-detail images
def save_skin_zoom(img, raw, x0, y0, path) -> None:
    """Color, redness (Cr) and the skin yes/no answer for the same 64 pixels."""
    area = (slice(y0, y0 + PATCH), slice(x0, x0 + PATCH))
    patch = img[area]
    ycc = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)[area]
    for name, (r, c) in (("first", (0, 0)), ("last", (PATCH - 1, PATCH - 1))):
        b, g, rr = (int(v) for v in patch[r, c])
        yv = 0.299 * rr + 0.587 * g + 0.114 * b
        print(f"Skin patch, {name} pixel (x={x0 + c}, y={y0 + r}): R,G,B = {rr},{g},{b} -> Y = {yv:.1f}, "
              f"Cr = 0.713*({rr} - {yv:.1f}) + 128 = {0.713 * (rr - yv) + 128:.1f}  "
              f"OpenCV Y,Cr,Cb = {ycc[r, c].tolist()}  mask = {raw[area][r, c]}")
    print(f"Skin patch: {int((raw[area] > 0).sum())} of {PATCH * PATCH} pixels are skin")
    fig, axes = plt.subplots(1, 4, figsize=(25, 6.4), width_ratios=[1.6, 1, 1, 1], layout="constrained")
    show_location(axes[0], img, x0, y0)
    show_color_patch(axes[1], patch, x0, y0, "Color patch (R, G, B)")
    show_patch(axes[2], ycc[..., 1], x0, y0, f"Cr = redness (skin: {SKIN_LOW[1]} to {SKIN_HIGH[1]})", 110, 170)
    show_patch(axes[3], raw[area], x0, y0, "Skin mask (255 = skin, 0 = not skin)")
    fig.suptitle("Micro detail: skin is a range of numbers, and the eye falls outside it", fontsize=15)
    fig.savefig(path, dpi=85)
    plt.close(fig)


def save_cartoon_zoom(img, steps, x0, y0, path) -> None:
    area = (slice(y0, y0 + PATCH), slice(x0, x0 + PATCH))
    stages = (("Original", img), ("1) Smoothed", steps["smooth"]),
              (f"2) Only {COLORS} colors", steps["flat"]), ("3) + outlines = cartoon", steps["cartoon"]))
    fig, axes = plt.subplots(1, 5, figsize=(31, 6.4), width_ratios=[1.6, 1, 1, 1, 1], layout="constrained")
    show_location(axes[0], img, x0, y0)
    for ax, (name, im) in zip(axes[1:], stages):
        n = len(np.unique(im[area].reshape(-1, 3), axis=0))
        print(f"Cartoon patch, {name:<24} {n:>2} different colors in 64 pixels, "
              f"first pixel R,G,B = {im[y0, x0][::-1].tolist()}")
        show_color_patch(ax, im[area], x0, y0, f"{name}\n{n} different colors")
    fig.suptitle("Micro detail: from many slightly different colors to a few flat ones (R, G, B)", fontsize=15)
    fig.savefig(path, dpi=85)
    plt.close(fig)


# ------------------------------------------------------------ other figures
def save_palette(centers, share, path) -> None:
    order = np.argsort(-share)
    fig, ax = plt.subplots(figsize=(max(10, 1.05 * COLORS), 4.6), layout="constrained")
    for i, c in enumerate(order):
        b, g, r = (int(v) for v in np.rint(centers[c]))
        ax.bar(i, share[c], color=(r / 255, g / 255, b / 255), edgecolor="black")
        ax.text(i, share[c] + 0.5, f"{share[c]:.1f} %", ha="center", fontsize=10)
    names = ["\n".join(str(int(v)) for v in np.rint(centers[c])[::-1]) for c in order]
    ax.set_xticks(range(len(order)), names)
    ax.set_xlabel("Color (R, G, B from top to bottom)")
    ax.set_ylabel("Share of all pixels (%)")
    ax.set_ylim(0, share.max() * 1.15)
    ax.set_title(f"The {len(order)} colors that k-means picked")
    fig.savefig(path, dpi=100)
    plt.close(fig)


def save_grid(panels, title, path, rows, cols, size) -> None:
    fig, axes = plt.subplots(rows, cols, figsize=size, layout="constrained")
    for ax in axes.flat:
        ax.axis("off")
    for ax, (name, im) in zip(axes.flat, panels):
        ax.imshow(im if im.ndim == 2 else rgb(im), cmap="gray", vmin=0, vmax=255)
        ax.set_title(name, fontsize=11)
    fig.suptitle(title, fontsize=16)
    fig.savefig(path, dpi=100)
    plt.close(fig)


# ------------------------------------------------------------------ main
def main() -> None:
    recipe = [a.lower() for a in sys.argv[2:]] or DEFAULT_RECIPE
    unknown = [r for r in recipe if r not in TOOLS]
    if unknown:
        sys.exit(f"Unknown edit: {', '.join(unknown)}. Choose from: {', '.join(TOOLS)}")
    OUT.mkdir(exist_ok=True)
    img = load_image(sys.argv)
    is_sample = len(sys.argv) < 2
    print("\n--- Image ---")
    print(f"shape={img.shape}  dtype={img.dtype}  mean={img.mean():.1f}  "
          f"different colors: {len(np.unique(img.reshape(-1, 3), axis=0)):,}")

    # --- 1. Face detection ---
    print("\n--- Face detection ---")
    raw, clean = skin_masks(img)
    save("skin_mask_raw", raw)
    save("skin_mask_clean", clean)
    for name, m in (("raw", raw), ("clean", clean)):
        blobs = cv2.connectedComponents(m)[0] - 1
        print(f"Skin mask {name:<6} {int((m > 0).sum()):,} px ({100 * (m > 0).mean():.1f} %), {blobs} separate blobs")
    faces, candidates = find_faces(img)
    for box, reason, ratio, area in candidates:
        print(f"  candidate x,y,w,h={box}  area={area:,.0f}  height/width={ratio:.2f}  -> {reason}")
    save("candidates", draw_boxes(img, [(c[0], c[1]) for c in candidates]))
    detected = draw_boxes(img, [(f, f"Face {i}") for i, f in enumerate(faces, 1)])
    save("faces_detected", detected)
    print(f"Faces found: {len(faces)}")
    if is_sample:
        for i, truth in enumerate(TRUE_FACES, 1):
            best = max((iou(truth, f) for f in faces), default=0.0)
            print(f"  true face {i} {truth}: best overlap (IoU) = {best:.3f}")
    x0, y0 = eye_patch(img, faces)
    save_skin_zoom(img, raw, x0, y0, OUT / "pixel_zoom_skin.png")

    # --- 2. When does it fail? Blue light changes the color of the skin ---
    print("\n--- Limits: blue light ---")
    blue = np.clip(np.rint(img * np.array([1.25, 1.0, 0.75])), 0, 255).astype(np.uint8)
    fixed = gray_world(blue)
    panels = []
    for name, im in (("Normal light", img), ("Blue light", blue), ("Blue light, white balanced", fixed)):
        found = find_faces(im)[0]
        means = [round(float(v), 1) for v in im.reshape(-1, 3).mean(axis=0)]
        print(f"  {name:<28} mean B,G,R = {means}  faces found: {len(found)}")
        panels.append((f"{name}: {len(found)} found", draw_boxes(im, [(f, "Face") for f in found])))
    save_grid(panels, "The skin-color method depends on the light", OUT / "limits_light.png", 1, 3, (18, 4.6))

    # --- 3. Cartoon ---
    print("\n--- Cartoon ---")
    steps = cartoon_steps(img)
    save("cartoon_1_smooth", steps["smooth"])
    save("cartoon_2_colors", steps["flat"])
    save("cartoon_3_lines", steps["lines"])
    save("cartoon_4_final", steps["cartoon"])
    for name in ("smooth", "flat", "cartoon"):
        print(f"  {name:<8} different colors: {len(np.unique(steps[name].reshape(-1, 3), axis=0)):,}")
    print(f"  outline pixels: {100 * (steps['lines'] == 0).mean():.1f} %")
    some = steps["some"]
    cv_centers = cv2.kmeans(some, COLORS, start_labels(some, COLORS).reshape(-1, 1).copy(),
                            (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 300, 1e-4), 1,
                            cv2.KMEANS_USE_INITIAL_LABELS)[2]
    # The order of the colors may differ, so compare each one with its closest partner
    gaps = [float(np.abs(cv_centers - c).max(axis=1).min()) for c in steps["centers"]]
    print(f"  k-means from scratch: {steps['steps']} steps on {len(some):,} pixels; "
          f"biggest difference from cv2.kmeans = {max(gaps):.4f} gray levels")
    share = 100 * np.bincount(steps["labels"], minlength=COLORS) / len(steps["labels"])
    for c in np.argsort(-share):
        print(f"    color R,G,B = {np.rint(steps['centers'][c])[::-1].astype(int).tolist()}  {share[c]:.1f} %")
    save_palette(steps["centers"], share, OUT / "color_palette.png")
    save_cartoon_zoom(img, steps, x0, y0, OUT / "pixel_zoom_cartoon.png")

    # --- 4. Editor: every tool once ---
    print("\n--- Editor tools (each one on the original) ---")
    results = {name: tool(img, faces) for name, tool in TOOLS.items()}
    for name, im in results.items():
        print(f"  {name:<9} mean {img.mean():.1f} -> {im.mean():.1f}   std {img.std():.1f} -> {im.std():.1f}")
        if name != "cartoon":                                     # already saved above
            save(f"tool_{name}", im)
    if faces:
        x, y, w, h = faces[0]
        size = [len(np.unique(im[y:y + h, x:x + w].reshape(-1, 3), axis=0)) for im in (img, results["privacy"])]
        print(f"  privacy: face 1 ({w}x{h}) becomes {BLOCKS}x{round(BLOCKS * h / w)} squares; "
              f"different colors {size[0]:,} -> {size[1]}")

    # --- 5. Editor: a recipe, one edit after another ---
    print(f"\n--- Recipe: {' -> '.join(recipe)} ---")
    current, stages = img, [("Original", img)]
    for i, name in enumerate(recipe, 1):
        current = TOOLS[name](current, faces)
        stages.append((f"{i}) {name}", current))
        print(f"  after {name:<9} mean={current.mean():.1f}  std={current.std():.1f}  "
              f"mean B,G,R={[round(float(v), 1) for v in current.reshape(-1, 3).mean(axis=0)]}")
    save("edited", current)
    if is_sample:
        other = img
        for name in reversed(recipe):
            other = TOOLS[name](other, faces)
        diff = np.abs(other.astype(int) - current)
        print(f"  same edits in reverse order: mean difference {diff.mean():.2f}, max {diff.max()}")
    save_grid(stages, "Recipe: one edit after another", OUT / "recipe_steps.png",
              1, len(stages), (5 * len(stages), 3.9))

    # --- Summary ---
    save_grid([("Original", img), ("Skin mask", clean), ("Candidates", draw_boxes(img, [(c[0], c[1]) for c in candidates])),
               (f"Faces found: {len(faces)}", detected),
               ("Smoothed", steps["smooth"]), (f"{COLORS} colors (k-means)", steps["flat"]),
               ("Outlines", steps["lines"]), ("Cartoon", steps["cartoon"]),
               ("Privacy", results["privacy"]), ("Sketch", results["sketch"]),
               ("Negative", results["negative"]), ("Recipe: " + " + ".join(recipe), current)],
              "Day 15 - Capstone: Mini Photo Editor", OUT / "day15_summary.png", 3, 4, (19, 10.2))
    print(f"\nSaved all images to {OUT}")


if __name__ == "__main__":
    main()
