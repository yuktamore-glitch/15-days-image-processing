"""
Day 07 - Sharpening & Convolution
=================================
Goal: understand convolution, the one operation behind blurring, sharpening,
edge detection and embossing, by writing it yourself, then use it to sharpen
a blurry image.

What this script does:
  1. Loads an image (your own, or a generated scene: a sharp "ground truth" with
     shapes, text and fine stripes, plus a BLURRY copy of it that we try to fix)
  2. Writes a 2D convolution from scratch with NumPy and checks it against
     cv2.filter2D (they match to the last decimal)
  3. Shows the classic catch: cv2.filter2D does CORRELATION (kernel not flipped),
     true convolution flips the kernel. Same thing for symmetric kernels only.
  4. Applies 7 custom 3x3 kernels: identity, box blur, sharpen, strong sharpen,
     Laplacian, Sobel-x and emboss
  5. Sharpens with "unsharp masking" (image + amount * (image - blurred image))
     at three strengths, and scores everything against the sharp original
  6. Saves micro-detail images: one output pixel computed step by step,
     8x8 patches before/after sharpening, an impulse test and an edge profile

Usage:
  python Day07_Sharpening_Convolution/main.py                  # generated sample image
  python Day07_Sharpening_Convolution/main.py path/to/img.jpg  # your own image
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

BLUR_SIGMA = 2.0            # how blurry the generated input is
UNSHARP_SIGMA = 2.0         # blur used inside unsharp masking
UNSHARP_AMOUNTS = [0.5, 1.5, 3.0]
PATCH = 8                   # patch size for pixel zooms
EDGE_X, EDGE_ROW = 380, 200 # left edge of the dark rectangle (sample image)

# --- The kernels (all 3x3) ---------------------------------------------------
# Each output pixel = sum of (kernel value * pixel under it) over the 3x3 window.
KERNELS = {
    "identity": np.array([[0, 0, 0],
                          [0, 1, 0],
                          [0, 0, 0]], np.float32),
    "box_blur": np.ones((3, 3), np.float32) / 9,
    "sharpen": np.array([[0, -1, 0],
                         [-1, 5, -1],
                         [0, -1, 0]], np.float32),
    "sharpen_strong": np.array([[-1, -1, -1],
                                [-1, 9, -1],
                                [-1, -1, -1]], np.float32),
    "laplacian": np.array([[0, 1, 0],
                           [1, -4, 1],
                           [0, 1, 0]], np.float32),
    "sobel_x": np.array([[-1, 0, 1],
                         [-2, 0, 2],
                         [-1, 0, 1]], np.float32),
    "emboss": np.array([[-2, -1, 0],
                        [-1, 1, 1],
                        [0, 1, 2]], np.float32),
}
# Kernels that sum to 0 give "edge" images with negative values: we show |value|,
# multiplied by this factor so the faint edges of a blurry image are visible.
EDGE_DISPLAY_GAIN = {"laplacian": 6, "sobel_x": 2}


def make_sharp_image(width: int = 640, height: int = 480) -> np.ndarray:
    """A crisp grayscale scene: gradient, circle, rectangle, fine stripes, text."""
    x = np.linspace(0, 1, width, dtype=np.float32)
    img = np.round(np.tile(90 + 70 * x, (height, 1))).astype(np.uint8)   # 90 -> 160
    cv2.circle(img, (160, 170), 90, 230, -1)                              # bright circle
    cv2.rectangle(img, (EDGE_X, 110), (560, 300), 40, -1)                 # dark rectangle
    for sx in range(400, 560, 8):                                         # stripes: 4 on, 4 off
        img[340:450, sx:sx + 4] = 235
    cv2.putText(img, "Day 07", (40, 430), cv2.FONT_HERSHEY_SIMPLEX, 1.8, 245, 4)
    return img


def load_image(argv: list[str]) -> tuple[np.ndarray, np.ndarray | None]:
    """Return (image to sharpen, sharp ground truth or None)."""
    if len(argv) > 1:
        img = cv2.imread(argv[1], cv2.IMREAD_GRAYSCALE)
        if img is None:
            sys.exit(f"Could not read image: {argv[1]}")
        return img, None
    sharp = make_sharp_image()
    blurry = cv2.GaussianBlur(sharp, (0, 0), BLUR_SIGMA)   # simulate an out-of-focus photo
    cv2.imwrite(str(HERE / "sample.png"), blurry)
    return blurry, sharp


# --- Convolution from scratch ------------------------------------------------
def conv2d_numpy(img: np.ndarray, kernel: np.ndarray, flip: bool = True) -> np.ndarray:
    """2D convolution with NumPy. Returns float32 (no clipping, negatives kept).

    flip=True  -> true convolution (kernel rotated 180 degrees first)
    flip=False -> correlation (what cv2.filter2D actually computes)
    Borders: mirror the image without repeating the edge pixel ('reflect' in
    NumPy == cv2.BORDER_REFLECT_101, OpenCV's default).
    """
    k = kernel[::-1, ::-1] if flip else kernel
    kh, kw = k.shape
    ph, pw = kh // 2, kw // 2
    padded = np.pad(img.astype(np.float32), ((ph, ph), (pw, pw)), mode="reflect")
    h, w = img.shape
    out = np.zeros((h, w), np.float32)
    # Instead of looping over every pixel (slow), loop over the 9 kernel cells:
    # shift the whole image under each cell, multiply by its weight, add it up.
    for dy in range(kh):
        for dx in range(kw):
            out += k[dy, dx] * padded[dy:dy + h, dx:dx + w]
    return out


def to_uint8(f: np.ndarray) -> np.ndarray:
    """Round and clip a float result to the 0-255 image range."""
    return np.clip(np.rint(f), 0, 255).astype(np.uint8)


def display_version(name: str, f: np.ndarray) -> np.ndarray:
    """How to turn a float kernel result into a viewable uint8 image."""
    if name in EDGE_DISPLAY_GAIN:
        return to_uint8(np.abs(f) * EDGE_DISPLAY_GAIN[name])
    return to_uint8(f)


def unsharp_mask(img: np.ndarray, amount: float, sigma: float) -> tuple[np.ndarray, np.ndarray]:
    """sharp = img + amount * (img - blur). Returns (float result, detail layer)."""
    f = img.astype(np.float32)
    blur = cv2.GaussianBlur(f, (0, 0), sigma)
    detail = f - blur                      # the "edges only" layer
    return f + amount * detail, detail


def psnr(ref: np.ndarray, test: np.ndarray) -> float:
    return cv2.PSNR(ref, test)


def lap_var(img: np.ndarray) -> float:
    """Sharpness score: variance of the Laplacian (more edges = higher)."""
    return float(cv2.Laplacian(img, cv2.CV_64F).var())


# --- Plot helpers ------------------------------------------------------------
def draw_values(ax, arr: np.ndarray, fmt: str = "{:d}", fontsize: float = 9,
                vmin: float = 0, vmax: float = 255, cmap: str = "gray") -> None:
    ax.imshow(arr, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
    mid = (vmin + vmax) / 2
    for (yy, xx), v in np.ndenumerate(arr):
        txt = fmt.format(int(v) if fmt == "{:d}" else v)
        # On the gray colormap pick black/white by brightness; on color maps
        # (kernels, products) the cells are pale, so black is always readable.
        color = ("black" if v > mid else "white") if cmap == "gray" else "black"
        ax.text(xx, yy, txt, ha="center", va="center", fontsize=fontsize, color=color)
    ax.set_xticks(range(arr.shape[1]))
    ax.set_yticks(range(arr.shape[0]))


def full_with_box(ax, img: np.ndarray, x0: int, y0: int, size: int, title: str) -> None:
    ax.imshow(img, cmap="gray", vmin=0, vmax=255)
    ax.add_patch(Rectangle((x0 - 2, y0 - 2), size + 3, size + 3, fill=False, ec="red", lw=2))
    ax.set_title(title, fontsize=10)
    ax.axis("off")


def save_kernel_gallery(path: Path) -> None:
    fig, axes = plt.subplots(1, len(KERNELS), figsize=(20, 3.6))
    for ax, (name, k) in zip(axes, KERNELS.items()):
        lim = max(abs(k.min()), abs(k.max()))
        ax.imshow(k, cmap="coolwarm", vmin=-lim, vmax=lim, interpolation="nearest")
        for (yy, xx), v in np.ndenumerate(k):
            txt = f"{v:.2f}" if name == "box_blur" else f"{int(v)}"
            ax.text(xx, yy, txt, ha="center", va="center", fontsize=13)
        ax.set_title(f"{name}\nsum = {k.sum():g}", fontsize=11)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("The 7 kernels (blue = negative weight, red = positive). "
                 "Sum 1 keeps brightness, sum 0 keeps only edges", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(path, dpi=100)
    plt.close(fig)


def save_worked_example(img: np.ndarray, kernel: np.ndarray, x0: int, y0: int,
                        py: int, px: int, path: Path) -> dict:
    """Micro detail: compute ONE output pixel by hand and show every number."""
    patch = img[y0:y0 + PATCH, x0:x0 + PATCH]
    out_patch = to_uint8(conv2d_numpy(img, kernel))[y0:y0 + PATCH, x0:x0 + PATCH]
    gy, gx = y0 + py, x0 + px                      # pixel position in the full image
    nb = img[gy - 1:gy + 2, gx - 1:gx + 2].astype(np.int32)
    prod = nb * kernel[::-1, ::-1].astype(np.int32)  # symmetric kernel: flip changes nothing
    total = int(prod.sum())

    fig = plt.figure(figsize=(17, 10.5))
    gs = fig.add_gridspec(2, 3)
    ax = fig.add_subplot(gs[0, 0])
    full_with_box(ax, img, x0, y0, PATCH, f"Blurry input - red box = {PATCH}x{PATCH} patch at "
                                         f"(x={x0}, y={y0})")
    ax = fig.add_subplot(gs[0, 1])
    draw_values(ax, patch)
    ax.add_patch(Rectangle((px - 1.5, py - 1.5), 3, 3, fill=False, ec="red", lw=3))
    ax.set_title("Input patch (yellow box = pixel being computed,\nred box = its 3x3 neighbourhood)",
                 fontsize=10)
    ax.add_patch(Rectangle((px - 0.5, py - 0.5), 1, 1, fill=False, ec="yellow", lw=2.5))
    ax = fig.add_subplot(gs[0, 2])
    draw_values(ax, out_patch)
    ax.add_patch(Rectangle((px - 0.5, py - 0.5), 1, 1, fill=False, ec="yellow", lw=2.5))
    ax.set_title("Output patch after the sharpen kernel\n(the edge got steeper: darks darker, "
                 "brights brighter)", fontsize=10)

    ax = fig.add_subplot(gs[1, 0])
    draw_values(ax, nb, fontsize=14)
    ax.set_title("Step 1: the 3x3 neighbourhood", fontsize=11)
    ax = fig.add_subplot(gs[1, 1])
    draw_values(ax, kernel.astype(np.int32), fontsize=14, vmin=-5, vmax=5, cmap="coolwarm")
    ax.set_title("Step 2: the sharpen kernel (weights)", fontsize=11)
    ax = fig.add_subplot(gs[1, 2])
    lim = max(1, np.abs(prod).max())
    draw_values(ax, prod, fontsize=14, vmin=-lim, vmax=lim, cmap="coolwarm")
    ax.set_title(f"Step 3: multiply cell by cell, then add up\nsum = {total} "
                 f"-> clipped to {int(np.clip(total, 0, 255))}", fontsize=11)
    fig.suptitle("Micro detail: one output pixel of a convolution, computed by hand", fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=100)
    plt.close(fig)
    return {"pos": (gx, gy), "nb": nb, "prod": prod, "sum": total, "center": int(nb[1, 1])}


def save_impulse_test(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Correlation vs convolution on a single bright pixel ('impulse')."""
    impulse = np.zeros((7, 7), np.float32)
    impulse[3, 3] = 1
    k = np.arange(1, 10, dtype=np.float32).reshape(3, 3)   # asymmetric: 1..9
    corr = cv2.filter2D(impulse, -1, k)                     # what OpenCV does
    conv = conv2d_numpy(impulse, k, flip=True)              # true convolution

    fig, axes = plt.subplots(1, 4, figsize=(18, 5.6))
    draw_values(axes[0], impulse, vmin=0, vmax=1, fontsize=11)
    axes[0].set_title("Input: one pixel = 1, rest = 0")
    draw_values(axes[1], k, vmin=0, vmax=9, fontsize=14)
    axes[1].set_title("Asymmetric kernel 1..9")
    draw_values(axes[2], corr, vmin=0, vmax=9, fontsize=11)
    axes[2].set_title("cv2.filter2D = correlation\n(kernel comes out upside-down)")
    draw_values(axes[3], conv, vmin=0, vmax=9, fontsize=11)
    axes[3].set_title("True convolution (my NumPy)\n(kernel comes out as written)")
    fig.suptitle("Micro detail: correlation vs convolution (only different when the kernel "
                 "is not symmetric)", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(path, dpi=100)
    plt.close(fig)
    return corr, conv


def save_patch_zoom(panels: list[tuple[str, np.ndarray]], x0: int, y0: int, path: Path) -> None:
    """Same 8x8 patch in several images, every value written on it."""
    ncols = 3
    nrows = int(np.ceil((len(panels) + 1) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(19, 6.3 * nrows))
    axes = axes.ravel()
    for ax in axes[len(panels) + 1:]:
        ax.axis("off")
    full_with_box(axes[0], panels[0][1], x0, y0, PATCH,
                  f"Red box = {PATCH}x{PATCH} patch at (x={x0}, y={y0})")
    for ax, (title, im) in zip(axes[1:], panels):
        draw_values(ax, im[y0:y0 + PATCH, x0:x0 + PATCH])
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("x (column)")
        ax.set_ylabel("y (row)")
    fig.suptitle("Micro detail: the same pixels before and after sharpening", fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=100)
    plt.close(fig)


def save_edge_profile(lines: list[tuple[str, np.ndarray, str]], y: int, x_from: int, x_to: int,
                      path: Path) -> None:
    fig, ax = plt.subplots(figsize=(11, 5))
    xs = np.arange(x_from, x_to)
    for name, row, style in lines:
        ax.plot(xs, row[x_from:x_to], style, label=name, linewidth=1.6)
    ax.axhline(0, color="gray", lw=0.8)
    ax.axhline(255, color="gray", lw=0.8)
    ax.set_ylim(-80, 300)
    ax.text(x_from + 1, 262, "255 = max (clipped above)", fontsize=8, color="gray")
    ax.text(x_from + 1, -18, "0 = min (clipped below)", fontsize=8, color="gray")
    ax.set_xlabel("x (column)")
    ax.set_ylabel("value (before clipping)")
    ax.set_title(f"Row y={y} across the left edge of the dark rectangle")
    ax.legend(fontsize=9, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def save_scores(names: list[str], psnrs: list[float] | None, sharpness: list[float],
                path: Path) -> None:
    n = 2 if psnrs is not None else 1
    fig, axes = plt.subplots(1, n, figsize=(7 * n, 4.8))
    axes = np.atleast_1d(axes)
    ax = axes[0]
    bars = ax.barh(names, sharpness, color="tab:orange")
    ax.bar_label(bars, fmt="%.0f", padding=3, fontsize=9)
    ax.set_title("Sharpness = variance of Laplacian (higher = more edge energy)")
    ax.invert_yaxis()
    ax.set_xlim(0, max(sharpness) * 1.2)
    if psnrs is not None:
        ax = axes[1]
        bars = ax.barh(names, psnrs, color="tab:blue")
        ax.bar_label(bars, fmt="%.2f dB", padding=3, fontsize=9)
        ax.set_title("PSNR vs the sharp original (higher = closer)")
        ax.invert_yaxis()
        ax.set_xlim(min(psnrs) - 3, max(psnrs) + 2.5)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    img, sharp = load_image(sys.argv)
    h, w = img.shape
    print("\n--- Input ---")
    print(f"image shape={img.shape} dtype={img.dtype} mean={img.mean():.1f}")
    if sharp is not None:
        cv2.imwrite(str(OUT / "original_sharp.png"), sharp)
        cv2.imwrite(str(OUT / "blurry_input.png"), img)
        print(f"sharp original vs blurry input (Gaussian sigma={BLUR_SIGMA}): "
              f"PSNR = {psnr(sharp, img):.2f} dB")

    # Patch position: on the rectangle's left edge (sample) or the image center
    if sharp is not None:
        x0, y0 = EDGE_X - PATCH // 2, EDGE_ROW - PATCH // 2
    else:
        x0, y0 = w // 2 - PATCH // 2, h // 2 - PATCH // 2

    # --- 1. My convolution vs OpenCV -----------------------------------------
    print("\n--- My NumPy convolution vs cv2.filter2D ---")
    for name, k in KERNELS.items():
        mine_corr = conv2d_numpy(img, k, flip=False)
        cv_f = cv2.filter2D(img.astype(np.float32), -1, k)       # float in -> float out
        cv_u8 = cv2.filter2D(img, -1, k)                         # uint8 in -> clipped uint8
        diff_f = float(np.abs(mine_corr - cv_f).max())
        diff_u8 = int(np.count_nonzero(to_uint8(mine_corr) != cv_u8))
        print(f"{name:<15} max |float diff| = {diff_f:.6f}   uint8 pixels different = {diff_u8}")

    # Correlation vs convolution on a real image with an asymmetric kernel
    sob = KERNELS["sobel_x"]
    c1 = cv2.filter2D(img.astype(np.float32), -1, sob)
    c2 = conv2d_numpy(img, sob, flip=True)
    print(f"sobel_x: filter2D (correlation) == -1 * true convolution ? "
          f"{np.allclose(c1, -c2, atol=1e-3)}   (flipping Sobel-x just flips its sign)")

    # --- 2. Apply every kernel ------------------------------------------------
    print("\n--- Kernel results (float before clipping -> saved image) ---")
    results_f, results = {}, {}
    for name, k in KERNELS.items():
        f = conv2d_numpy(img, k)
        results_f[name] = f
        results[name] = display_version(name, f)
        below, above = int((f < 0).sum()), int((f > 255).sum())
        print(f"{name:<15} sum={k.sum():>5.2f}  float range [{f.min():7.1f}, {f.max():6.1f}]  "
              f"clipped <0: {below:>6}  >255: {above:>6}  saved mean={results[name].mean():6.1f}")
        cv2.imwrite(str(OUT / f"k_{name}.png"), results[name])
    print(f"identity == input ? {np.array_equal(results['identity'], img)}")

    # --- 3. Unsharp masking ---------------------------------------------------
    print("\n--- Unsharp masking: sharp = img + amount * (img - GaussianBlur(img)) ---")
    unsharp_f, unsharp = {}, {}
    for a in UNSHARP_AMOUNTS:
        f, detail = unsharp_mask(img, a, UNSHARP_SIGMA)
        unsharp_f[a] = f
        unsharp[a] = to_uint8(f)
        # Same thing in one OpenCV line: addWeighted(img, 1+a, blur, -a, 0)
        img_f = img.astype(np.float32)
        blur_f = cv2.GaussianBlur(img_f, (0, 0), UNSHARP_SIGMA)
        cv_ver = cv2.addWeighted(img_f, 1 + a, blur_f, -a, 0)
        max_diff = float(np.abs(cv_ver - f).max())
        print(f"amount={a:<4} range [{f.min():7.1f}, {f.max():6.1f}]  clipped: "
              f"{int((f < 0).sum() + (f > 255).sum()):>6} px   "
              f"max |diff| vs cv2.addWeighted = {max_diff:.6f}")
        cv2.imwrite(str(OUT / f"unsharp_amount_{a}.png"), unsharp[a])
    detail_view = to_uint8(128 + 3 * detail)            # detail layer, 128 = "no change"
    cv2.imwrite(str(OUT / "unsharp_detail_layer.png"), detail_view)
    print(f"detail layer range [{detail.min():.1f}, {detail.max():.1f}] "
          f"(shown as 128 + 3*detail)")

    # --- 4. Scores -------------------------------------------------------------
    names = ["blurry input", "sharpen", "sharpen_strong"] + [f"unsharp {a}" for a in UNSHARP_AMOUNTS]
    imgs = [img, results["sharpen"], results["sharpen_strong"]] + [unsharp[a] for a in UNSHARP_AMOUNTS]
    if sharp is not None:
        names.append("sharp original")
        imgs.append(sharp)
    sharpness = [lap_var(im) for im in imgs]
    psnrs = None
    print("\n--- Scores ---")
    if sharp is not None:
        psnrs = [psnr(sharp, im) for im in imgs]
        for n, s, p in zip(names, sharpness, psnrs):
            p_txt = "  (same image)" if n == "sharp original" else f"{p:6.2f} dB"
            print(f"{n:<16} sharpness={s:8.1f}   PSNR vs sharp original={p_txt}")
        # PSNR of the original vs itself is infinite: drop it from the PSNR chart
        save_scores(names[:-1], psnrs[:-1], sharpness[:-1], OUT / "scores.png")
    else:
        for n, s in zip(names, sharpness):
            print(f"{n:<16} sharpness={s:8.1f}")
        save_scores(names, None, sharpness, OUT / "scores.png")

    # --- 5. Micro details -----------------------------------------------------
    kernel_path = OUT / "kernels.png"
    save_kernel_gallery(kernel_path)

    ex = save_worked_example(img, KERNELS["sharpen"], x0, y0, 3, 4, OUT / "conv_worked_example.png")
    print("\n--- Worked example (sharpen kernel) ---")
    print(f"pixel (x={ex['pos'][0]}, y={ex['pos'][1]}) neighbourhood:\n{ex['nb']}")
    print(f"products with kernel:\n{ex['prod']}")
    print(f"sum = {ex['sum']}  (input pixel was {ex['center']})")

    corr, conv = save_impulse_test(OUT / "impulse_correlation_vs_convolution.png")
    print(f"\nimpulse test: correlation top row = {corr[2, 2:5].astype(int).tolist()}, "
          f"convolution top row = {conv[2, 2:5].astype(int).tolist()}")

    zoom_panels = [("Blurry input", img), ("Sharpen kernel (5 center)", results["sharpen"]),
                   (f"Unsharp mask, amount {UNSHARP_AMOUNTS[1]}", unsharp[UNSHARP_AMOUNTS[1]])]
    if sharp is not None:
        zoom_panels.append(("Sharp original (ground truth)", sharp))
    save_patch_zoom(zoom_panels, x0, y0, OUT / "pixel_zoom_sharpen.png")
    print(f"\npatch row y={EDGE_ROW if sharp is not None else y0 + 4}:")
    ry = y0 + 4
    for title, im in zoom_panels:
        print(f"  {title:<32} {im[ry, x0:x0 + PATCH].tolist()}")

    ey = EDGE_ROW if sharp is not None else h // 2
    ex0 = max(0, x0 - 26)
    lines = []
    if sharp is not None:
        lines.append(("sharp original", sharp[ey].astype(np.float32), "k--"))
    lines += [("blurry input", img[ey].astype(np.float32), "tab:gray"),
              ("sharpen kernel", results_f["sharpen"][ey], "tab:blue"),
              (f"unsharp {UNSHARP_AMOUNTS[1]}", unsharp_f[UNSHARP_AMOUNTS[1]][ey], "tab:green"),
              (f"unsharp {UNSHARP_AMOUNTS[2]}", unsharp_f[UNSHARP_AMOUNTS[2]][ey], "tab:red")]
    save_edge_profile(lines, ey, ex0, min(w, ex0 + 60), OUT / "edge_profile.png")
    for name, row, _ in lines:
        seg = row[x0 - 6:x0 + PATCH + 6]
        print(f"edge profile {name:<16} min={seg.min():7.1f}  max={seg.max():6.1f}")

    # --- 6. Summary grid ------------------------------------------------------
    panels = []
    if sharp is not None:
        panels.append(("Sharp original", sharp))
    panels += [("Blurry input", img)]
    panels += [(n.replace("_", " ").title() + (f" (|x|*{EDGE_DISPLAY_GAIN[n]})"
                                                 if n in EDGE_DISPLAY_GAIN else ""), results[n])
               for n in ["box_blur", "sharpen", "sharpen_strong", "laplacian", "sobel_x", "emboss"]]
    panels += [("Unsharp detail layer", detail_view)]
    panels += [(f"Unsharp amount {a}", unsharp[a]) for a in UNSHARP_AMOUNTS]
    fig, axes = plt.subplots(3, 4, figsize=(17, 10.5))
    for ax in axes.flat:
        ax.axis("off")
    for ax, (title, im) in zip(axes.flat, panels):
        ax.imshow(im, cmap="gray", vmin=0, vmax=255)
        ax.set_title(title, fontsize=11)
    fig.suptitle("Day 07 - Sharpening & Convolution", fontsize=16)
    fig.tight_layout()
    fig.savefig(OUT / "day07_summary.png", dpi=100)
    plt.close(fig)

    n_files = len(list(OUT.glob("*.png")))
    print(f"\nSaved {n_files} images to {OUT}")


if __name__ == "__main__":
    main()
