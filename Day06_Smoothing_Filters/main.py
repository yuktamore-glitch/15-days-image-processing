"""
Day 06 - Smoothing Filters
==========================
Goal: remove noise from an image by replacing every pixel with a (weighted) average
or the median of its neighbours, and learn which filter fits which kind of noise.

What this script does:
  1. Loads an image (your own, or a generated grayscale scene with shapes, text and
     some 1-pixel-thin lines). This CLEAN image is our "ground truth".
  2. Adds two kinds of noise to it:
       - Gaussian noise  (every pixel moves a little, sigma = 20)
       - Salt & pepper   (4 % of pixels become pure black 0 or pure white 255)
  3. Cleans both noisy images with 4 filters:
       mean (box) blur, Gaussian blur, median blur and bilateral filter
  4. Scores every result with PSNR (higher = closer to the clean image)
  5. Re-builds the mean filter, the median filter, the Gaussian kernel and one
     bilateral pixel from scratch with NumPy, and compares them to OpenCV
  6. Saves micro-detail images: the kernels with their numbers, 8x8 patches before
     and after filtering, and the bilateral weights around an edge pixel
  7. Plots one image row across an edge to show which filters keep edges sharp

Usage:
  python Day06_Smoothing_Filters/main.py                  # uses a generated sample image
  python Day06_Smoothing_Filters/main.py path/to/img.jpg  # uses your own image
"""

import sys
from pathlib import Path

import cv2
import numpy as np
import matplotlib

matplotlib.use("Agg")  # save figures to files; no window needed
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from numpy.lib.stride_tricks import sliding_window_view

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"

GAUSS_SIGMA_NOISE = 20      # strength of the Gaussian noise
SP_AMOUNT = 0.04            # fraction of pixels hit by salt & pepper noise
K = 5                       # kernel size for mean / Gaussian / median
GAUSS_SIGMA = 1.2           # sigma of the Gaussian blur kernel
BI_D, BI_SIGMA_COLOR, BI_SIGMA_SPACE = 7, 40, 3   # bilateral filter settings

# Where the micro-detail patches go (on the left edge of the dark rectangle)
EDGE_ROW = 205              # image row used for the edge profile plot
EDGE_X = 380                # x where the dark rectangle starts
PATCH = 8                   # patch size for the pixel zooms


def make_sample_image(width: int = 640, height: int = 480) -> np.ndarray:
    """A clean grayscale scene: smooth background, shapes, text and thin lines."""
    x = np.linspace(0, 1, width, dtype=np.float32)
    bg = 100 + 70 * x                                       # gradient 100 -> 170
    img = np.tile(bg, (height, 1))
    img = np.round(img).astype(np.uint8)

    cv2.circle(img, (170, 170), 90, 235, -1)                          # bright circle
    cv2.rectangle(img, (EDGE_X, 110), (560, 300), 40, -1)             # dark rectangle
    tri = np.array([[60, 450], [180, 300], [300, 450]], np.int32)
    cv2.fillPoly(img, [tri], 215)                                     # light triangle
    for i in range(4):                                                # 1-px thin lines
        cv2.line(img, (330 + 4 * i, 110), (330 + 4 * i, 300), 250, 1)
    cv2.putText(img, "Day 06", (340, 410), cv2.FONT_HERSHEY_SIMPLEX, 1.6, 250, 3)
    return img


def load_image(argv: list[str]) -> tuple[np.ndarray, bool]:
    """Return (clean grayscale image, is_generated_sample)."""
    if len(argv) > 1:
        img = cv2.imread(argv[1], cv2.IMREAD_GRAYSCALE)
        if img is None:
            sys.exit(f"Could not read image: {argv[1]}")
        return img, False
    sample = make_sample_image()
    cv2.imwrite(str(HERE / "sample.png"), sample)
    return sample, True


def add_gaussian_noise(img: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    noise = rng.normal(0, sigma, img.shape)
    return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def add_salt_pepper(img: np.ndarray, amount: float, rng: np.random.Generator) -> np.ndarray:
    out = img.copy()
    r = rng.random(img.shape)
    out[r < amount / 2] = 0                           # pepper
    out[(r >= amount / 2) & (r < amount)] = 255       # salt
    return out


# ---------------------------------------------------------------- from scratch ---
def mean_filter_numpy(img: np.ndarray, k: int) -> np.ndarray:
    """Box blur: every output pixel = average of the k x k window around it."""
    pad = k // 2
    padded = np.pad(img.astype(np.float64), pad, mode="reflect")   # = BORDER_REFLECT_101
    windows = sliding_window_view(padded, (k, k))                  # (H, W, k, k)
    return np.round(windows.mean(axis=(2, 3))).astype(np.uint8)


def median_filter_numpy(img: np.ndarray, k: int) -> np.ndarray:
    """Median blur: every output pixel = middle value of the sorted k x k window."""
    pad = k // 2
    padded = np.pad(img, pad, mode="edge")                         # = BORDER_REPLICATE
    windows = sliding_window_view(padded, (k, k))
    return np.median(windows, axis=(2, 3)).astype(np.uint8)


def gaussian_kernel_numpy(k: int, sigma: float) -> np.ndarray:
    """1D Gaussian: g(i) = exp(-(i - center)^2 / (2 sigma^2)), then divide by the sum."""
    i = np.arange(k) - (k - 1) / 2
    g = np.exp(-(i ** 2) / (2 * sigma ** 2))
    return g / g.sum()


def bilateral_pixel_numpy(img: np.ndarray, y: int, x: int, d: int, s_color: float,
                          s_space: float) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Bilateral output of ONE pixel, plus its spatial, range and combined weights.

    weight = exp(-dist^2 / (2 s_space^2))  *  exp(-(I_neighbour - I_center)^2 / (2 s_color^2))
    OpenCV only uses neighbours inside a circle of radius d // 2.
    """
    r = d // 2
    win = img[y - r:y + r + 1, x - r:x + r + 1].astype(np.float64)
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    dist2 = xx ** 2 + yy ** 2
    w_space = np.exp(-dist2 / (2 * s_space ** 2)) * (dist2 <= r * r)
    w_range = np.exp(-((win - win[r, r]) ** 2) / (2 * s_color ** 2))
    w = w_space * w_range
    return float((w * win).sum() / w.sum()), w_space, w_range, w / w.sum()


# ------------------------------------------------------------------- helpers ---
def psnr(clean: np.ndarray, test: np.ndarray) -> float:
    return cv2.PSNR(clean, test)


def draw_values(ax, patch: np.ndarray, fmt: str = "{:d}", fontsize: float = 9,
                vmin: float = 0, vmax: float = 255, cmap: str = "gray") -> None:
    """Show a small array zoomed in, with its number written on every pixel."""
    ax.imshow(patch, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
    mid = (vmin + vmax) / 2
    for (yy, xx), v in np.ndenumerate(patch):
        txt = fmt.format(int(v)) if fmt == "{:d}" else fmt.format(v)
        ax.text(xx, yy, txt, ha="center", va="center", fontsize=fontsize,
                color="black" if v > mid else "white")
    ax.set_xticks(range(patch.shape[1]))
    ax.set_yticks(range(patch.shape[0]))


def full_with_box(ax, img: np.ndarray, x0: int, y0: int, size: int, title: str) -> None:
    rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    cv2.rectangle(rgb, (x0 - 3, y0 - 3), (x0 + size + 2, y0 + size + 2), (255, 0, 0), 2)
    ax.imshow(rgb)
    ax.set_title(title, fontsize=11)
    ax.axis("off")


def save_kernels(path: Path) -> None:
    """Micro detail: the actual numbers inside a 5x5 mean and a 5x5 Gaussian kernel."""
    box = np.full((K, K), 1 / (K * K))
    g = gaussian_kernel_numpy(K, GAUSS_SIGMA)
    gauss = np.outer(g, g)
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.6), gridspec_kw={"width_ratios": [1, 1, 1.2]})
    vmax = gauss.max()
    draw_values(axes[0], box, fmt="{:.3f}", fontsize=10, vmin=0, vmax=vmax, cmap="viridis")
    axes[0].set_title(f"Mean (box) kernel {K}x{K}\nevery weight = 1/{K*K} = {1/(K*K):.3f}")
    draw_values(axes[1], gauss, fmt="{:.3f}", fontsize=10, vmin=0, vmax=vmax, cmap="viridis")
    axes[1].set_title(f"Gaussian kernel {K}x{K}, sigma = {GAUSS_SIGMA}\n"
                      f"center = {gauss[K//2, K//2]:.3f}, corner = {gauss[0, 0]:.3f}")
    xs = np.arange(K) - K // 2
    axes[2].bar(xs - 0.18, box[K // 2], width=0.36, label="mean (middle row)")
    axes[2].bar(xs + 0.18, gauss[K // 2], width=0.36, label="Gaussian (middle row)")
    axes[2].set_xticks(xs)
    axes[2].set_xlabel("offset from the center pixel")
    axes[2].set_ylabel("weight")
    axes[2].set_title("Middle row: mean = flat, Gaussian = bell shape")
    axes[2].legend()
    for ax, ttl in zip(axes[:2], ["both sum to 1.000", "both sum to 1.000"]):
        ax.set_xlabel(f"x offset ({ttl})")
        ax.set_ylabel("y offset")
    fig.suptitle("Micro detail: a kernel is a small grid of weights", fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=110)
    plt.close(fig)


def save_patch_zoom(noisy: np.ndarray, filtered: list[tuple[str, np.ndarray]],
                    x0: int, y0: int, hl: tuple[int, int], title: str, note: str,
                    path: Path) -> None:
    """Micro detail: an 8x8 noisy patch next to the same patch after each filter.

    hl = (row, col) inside the patch whose 3x3 window is outlined in yellow.
    """
    n = 2 + len(filtered)
    fig, axes = plt.subplots(1, n, figsize=(5.2 * n, 7.0))
    full_with_box(axes[0], noisy, x0, y0, PATCH, f"Noisy image - red box = {PATCH}x{PATCH} "
                  f"patch\nat (x={x0}, y={y0})")
    patches = [("Noisy patch", noisy)] + filtered
    for ax, (name, im) in zip(axes[1:], patches):
        p = im[y0:y0 + PATCH, x0:x0 + PATCH]
        draw_values(ax, p, fontsize=9)
        ax.set_title(f"{name}\npatch mean {p.mean():.1f}, std {p.std():.1f}", fontsize=11)
        ax.set_xlabel("x (column)")
        ax.set_ylabel("y (row)")
    r, c = hl
    axes[1].add_patch(Rectangle((c - 1.5, r - 1.5), 3, 3, fill=False, ec="yellow", lw=2.5))
    for ax in axes[2:]:
        ax.add_patch(Rectangle((c - 0.5, r - 0.5), 1, 1, fill=False, ec="yellow", lw=2.5))
    fig.suptitle(title, fontsize=15)
    fig.text(0.5, 0.025, note, ha="center", fontsize=11, family="monospace")
    fig.tight_layout(rect=(0, 0.06, 1, 0.93))
    fig.savefig(path, dpi=110)
    plt.close(fig)


def save_bilateral_weights(noisy: np.ndarray, y: int, x: int, path: Path) -> dict:
    """Micro detail: why the bilateral filter does not blur across an edge."""
    value, w_s, w_r, w = bilateral_pixel_numpy(noisy, y, x, BI_D, BI_SIGMA_COLOR, BI_SIGMA_SPACE)
    r = BI_D // 2
    win = noisy[y - r:y + r + 1, x - r:x + r + 1]
    fig, axes = plt.subplots(1, 4, figsize=(22, 6.8))
    draw_values(axes[0], win, fontsize=10)
    axes[0].add_patch(Rectangle((r - 0.5, r - 0.5), 1, 1, fill=False, ec="red", lw=2.5))
    axes[0].set_title(f"Noisy {BI_D}x{BI_D} window around (x={x}, y={y})\n"
                      f"center = {int(win[r, r])} (red); right side = dark rectangle")
    draw_values(axes[1], w_s, fmt="{:.2f}", fontsize=10, vmin=0, vmax=1, cmap="viridis")
    axes[1].set_title(f"Spatial weight (sigmaSpace={BI_SIGMA_SPACE})\n"
                      "near = 1, far = small, corners outside circle = 0")
    draw_values(axes[2], w_r, fmt="{:.2f}", fontsize=10, vmin=0, vmax=1, cmap="viridis")
    axes[2].set_title(f"Range weight (sigmaColor={BI_SIGMA_COLOR})\n"
                      "similar value = ~1, very different = ~0")
    draw_values(axes[3], w * 100, fmt="{:.1f}", fontsize=10, vmin=0, vmax=(w * 100).max(),
                cmap="viridis")
    axes[3].set_title("Final weight in % (spatial x range, sums to 100)\n"
                      f"weights on the dark side: {w[:, r + 1:].sum() * 100:.1f} % in total")
    for ax in axes:
        ax.set_xticks(range(BI_D))
        ax.set_xticklabels(range(-r, r + 1))
        ax.set_yticks(range(BI_D))
        ax.set_yticklabels(range(-r, r + 1))
        ax.set_xlabel("x offset from center")
        ax.set_ylabel("y offset")
    fig.suptitle(f"Micro detail: bilateral filter = Gaussian blur that ignores very different "
                 f"pixels  ->  output {value:.2f}", fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return {"value": value, "center": int(win[r, r]), "dark_share": w[:, r + 1:].sum()}


def edge_jump(row: np.ndarray, x: int) -> int:
    """Largest step between two neighbour pixels near x (how sharp the edge is)."""
    seg = row[x - 4:x + 4].astype(int)
    return int(np.abs(np.diff(seg)).max())


def save_edge_profile(clean, noisy, results, y, x_from, x_to, path: Path) -> None:
    xs = np.arange(x_from, x_to)
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    axes[0].plot(xs, noisy[y, x_from:x_to], color="0.6", lw=1, label="noisy")
    axes[0].plot(xs, clean[y, x_from:x_to], color="black", lw=2, label="clean")
    axes[0].set_title(f"Row y={y}: clean vs noisy (thin lines on the left, rectangle on the right)")
    axes[1].plot(xs, clean[y, x_from:x_to], color="black", lw=2, label="clean")
    colors = ["tab:blue", "tab:orange", "tab:green", "tab:red"]
    for (name, im), col in zip(results.items(), colors):
        axes[1].plot(xs, im[y, x_from:x_to], color=col, lw=1.4, label=name)
    axes[1].set_title("Same row after each filter: bilateral & median keep the edge steep")
    for ax in axes:
        ax.set_ylabel("pixel value")
        ax.set_ylim(0, 275)
        ax.legend(loc="upper right", fontsize=9, ncol=3)
        ax.grid(alpha=0.3)
    axes[1].set_xlabel("x (column)")
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def save_psnr_chart(scores: dict, path: Path) -> None:
    names = list(next(iter(scores.values())).keys())
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(11, 5))
    for i, (noise, vals) in enumerate(scores.items()):
        v = [vals[n] for n in names]
        bars = ax.bar(x + (i - 0.5) * 0.38, v, width=0.38, label=noise)
        for b, val in zip(bars, v):
            ax.text(b.get_x() + b.get_width() / 2, val + 0.3, f"{val:.1f}", ha="center", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel("PSNR vs clean image (dB, higher = better)")
    ax.set_ylim(0, max(max(v.values()) for v in scores.values()) + 4)
    ax.set_title("Which filter removes which noise best?")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def find_edge_point(img: np.ndarray) -> tuple[int, int]:
    """For your own image: the strongest vertical edge in the middle area."""
    h, w = img.shape
    gx = np.abs(cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3))
    m = np.zeros_like(gx)
    m[h // 4:3 * h // 4, w // 4:3 * w // 4] = 1
    y, x = np.unravel_index(np.argmax(gx * m), gx.shape)
    return int(y), int(x)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    clean, is_sample = load_image(sys.argv)
    h, w = clean.shape
    rng = np.random.default_rng(6)          # fixed seed -> same noise every run

    edge_y, edge_x = (EDGE_ROW, EDGE_X) if is_sample else find_edge_point(clean)

    print("\n--- Clean image ---")
    print(f"shape={clean.shape} dtype={clean.dtype} min={clean.min()} max={clean.max()} "
          f"mean={clean.mean():.1f}")

    # --- 1) Make noisy versions ------------------------------------------------
    noisy_g = add_gaussian_noise(clean, GAUSS_SIGMA_NOISE, rng)
    noisy_sp = add_salt_pepper(clean, SP_AMOUNT, rng)
    diff_g = noisy_g.astype(int) - clean
    print("\n--- Noise ---")
    print(f"Gaussian noise: std of (noisy - clean) = {diff_g.std():.2f}, "
          f"mean = {diff_g.mean():.2f}, PSNR = {psnr(clean, noisy_g):.2f} dB")
    n_salt, n_pep = int(((noisy_sp == 255) & (clean != 255)).sum()), int(((noisy_sp == 0) & (clean != 0)).sum())
    print(f"Salt & pepper: {n_salt:,} salt + {n_pep:,} pepper = {n_salt + n_pep:,} px "
          f"({(n_salt + n_pep) / clean.size * 100:.2f} %), PSNR = {psnr(clean, noisy_sp):.2f} dB")

    # --- 2) The four filters -----------------------------------------------------
    def apply_all(img):
        return {
            "mean 5x5": cv2.blur(img, (K, K)),
            "Gaussian 5x5": cv2.GaussianBlur(img, (K, K), GAUSS_SIGMA),
            "median 5x5": cv2.medianBlur(img, K),
            "bilateral": cv2.bilateralFilter(img, BI_D, BI_SIGMA_COLOR, BI_SIGMA_SPACE),
        }

    res_g = apply_all(noisy_g)
    res_sp = apply_all(noisy_sp)

    scores = {"Gaussian noise": {"no filter": psnr(clean, noisy_g)},
              "salt & pepper": {"no filter": psnr(clean, noisy_sp)}}
    print("\n--- PSNR vs clean image (dB, higher = better) ---")
    print(f"{'filter':<14}{'Gaussian noise':>16}{'salt & pepper':>16}")
    print(f"{'no filter':<14}{scores['Gaussian noise']['no filter']:>16.2f}"
          f"{scores['salt & pepper']['no filter']:>16.2f}")
    for name in res_g:
        scores["Gaussian noise"][name] = psnr(clean, res_g[name])
        scores["salt & pepper"][name] = psnr(clean, res_sp[name])
        print(f"{name:<14}{scores['Gaussian noise'][name]:>16.2f}{scores['salt & pepper'][name]:>16.2f}")

    # Flat background area: how much noise is left?
    flat = (slice(5, 100), slice(280, 630)) if is_sample else (slice(0, h), slice(0, w))

    def noise_left(im):
        """std of (result - clean) in the empty background strip: 0 = perfectly clean."""
        return (im[flat].astype(float) - clean[flat]).std()

    print("\n--- Noise left in the empty background strip y=5..100, x=280..630 "
          "(std of result - clean) ---")
    print(f"noisy {noise_left(noisy_g):.2f} | " +
          " | ".join(f"{n} {noise_left(im):.2f}" for n, im in res_g.items()))

    # Thin 1-pixel lines (sample only): how bright do they stay?
    if is_sample:
        line_px = (slice(150, 260), 334)
        print(f"Thin line at x=334 (clean 250): noisy {noisy_g[line_px].mean():.1f} | " +
              " | ".join(f"{n} {im[line_px].mean():.1f}" for n, im in res_g.items()))

    # --- 3) Edge sharpness along one row ------------------------------------------
    print(f"\n--- Edge at (x={edge_x}, y={edge_y}): largest jump between neighbour pixels ---")
    print(f"clean {edge_jump(clean[edge_y], edge_x)} | noisy {edge_jump(noisy_g[edge_y], edge_x)} | " +
          " | ".join(f"{n} {edge_jump(im[edge_y], edge_x)}" for n, im in res_g.items()))

    # --- 4) Kernel size: bigger = smoother but blurrier -------------------------
    print("\n--- Gaussian blur kernel size (on Gaussian noise) ---")
    sizes = {}
    for k in (3, 7, 15):
        sizes[k] = cv2.GaussianBlur(noisy_g, (k, k), 0)
        print(f"k={k:>2}: PSNR {psnr(clean, sizes[k]):.2f} dB, noise left {noise_left(sizes[k]):.2f}, "
              f"edge jump {edge_jump(sizes[k][edge_y], edge_x)}")

    # --- 5) From scratch with NumPy vs OpenCV ------------------------------------
    print("\n--- NumPy from scratch vs OpenCV ---")
    mean_np = mean_filter_numpy(noisy_g, K)
    d = np.abs(mean_np.astype(int) - res_g["mean 5x5"])
    print(f"mean 5x5   : max diff {d.max()}, pixels different {int((d > 0).sum())} of {d.size:,}")
    med_np = median_filter_numpy(noisy_sp, K)
    d = np.abs(med_np.astype(int) - res_sp["median 5x5"])
    print(f"median 5x5 : max diff {d.max()}, pixels different {int((d > 0).sum())} of {d.size:,}")
    g_np = gaussian_kernel_numpy(K, GAUSS_SIGMA)
    g_cv = cv2.getGaussianKernel(K, GAUSS_SIGMA).ravel()
    print(f"Gaussian 1D kernel numpy : {np.round(g_np, 4)}")
    print(f"Gaussian 1D kernel opencv: {np.round(g_cv, 4)}   max diff {np.abs(g_np - g_cv).max():.1e}")

    # --- 6) Save all results -----------------------------------------------------
    images = {
        "original_clean": clean, "noisy_gaussian": noisy_g, "noisy_salt_pepper": noisy_sp,
        "mean_5x5": res_g["mean 5x5"], "gaussian_5x5": res_g["Gaussian 5x5"],
        "median_5x5": res_g["median 5x5"], "bilateral": res_g["bilateral"],
        "sp_mean_5x5": res_sp["mean 5x5"], "sp_gaussian_5x5": res_sp["Gaussian 5x5"],
        "sp_median_5x5": res_sp["median 5x5"], "sp_bilateral": res_sp["bilateral"],
        "gaussian_k3": sizes[3], "gaussian_k7": sizes[7], "gaussian_k15": sizes[15],
    }
    for name, im in images.items():
        cv2.imwrite(str(OUT / f"{name}.png"), im)

    # --- 7) Micro details ---------------------------------------------------------
    save_kernels(OUT / "kernels.png")

    x0 = max(0, edge_x - PATCH // 2)
    y0 = max(0, edge_y - PATCH // 2)
    hr, hc = 4, 3                                         # pixel just left of the edge
    win = noisy_g[y0 + hr - 1:y0 + hr + 2, x0 + hc - 1:x0 + hc + 2].astype(int)
    m3 = cv2.blur(noisy_g, (3, 3))
    md3 = cv2.medianBlur(noisy_g, 3)
    print(f"\n--- Worked example: pixel (x={x0 + hc}, y={y0 + hr}) on Gaussian noise ---")
    print(f"3x3 window:\n{win}")
    print(f"sum = {win.sum()}  ->  mean = {win.sum()}/9 = {win.sum() / 9:.2f}  "
          f"-> cv2.blur gives {m3[y0 + hr, x0 + hc]}")
    print(f"sorted = {sorted(win.ravel().tolist())} -> median = {int(np.median(win))} "
          f"-> cv2.medianBlur gives {md3[y0 + hr, x0 + hc]}")
    save_patch_zoom(noisy_g, [("Mean 3x3", m3), ("Median 3x3", md3)], x0, y0, (hr, hc),
                    "Micro detail: mean vs median on Gaussian noise (yellow = one 3x3 window)",
                    f"yellow window sum {win.sum()} / 9 = {win.sum() / 9:.1f} -> mean {m3[y0 + hr, x0 + hc]}"
                    f"   |   sorted middle value -> median {md3[y0 + hr, x0 + hc]}",
                    OUT / "pixel_zoom_mean.png")

    # Salt & pepper patch: slide down the same edge until the patch has many specks
    best_y, best_n = y0, -1
    for yy in range(max(0, y0 - 80), min(h - PATCH, y0 + 80)):
        p = noisy_sp[yy:yy + PATCH, x0:x0 + PATCH]
        c = clean[yy:yy + PATCH, x0:x0 + PATCH]
        n = int(((p != c) & ((p == 0) | (p == 255))).sum())
        if n > best_n:
            best_y, best_n = yy, n
    ps = noisy_sp[best_y:best_y + PATCH, x0:x0 + PATCH]
    specks = np.argwhere((ps != clean[best_y:best_y + PATCH, x0:x0 + PATCH]))
    # Highlight a speck that is not on the patch border, so its 3x3 window fits
    inner = [s for s in specks if 1 <= s[0] <= PATCH - 2 and 1 <= s[1] <= PATCH - 2]
    sr, sc = (inner or specks.tolist() or [[4, 3]])[0]
    m3s, md3s = cv2.blur(noisy_sp, (3, 3)), cv2.medianBlur(noisy_sp, 3)
    win_s = noisy_sp[best_y + sr - 1:best_y + sr + 2, x0 + sc - 1:x0 + sc + 2].astype(int)
    print(f"\n--- Worked example: salt & pepper speck at (x={x0 + sc}, y={best_y + sr}) ---")
    print(f"patch at y={best_y} has {best_n} noise specks; speck value {noisy_sp[best_y + sr, x0 + sc]}"
          f", clean value {clean[best_y + sr, x0 + sc]}")
    print(f"sorted window = {sorted(win_s.ravel().tolist())} -> median {int(np.median(win_s))}, "
          f"mean {win_s.sum() / 9:.1f}")
    save_patch_zoom(noisy_sp, [("Mean 3x3", m3s), ("Median 3x3", md3s)], x0, best_y, (sr, sc),
                    "Micro detail: salt & pepper -> mean smears the specks, median deletes them",
                    f"yellow window sorted: {sorted(win_s.ravel().tolist())}  ->  "
                    f"median {int(np.median(win_s))},  mean {win_s.sum() / 9:.1f}",
                    OUT / "pixel_zoom_median.png")

    bi = save_bilateral_weights(noisy_g, edge_y, edge_x - 1, OUT / "bilateral_weights.png")
    print(f"\n--- Bilateral, one pixel (x={edge_x - 1}, y={edge_y}) ---")
    print(f"noisy center {bi['center']} | numpy {bi['value']:.2f} | "
          f"cv2.bilateralFilter {res_g['bilateral'][edge_y, edge_x - 1]} | "
          f"clean {clean[edge_y, edge_x - 1]} | weight on the dark side {bi['dark_share'] * 100:.1f} %")
    print(f"same pixel with mean 5x5: {res_g['mean 5x5'][edge_y, edge_x - 1]}, "
          f"Gaussian 5x5: {res_g['Gaussian 5x5'][edge_y, edge_x - 1]}")

    save_edge_profile(clean, noisy_g, res_g, edge_y, max(0, edge_x - 60), min(w, edge_x + 40),
                      OUT / "edge_profile.png")
    save_psnr_chart(scores, OUT / "psnr_scores.png")

    # --- 8) Summary grid ----------------------------------------------------------
    panels = [
        ("Clean (ground truth)", clean, None), ("Gaussian noise", noisy_g, "Gaussian noise"),
        ("Salt & pepper", noisy_sp, "salt & pepper"), ("Gaussian k=15 (too big)", sizes[15], None),
    ]
    for name in res_g:
        panels.append((f"{name} on Gaussian noise", res_g[name], ("Gaussian noise", name)))
    for name in res_sp:
        panels.append((f"{name} on salt & pepper", res_sp[name], ("salt & pepper", name)))
    fig, axes = plt.subplots(3, 4, figsize=(16, 10.5))
    for ax, (title, im, key) in zip(axes.flat, panels):
        ax.imshow(im, cmap="gray", vmin=0, vmax=255)
        if isinstance(key, tuple):
            title += f"\nPSNR {scores[key[0]][key[1]]:.1f} dB"
        elif key:
            title += f"\nPSNR {scores[key]['no filter']:.1f} dB"
        elif im is sizes[15]:
            title += f"\nPSNR {psnr(clean, im):.1f} dB"
        else:
            title += "\n "
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    fig.suptitle("Day 06 - Smoothing Filters (noise removal)", fontsize=16)
    fig.tight_layout()
    fig.savefig(OUT / "day06_summary.png", dpi=100)
    plt.close(fig)

    n_files = len(list(OUT.glob("*.png")))
    print(f"\nSaved {n_files} images to {OUT}")


if __name__ == "__main__":
    main()
