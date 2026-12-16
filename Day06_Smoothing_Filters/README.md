# Day 06: Smoothing Filters

> **Goal:** remove noise from an image by replacing every pixel with an average (or the median) of its neighbours, and learn **which filter fits which kind of noise**, and what each one costs you in sharpness.

![Day 06 summary](output/day06_summary.png)

---

## What I learned
- A smoothing filter slides a small window (the **kernel**, e.g. 5×5) over the image. Every output pixel is computed **only from its neighbours**. Bigger kernel = smoother, but also blurrier.
- **Mean (box) blur** gives every neighbour the same weight (1/25). **Gaussian blur** gives near pixels more weight than far ones (bell shape). Both are good for **Gaussian noise** (every pixel moved a little).
- **Median blur** sorts the neighbours and takes the middle one. A pure black or white speck is an "extreme" value, so it is **never** picked. That makes median the clear winner for **salt & pepper noise** (19.3 → **32.3 dB**).
- **Bilateral filter** = a Gaussian blur that **ignores neighbours with a very different value**. It smooths flat areas but keeps edges sharp (edge jump 100 vs 25 for mean). It was the best on Gaussian noise (**32.3 dB**) but useless on salt & pepper (19.9 dB), because a speck looks like an "edge" to it.
- Every filter **costs detail**: the 1-pixel-thin white lines (value 250) dropped to 158 (mean), 174 (Gaussian) and 143 (median). Only bilateral kept them (232).
- I re-built the mean filter, the median filter and the Gaussian kernel in NumPy: **0 pixels different** from OpenCV. One bilateral pixel by hand gave **127.99**, OpenCV gave **128**.

## Run
```bash
python Day06_Smoothing_Filters/main.py                 # generated sample image
python Day06_Smoothing_Filters/main.py my_photo.jpg    # your own image (noise is added to it)
```

---

## Step-by-step results (with micro details)

### 0. Original (clean) image
![original](sample.png)

| Property | Value | Meaning |
|---|---|---|
| `img.shape` | `(480, 640)` | grayscale: 480 rows × 640 columns, 1 channel |
| min / max / mean | `40` / `250` / `138.8` | dark rectangle = 40, thin lines & text = 250 |
| Background | gradient `100 → 170` | smooth left-to-right ramp |

The sample is generated in code (no download needed): a gradient background, a bright circle (235), a dark rectangle (40), a light triangle (215), "Day 06" text, and **four 1-pixel-thin vertical lines** at x = 330, 334, 338, 342 (fine detail that blurring will destroy).

Because we made the image ourselves, we have the **clean "ground truth"**. We add noise to it, filter it, and measure how close each result gets back to the clean image.

---

### 1. Clean image (saved again as the reference)
![clean](output/original_clean.png)

```python
clean = make_sample_image()          # or cv2.imread(path, cv2.IMREAD_GRAYSCALE)
```
- This is the target every filter is trying to get back to.
- We work in **grayscale** so every pixel is one number, which makes the micro-detail images easy to read.

---

### 2. Gaussian noise (σ = 20)
![noisy gaussian](output/noisy_gaussian.png)

```python
noise = rng.normal(0, 20, img.shape)                 # random numbers, mostly between -40 and +40
noisy = np.clip(img + noise, 0, 255).astype(np.uint8)
```
- **Every** pixel moves up or down a little, like the grain in a photo taken in low light.
- Measured: `std(noisy - clean)` = **19.73**, mean **-0.69** (close to the 20 and 0 we asked for; clipping at 0 and 255 changes it slightly).
- **PSNR = 22.22 dB**. PSNR ("peak signal-to-noise ratio") = `10 · log10(255² / MSE)`, where MSE = mean of (result − clean)².
  - Worked example: MSE ≈ 19.73² + 0.69² ≈ 389.8 → `10 · log10(65025 / 389.8)` = `10 · log10(166.8)` ≈ **22.2 dB**.
  - Higher PSNR = closer to the clean image. +3 dB ≈ half the error.

---

### 3. Salt & pepper noise (4 %)
![noisy salt pepper](output/noisy_salt_pepper.png)

```python
r = rng.random(img.shape)
out[r < 0.02] = 0                       # pepper (black)
out[(r >= 0.02) & (r < 0.04)] = 255     # salt (white)
```
- Only **some** pixels are hit, but they are hit **completely**: they become pure 0 or 255. Like dead pixels or dust on a scan.
- Measured: **6,069 salt + 6,121 pepper = 12,190 pixels (3.97 %)**. The other 96 % are perfect.
- PSNR = **19.32 dB**: even worse than the Gaussian noise, because each wrong pixel is wrong by ~100–200.

---

### 4. Micro detail: what is inside a kernel
![kernels](output/kernels.png)

```python
box   = np.full((5, 5), 1 / 25)                              # mean kernel
g     = cv2.getGaussianKernel(5, 1.2)                        # 1D Gaussian, 5 values
gauss = np.outer(g, g)                                       # 2D Gaussian = 1D x 1D
```
- **Mean kernel:** all 25 weights are `1/25 = 0.040`. A pixel 2 steps away counts as much as the center.
- **Gaussian kernel (σ = 1.2):** center **0.118**, corner **0.007**. The center counts 16× more than a corner.
- Both kernels **sum to 1**, so a flat gray area keeps exactly the same brightness after filtering.
- 1D Gaussian from the formula `g(i) = exp(-i² / (2σ²))`, divided by its sum:
  - NumPy: `[0.0856 0.2427 0.3434 0.2427 0.0856]`, OpenCV: the same. Max difference **5.6e-17** (just floating-point rounding).

---

### 5. Mean (box) blur 5×5
![mean](output/mean_5x5.png)

```python
mean = cv2.blur(noisy, (5, 5))
```
- Each output pixel = the average of the 25 pixels around it. Random +/− noise mostly cancels out.
- PSNR **22.22 → 29.11 dB**. In the empty background strip the leftover noise drops from std **20.00 → 3.99** (the best of all four filters on a flat area: 20 / √25 = 4 in theory!).
- But the rectangle edge gets soft: the biggest jump between two neighbour pixels drops from **102** (clean) to **25**.
- **From scratch:** `mean_filter_numpy` (pad with `reflect`, `sliding_window_view`, `.mean()`, round) gives **0 pixels different** out of 307,200 compared with `cv2.blur`.

---

### 6. Gaussian blur 5×5 (σ = 1.2)
![gaussian](output/gaussian_5x5.png)

```python
gauss = cv2.GaussianBlur(noisy, (5, 5), 1.2)
```
- Same idea as mean, but near pixels count more (see the kernel above). Looks more natural, no "boxy" artifacts.
- PSNR **29.94 dB** (a bit better than mean). Leftover noise std **4.98** (a bit more than mean, because it effectively averages fewer pixels).
- Edge jump **34** (mean had 25): the edge stays a little sharper, since far pixels have small weights.

---

### 7. Median blur 5×5
![median](output/median_5x5.png)

```python
median = cv2.medianBlur(noisy, 5)
```
- Each output pixel = the **middle value** of the 25 sorted neighbours. No new values are invented, it always picks a real one.
- On Gaussian noise: PSNR **30.06 dB**, edge jump **61** (better edges than mean/Gaussian).
- ⚠️ It **deletes thin lines**: the 1-pixel line at x = 334 (clean 250) became **143.2**. In a 5×5 window the line has only 5 of 25 pixels, so it is never the middle value.
- **From scratch:** `median_filter_numpy` (pad with `edge`, `np.median`) gives **0 pixels different** from `cv2.medianBlur`.

---

### 8. Bilateral filter (d = 7, sigmaColor = 40, sigmaSpace = 3)
![bilateral](output/bilateral.png)

```python
bilateral = cv2.bilateralFilter(noisy, 7, 40, 3)
```
- **Best on Gaussian noise: PSNR 32.32 dB.** Flat areas are smoothed (noise std 20.00 → 5.84) and edges stay sharp.
- Edge jump **100**, almost the clean **102** (mean: 25).
- The thin line at x = 334 keeps **232.0** of its 250 (mean: 158.2).
- Cost: it is much slower than the other three, because the weights must be re-computed for every pixel.

---

### 9. Micro detail: mean vs median, pixel by pixel
![pixel zoom mean](output/pixel_zoom_mean.png)

The red box is an 8×8 patch at (x = 376, y = 201) on the **left edge of the dark rectangle**. Here I used 3×3 filters so one window is easy to follow. Yellow = the 3×3 window of the pixel at (x = 379, y = 205):
```
[[154 138  43]
 [156 119   0]
 [136 137  52]]
```
- **Mean:** sum = **935** → 935 / 9 = **103.89** → `cv2.blur` gives **104**. The three dark pixels on the right (43, 0, 52) pull the light pixel down, so the edge gets smeared.
- **Median:** sorted = `[0, 43, 52, 119, 136, 137, 138, 154, 156]` → middle (5th) value = **136** → `cv2.medianBlur` gives **136**. The clean value is 141, so the median is much closer.
- Look at column 3: mean gives 102–116 (a gray "ramp"), median gives 119–143 (still light). The median keeps the edge where it was.
- Patch std: noisy **54.4** → mean **44.4**, median **44.3** (std stays high because the patch contains the edge, which is real).

---

### 10. Micro detail: why median beats salt & pepper
![pixel zoom median](output/pixel_zoom_median.png)

The script slid the 8×8 box down the same edge to find a patch with many specks: at (x = 376, y = 254) there are **7 specks** (five 0s and two 255s).
- Yellow window around the speck at (x = 378, y = 256) (speck = **0**, clean value = **141**). Sorted: `[0, 0, 141, 141, 141, 141, 142, 142, 142]`.
  - **Median = 141** → the speck is replaced by the **exact** clean value.
  - **Mean = 110.0** → the speck is not removed, just spread into a gray blob over 9 pixels.
- In the median patch every single speck is gone and the edge between 141 and 40 is still a perfect step. The mean patch is full of in-between values (61, 74, 94, 110...).
- Rule: median works as long as **fewer than half** the pixels in the window are noise.

---

### 11. Micro detail: inside the bilateral filter
![bilateral weights](output/bilateral_weights.png)

A 7×7 window around the light pixel at (x = 379, y = 205), right next to the dark rectangle (the 3 columns on the right).
- **Spatial weight** `exp(-distance² / (2·3²))`: depends only on distance (center 1.00, 1 step 0.95, 3 steps 0.61). Corners outside the circle of radius 3 get **0**.
- **Range weight** `exp(-(value - center)² / (2·40²))`: depends on how different the value is. The center is 119. A neighbour with 121 gets **1.00**, but the dark pixels (0, 12, 25) get **0.01–0.06**.
- **Final weight** = spatial × range, scaled to sum to 100 %. The dark side gets only **10.4 %** of the total, so the light pixel is averaged almost only with other light pixels.
- Result: my NumPy version gives **127.99**, `cv2.bilateralFilter` gives **128** (clean value 142, noisy 119). The same pixel with mean 5×5 → **98** and Gaussian 5×5 → **104**: they are pulled down by the dark side.

---

### 12. Edge profile: one row across the image
![edge profile](output/edge_profile.png)

```python
plt.plot(xs, image[205, 320:420])     # pixel values along row y = 205
```
- **Top:** the clean row (black) has 4 sharp spikes (the thin lines) and a cliff at x = 380 (rectangle). The noisy row (gray) jumps around it.
- **Bottom:** largest jump between two neighbour pixels at the edge: clean **102**, noisy 119, mean **25**, Gaussian **34**, median **61**, bilateral **100**.
- Thin lines: mean and Gaussian turn them into a low bump, median **flattens them completely**, bilateral (red) keeps all 4 spikes.

---

### 13. Salt & pepper: all four filters
| Mean 5×5 | Gaussian 5×5 | Median 5×5 | Bilateral |
|---|---|---|---|
| ![sp mean](output/sp_mean_5x5.png) | ![sp gaussian](output/sp_gaussian_5x5.png) | ![sp median](output/sp_median_5x5.png) | ![sp bilateral](output/sp_bilateral.png) |
| 28.15 dB | 28.40 dB | **32.32 dB** | 19.93 dB |

```python
for f in (cv2.blur, cv2.GaussianBlur, cv2.medianBlur, cv2.bilateralFilter): ...
```
- **Mean / Gaussian** spread every speck into a soft gray dot: the image looks "dirty".
- **Median** removes them almost perfectly (19.32 → 32.32 dB, +13 dB).
- **Bilateral** barely helps (19.32 → 19.93 dB): a 0 next to 141 is "very different", so its range weight is ~0. The speck is treated as an edge to protect!

---

### 14. Kernel size: bigger is not always better
| k = 3 | k = 7 | k = 15 |
|---|---|---|
| ![k3](output/gaussian_k3.png) | ![k7](output/gaussian_k7.png) | ![k15](output/gaussian_k15.png) |
| PSNR 29.09 dB | PSNR **29.85 dB** | PSNR 28.67 dB |
| noise left 7.48 | noise left 4.00 | noise left 2.18 |
| edge jump 49 | edge jump 28 | edge jump 15 |

```python
cv2.GaussianBlur(noisy, (k, k), 0)    # sigma = 0 -> OpenCV picks sigma from k
```
- As k grows, the flat background gets smoother (noise 7.48 → 2.18) but edges get softer (jump 49 → 15).
- PSNR goes **up, then down**: k = 7 is the sweet spot here. k = 15 removes more noise but blurs the shapes too much.

---

### 15. Score board (PSNR)
![psnr scores](output/psnr_scores.png)

| Filter | Gaussian noise | Salt & pepper |
|---|---|---|
| no filter | 22.22 | 19.32 |
| mean 5×5 | 29.11 | 28.15 |
| Gaussian 5×5 | 29.94 | 28.40 |
| median 5×5 | 30.06 | **32.32** |
| bilateral | **32.32** | 19.93 |

- **Gaussian noise → bilateral** (or Gaussian blur if you need speed).
- **Salt & pepper → median**, always.
- No filter wins both: first look at what kind of noise you have.

---

## Operations covered
| Operation | Function |
|-----------|----------|
| Add Gaussian noise | `rng.normal(0, sigma, shape)` + `np.clip` |
| Add salt & pepper | `rng.random(shape) < amount` |
| Mean (box) blur | `cv2.blur(img, (k, k))` |
| Gaussian blur | `cv2.GaussianBlur(img, (k, k), sigma)` |
| Gaussian kernel | `cv2.getGaussianKernel(k, sigma)` |
| Median blur | `cv2.medianBlur(img, k)` |
| Bilateral filter | `cv2.bilateralFilter(img, d, sigmaColor, sigmaSpace)` |
| Image quality score | `cv2.PSNR(clean, result)` |
| Sliding windows (NumPy) | `np.lib.stride_tricks.sliding_window_view` |

## Try it yourself
1. Set `SP_AMOUNT = 0.3` (30 % specks) and run again. Does median 5×5 still work? Try `cv2.medianBlur` twice, or with k = 7.
2. Change `BI_SIGMA_COLOR` from 40 to 100. Look at `bilateral_weights.png` again: how much weight does the dark side get now, and what happens to the edge jump?
3. Run the filters on a **color** photo: `cv2.bilateralFilter` on a selfie gives a "beauty filter" skin-smoothing effect. Compare it with `cv2.GaussianBlur` at the same strength.
