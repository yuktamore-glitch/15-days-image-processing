# Day 05: Thresholding

> **Goal:** turn a gray photo of a page into a clean black-and-white "scan", and see why **one threshold for the whole image fails** when the lighting is uneven, while **adaptive thresholding** works.

![Day 05 summary](output/day05_summary.png)

---

## What I learned
- **Thresholding** turns every pixel into one of two values: `pixel > T → 255 (white)`, else `0 (black)`. The result is a **binary mask**.
- A **global** threshold uses **one T for the whole image**. That works only if paper is brighter than T everywhere. In a shadow, the paper itself falls below T and turns black.
- **Otsu's method** finds T automatically: it tries all 256 values and keeps the one that separates the histogram into two groups best. It's smart, but it is **still one T for the whole image**, so it fails in shadows too (here it was even worse than 127).
- **Adaptive thresholding** computes a **different T for every pixel**: `T(x, y) = mean of its 25×25 neighbourhood − C`. A pixel only has to be darker than **its own surroundings**, so shadows don't matter.
- `blockSize` must be bigger than the text strokes, and `C` sets how much darker than the surroundings a pixel must be to count as ink. Too small a C turns noise into black dots.
- A **tiny blur before thresholding** removes single-pixel noise specks (591 → 4), at the cost of slightly bolder text.

## Run
```bash
python Day05_Thresholding/main.py                 # generated sample image
python Day05_Thresholding/main.py my_page.jpg     # your own photo of a page
```

---

## Step-by-step results (with micro details)

### 0. Original image
![original](sample.png)

| Property | Value | Meaning |
|---|---|---|
| `img.shape` | `(480, 640, 3)` | 480 rows × 640 columns × 3 channels |
| gray min / max / mean | `0` / `252` / `159.3` | full range is used |
| Lit paper (top-right) mean | `227.3` | near the lamp, paper is almost white |
| Shadow area (bottom-left) mean | `116.8` | in the shadow, paper is **darker than 127** |
| True ink pixels | `11,421` (3.7 %) | we drew the page, so we know exactly where the ink is |

The sample is a **photo of a printed invoice** with a lamp at the top-right:
- Text and lines are black ink (reflectance 0.15). A **faint gray signature** has reflectance 0.6.
- Brightness = `235 × reflectance × light`, where the light falls from **1.0** (top-right) to **0.28** (bottom-left).
- Camera noise with σ = 4 is added.
- Because we know the true ink mask, every method below gets a **score**: how many pixels it got wrong.

---

### 1. Grayscale
![gray](output/original_gray.png)

```python
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
```
- Thresholding works on **one channel**, so we convert first: `(480, 640, 3)` → `(480, 640)`.
- You can see the shadow clearly: the page gets darker towards the bottom-left corner.

---

### 2. Global threshold at T = 127
![global 127](output/global_127.png)

```python
_, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)   # pixel > 127 -> 255, else 0
```
- `cv2.threshold` returns two things: the threshold used (`127.0`) and the binary image.
- The lit part looks perfect. But the shadow corner became **solid black**: there, paper is about 117, which is less than 127.
- Score: **18.88 % of all pixels wrong**. That's **57,989 paper pixels turned black**, and 0 ink pixels missed.
- 22.6 % of the image is black, but only 3.7 % is really ink.

---

### 3. The 5 threshold types (all at T = 127)
| BINARY | BINARY_INV | TRUNC | TOZERO | TOZERO_INV |
|---|---|---|---|---|
| ![binary](output/type_binary.png) | ![binary inv](output/type_binary_inv.png) | ![trunc](output/type_trunc.png) | ![tozero](output/type_tozero.png) | ![tozero inv](output/type_tozero_inv.png) |
| `v > T ? 255 : 0` | `v > T ? 0 : 255` | `v > T ? T : v` | `v > T ? v : 0` | `v > T ? 0 : v` |

```python
for flag in [cv2.THRESH_BINARY, cv2.THRESH_BINARY_INV, cv2.THRESH_TRUNC,
             cv2.THRESH_TOZERO, cv2.THRESH_TOZERO_INV]:
    _, res = cv2.threshold(gray, 127, 255, flag)
```
| Type | min | max | mean | distinct values |
|---|---|---|---|---|
| binary | 0 | 255 | 197.4 | **2** |
| binary_inv | 0 | 255 | 57.6 | **2** (255 − 197.4 = 57.6) |
| trunc | 0 | 127 | 119.9 | 111 |
| tozero | 0 | 252 | 137.7 | 122 |
| tozero_inv | 0 | 127 | 21.6 | 111 |

- Only **BINARY** and **BINARY_INV** give a true black/white mask (2 values). `_INV` is handy when you want the **ink to be white** (e.g. for contours on Day 10).
- **TRUNC** caps bright values at 127 (max = 127), **TOZERO** keeps bright values and zeros the dark ones, **TOZERO_INV** does the opposite. These are "half" thresholds: they keep some gray levels.

---

### 4. Micro detail: histogram and how Otsu picks T
![histogram and Otsu](output/histogram_otsu.png)

```python
otsu_T, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)  # the 0 is ignored
```
- **Top:** the histogram. The small hill at ≈ 20 is ink. But the paper is **not one sharp peak**. It's a wide hill from ≈ 70 to 250, because the shadow smears it out.
- **Bottom:** for every possible `t`, Otsu splits pixels into "≤ t" and "> t" and computes the **between-class variance**:
  `σ_b²(t) = w0 · w1 · (μ0 − μ1)²`  (w = share of pixels in each group, μ = their mean value).
- The highest point is at **t = 152** with σ_b² = **1321.4** (at t = 127 it is only 1190.1). So Otsu picks **152**.
- Otsu splits the **wide paper hill** in two (bright paper vs. shadowed paper), not ink vs. paper. That's why it's wrong here.

---

### 5. Otsu result (OpenCV vs. my NumPy version)
![otsu](output/otsu.png)

```python
hist = np.bincount(gray.ravel(), minlength=256)
p  = hist / hist.sum()
w0 = np.cumsum(p);  w1 = 1 - w0                 # group sizes
m  = np.cumsum(p * np.arange(256))              # running sum of value × prob
var_b = w0 * w1 * (m / w0 - (m[-1] - m) / w1) ** 2
t = np.argmax(var_b)
```
- OpenCV threshold = **152**, NumPy threshold = **152**. The two masks differ in **0 pixels**.
- Result: **41.0 % black**, **37.25 % wrong**, 114,431 paper pixels turned black. Even **worse** than 127, because 152 is higher.
- Lesson: Otsu is great when the histogram has **two clear peaks** (even lighting). With a shadow, no single T can work.

---

### 6. Adaptive threshold: mean
![adaptive mean](output/adaptive_mean.png)

```python
ad_mean = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                cv2.THRESH_BINARY, 25, 12)   # blockSize=25, C=12
```
- Each pixel gets its own threshold: `T(x, y) = mean of the 25×25 square around it − 12`.
- The local T ranges from **45** (deep in the shadow) to **232** (bright paper). A single global T can't do that.
- Score: only **0.18 % wrong**: 540 paper pixels turned black (noise dots), **0 ink pixels missed**. Even the faint signature is found.
- **From scratch:** I re-built it with NumPy using an **integral image** (each 25×25 sum is just 4 lookups). It differs from OpenCV in **0 of 307,200 pixels**.

```python
S = padded.cumsum(0).cumsum(1)                       # integral image
box_sum = S[bottom, right] - S[top, right] - S[bottom, left] + S[top, left]
mask = np.where(gray > np.round(box_sum / 625) - 12, 255, 0)
```

---

### 7. Adaptive threshold: Gaussian
![adaptive gaussian](output/adaptive_gaussian.png)

```python
ad_gauss = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY, 25, 12)
```
- Same idea, but the neighbourhood average is **weighted**: pixels near the center count more (a Gaussian bell shape).
- Score: **0.19 % wrong**, 586 paper → black, 0 ink missed. Almost the same as mean here.
- The small black dots on the paper are **camera noise**: 591 of the black blobs are tiny specks (≤ 4 px).

---

### 8. Micro detail: the same 8×8 pixels under three methods
![pixel zoom threshold](output/pixel_zoom_threshold.png)

- The red box is an 8×8 patch at **(x = 60, y = 236)**: the top of a letter in "Memory card", **inside the shadow**.
- **Gray values:** ink pixels are **12–22**. The shadowed paper is **108–126**, which is below 127.
- **Global T = 127** and **Otsu T = 152**: every paper pixel (≤ 126) is below T → the whole patch is **0**. The letter is lost.
- **Adaptive local T:** about **89–98** here (local mean ≈ 101–110, minus 12). Example at row 3, col 0: gray **124** > T **92** → **255** (paper). Row 2, col 4: gray **12** < T **90** → **0** (ink).
- So adaptive keeps exactly the letter's shape, while both global methods paint the shadow black.

---

### 9. Effect of block size and C
![adaptive params](output/adaptive_params.png)

```python
for b, c in [(5, 12), (25, 12), (101, 12), (25, 2), (25, 30)]:
    cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, b, c)
```
| block, C | black | wrong | paper → black | ink → white |
|---|---|---|---|---|
| 5, 12 | 3.5 % | 0.38 % | 230 | **946** |
| 25, 12 | 3.9 % | 0.19 % | 586 | 0 |
| 101, 12 | 3.8 % | 0.12 % | 356 | 0 |
| 25, 2 | 30.9 % | **27.19 %** | **83,539** | 0 |
| 25, 30 | 3.7 % | **0.00 %** | 0 | 1 |

- **block = 5** is smaller than thick strokes: inside a thick letter, the neighbourhood is all ink, so the mean is dark and the letter's middle turns white (**946 ink pixels missed**, hollow title letters).
- **C = 2** is too small: noise of ±4 easily makes paper pixels "darker than mean − 2", so the page fills with salt-and-pepper (**83,539** wrong pixels).
- **C = 30** is perfect on this sample because ink is far darker than paper. On a real photo with light pencil, a C that big could erase faint strokes, so choose C based on how faint your ink is.

---

### 10. Scanner prep: tiny blur + adaptive
![scan clean](output/scan_clean.png)

```python
blurred = cv2.GaussianBlur(gray, (3, 3), 0)
scan = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                             cv2.THRESH_BINARY, 25, 12)
n, labels, stats, _ = cv2.connectedComponentsWithStats(255 - scan)   # count black blobs
```
| | black blobs | tiny specks (≤ 4 px) | wrong |
|---|---|---|---|
| adaptive Gaussian | 753 | **591** | 0.19 % |
| blur + adaptive | 168 | **4** | 0.52 % |

- The 3×3 blur averages away single-pixel noise, so **587 specks disappear**. 168 blobs left ≈ the letters, lines and the checkbox.
- The pixel score gets a bit *worse* (0.52 %): the blur also spreads the ink, so letters become **slightly bolder** (1,558 paper pixels next to letters turn black).
- For a scanner (or OCR), clean paper usually matters more than slightly bolder text. That trade-off is **Day 6: smoothing filters**.

---

## Operations covered
| Operation | Function |
|-----------|----------|
| Global threshold | `cv2.threshold(gray, T, 255, cv2.THRESH_BINARY)` |
| Threshold types | `THRESH_BINARY / _INV / TRUNC / TOZERO / TOZERO_INV` |
| Otsu (automatic T) | `cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)` |
| Otsu from scratch | `np.bincount`, `np.cumsum`, `np.argmax` |
| Adaptive mean / Gaussian | `cv2.adaptiveThreshold(gray, 255, ADAPTIVE_THRESH_MEAN_C / GAUSSIAN_C, THRESH_BINARY, block, C)` |
| Local mean from scratch | integral image: `np.pad` + `cumsum(0).cumsum(1)` |
| Pre-blur | `cv2.GaussianBlur(gray, (3, 3), 0)` |
| Count blobs | `cv2.connectedComponentsWithStats` |

## Try it yourself
1. Take a phone photo of a page under a desk lamp and run the script on it. Compare `global_127.png` with `adaptive_gaussian.png`.
2. Remove the shadow from the sample (set the light to 1.0 everywhere in `make_sample_image`). Does Otsu now pick a good T? Look at the two peaks in the histogram.
3. Use `THRESH_BINARY_INV` with adaptive thresholding so the **ink is white**, then count the letters with `cv2.connectedComponents`.
