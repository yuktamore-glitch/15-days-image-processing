# Day 04: Histograms

> **Goal:** learn to *read* a histogram (how many pixels have each value) and *use* it to fix contrast automatically with **histogram equalization** and **CLAHE**, without breaking colors or blowing up noise.

![Day 04 summary](output/day04_summary.png)

---

## What I learned
- A **histogram** counts how many pixels have each value 0–255. It shows where the image's brightness lives, but **not where** the pixels are in the picture.
- The **CDF** (cumulative histogram) says "what % of pixels are ≤ v". **Equalization uses the CDF itself as the lookup table**: `out = round((cdf[v] − cdf_min) / (N − cdf_min) · 255)`.
- Equalization is **steep where many pixels are** (it pulls crowded values apart) and **flat where few are**. Crowded values that are only 1 apart can end up about 20 apart, so **noise gets amplified too**.
- **CLAHE** equalizes small **tiles** separately and **clips** each tile's histogram first. The clip limit caps the slope, so you get local detail without a noise explosion.
- **Never equalize B, G, R separately**: each channel gets its own curve, so colors shift. Equalize only brightness: **Y** of YCrCb, or **L** of LAB.
- Equalization can **merge levels**: 180 distinct gray values became 99, because a LUT can map several inputs to the same output.

## Run
```bash
python Day04_Histograms/main.py                 # generated sample image
python Day04_Histograms/main.py my_photo.jpg    # your own image
```

---

## Step-by-step results (with micro details)

### 0. Original image
![original](sample.png)

| Property | Value | Meaning |
|---|---|---|
| `img.shape` | `(420, 640, 3)` | 420 rows × 640 columns × 3 channels |
| gray min / max | `31` / `236` | the range is already wide, so a simple stretch (Day 3) would do almost nothing |
| gray mean / std | `119.0` / `76.6` | "average" numbers that hide the real problem |
| Darker than 64 | `40.6 %` | a big dark corner on the left |
| Brighter than 191 | `31.6 %` | a big bright window on the right |

The sample is a room in which **faint details hide in both the shadows and the highlights**:
- **In the dark corner:** a lamp, a shelf and the word **HIDDEN**. They are only about **12 levels** brighter than the wall.
- **In the bright window:** a cloud, a "bird" and the window frame. They are only about **11 levels** different from the window.
- **Colored objects:** a dull **red ball** and a **blue book**, so we can check whether colors survive.
- **Noise:** a little camera noise, σ = 2.

---

### 1. Grayscale histogram + CDF
![gray histogram](output/histogram_gray.png)

```python
hist = cv2.calcHist([gray], [0], None, [256], [0, 256])   # or np.bincount(gray.ravel(), minlength=256)
cdf  = hist.cumsum()
```
- `cv2.calcHist` and `np.bincount` give **exactly the same counts** (sum = 268,800 = 420 × 640).
- **Tallest bar:** value **37** with **26,230 px** (9.8 % of the image). That is the plain dark wall.
- The bump at **45–51** is the faint lamp, shelf and text. They sit right next to the wall's peak, which is why they're hard to see.
- On the right, the peak at **≈ 220** is the window, and the tiny bump at **≈ 231** is the cloud.
- **Red line (CDF):** it rises steeply wherever there are many pixels. It reaches **50 % at value 112** (the median).

---

### 2. Color histograms
![color histogram](output/histogram_color.png)

```python
for i in range(3):   # 0 = Blue, 1 = Green, 2 = Red
    hist = cv2.calcHist([img], [i], None, [256], [0, 256])
```
- Three curves with the **same shape, shifted**: red sits about 10 levels right of green, and blue about 8 levels left. That's the **warm tint** of the room.
- The small extra bumps are the red ball (high R, low B) and the blue book (high B).

---

### 3. Micro detail: the equalization mapping (CDF → lookup table)
![mapping](output/equalization_mapping.png)

```python
cdf_min = cdf[cdf > 0][0]                                  # = 2 (only 2 pixels have the darkest value 31)
lut = np.round((cdf - cdf_min) / (N - cdf_min) * 255)      # N = 268,800
equalized = lut[gray]                                      # apply to every pixel
```
Worked examples from the real run:

| Input value | `cdf[v]` (pixels ≤ v) | Calculation | Output |
|---|---|---|---|
| 35 (dark wall) | 10,812 | (10,812 − 2) / 268,798 × 255 | **10** |
| 47 (faint lamp) | 95,643 | (95,643 − 2) / 268,798 × 255 | **91** |
| 120 (wall middle) | 143,034 | (143,034 − 2) / 268,798 × 255 | **136** |
| 206 (window frame) | 194,232 | (194,232 − 2) / 268,798 × 255 | **184** |
| 218 (window) | 209,410 | (209,410 − 2) / 268,798 × 255 | **199** |
| 229 (cloud) | 266,335 | (266,335 − 2) / 268,798 × 255 | **253** |

- Lamp minus wall was `47 − 35 = 12` levels. After equalization it is `91 − 10 = 81` levels.
- The curve is **flat from 52 to 78** because no pixels have those values, so no output levels are "wasted" on them.
- **My NumPy version vs `cv2.equalizeHist`: max difference = 0, pixels different = 0.** It's the same algorithm.

---

### 4. Global histogram equalization
![equalized](output/equalized_gray.png)

```python
equalized = cv2.equalizeHist(gray)    # grayscale (1 channel) only
```
- Range `31–236` → **`0–255`**, mean `119.0` → **`132.2`**.
- **HIDDEN**, the lamp and the shelf jump out: the lamp's gap grows from **+12.1 → +46.5** levels (averaged over a 21×21 area).
- But the dark wall turns **grainy**: noise std on a plain patch goes from **1.37 → 24.23** (×17.7!). Wall values 35, 36, 37 and 38 are only 1 apart, but they are mapped to 10, 29, 53 and 73.
- Distinct gray levels drop from **180 → 99**: neighbouring rare values get merged.

---

### 5. Micro detail: one 8 × 8 patch, before and after
![pixel zoom](output/pixel_zoom_equalization.png)

- **Left:** the red box marks an **8 × 8 patch at `(x=66, y=196)`**. It has 5 columns of dark wall (≈ 35–39) and 3 columns of the faint lamp (≈ 48–51).
- **Original:** range `33–51`, spread **18**. You can barely see the edge.
- **Global equalization:** range `0–103`, spread **103**. The edge is obvious (lamp ≈ 99–103), but the wall pixels now jump around between **0 and 91**: the noise got stretched too.
  - Top-left pixel `39 → 82`; lamp pixel `50 → 102`.
- **CLAHE clip 2.0:** range `31–69`, spread **38**. The edge is clearer (wall ≈ 31–47, lamp ≈ 55–69) and the wall stays calm.

---

### 6–8. CLAHE with clip limit 1, 2 and 4
| clip 1.0 | clip 2.0 | clip 4.0 |
|---|---|---|
| ![c1](output/clahe_clip1.png) | ![c2](output/clahe_clip2.png) | ![c4](output/clahe_clip4.png) |

```python
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
out = clahe.apply(gray)
```
Measured from the run (gap = mean of object − mean of background next to it; noise = std on a plain dark wall):

| Method | Lamp gap (dark corner) | Cloud gap (bright window) | Noise std |
|---|---|---|---|
| Original | +12.1 | +11.1 | 1.37 |
| Global equalization | **+46.5** | **+27.2** | **24.23** 😬 |
| CLAHE clip 1.0 | +15.0 | +13.3 | 2.69 |
| CLAHE clip 2.0 | +17.8 | +16.0 | 4.06 |
| CLAHE clip 4.0 | +20.7 | +19.4 | 6.41 |

- **A higher clip limit gives more contrast and more noise.** Clip 2.0 is the usual default.
- Global equalization gives the biggest gaps, but its noise grows far more than its signal: gap ÷ noise falls from **8.8 → 1.9**. CLAHE 2.0 keeps it at **4.4**.
- CLAHE keeps the image looking natural (mean ≈ 121, close to the original 119), with **more** distinct levels (180 → 212) instead of fewer.
- At clip 4.0 you can see soft **halos** where the dark wall meets the bright wall. Each tile reacts to its own neighbourhood.

---

### 9. Micro detail: how CLAHE works inside one tile
![clahe tile](output/clahe_tile_zoom.png)

- **Left:** the CLAHE result with its **8 × 8 tile grid** (80 × 53 px per tile). The red tile `(0, 3)` holds the zoom patch.
- **Middle:** that tile's histogram. Values are only **32–52**, and the tallest bar has **1,107 px** at value 37.
  - **Clip limit** = `clipLimit × tile pixels / 256 = 2.0 × 4240 / 256 = 33` px per bin.
  - Everything above the red line, **3,806 px**, is cut off and **spread evenly over all 256 bins** (green bars).
- **Right:** the tile's mapping curve.
  - **Plain equalization of the tile (orange)** is nearly a vertical wall: slope **61.5** at value 37. Every ±1 of noise would become ±61, and 37 alone maps to **148**.
  - **With clipping (green)** the slope is only **3.0**, and 37 maps to **43**. Gentle, so the noise stays small.
- Real CLAHE also **blends** the 4 nearest tiles' curves for every pixel (bilinear interpolation), so you don't see tile borders.

---

### 10. Histograms + CDF compared
![compare](output/histograms_compare.png)

- **Original:** two big spikes (wall at 37, window at 220) and an S-shaped CDF with big steps.
- **Global equalization:** the bars are pushed apart into a **comb** with gaps (99 levels). The red CDF is now close to a **straight diagonal**. That's the definition of "equalized": every brightness range holds about the same number of pixels.
- **CLAHE 2.0:** the peaks are only **widened** (the wall peak moves to ≈ 45 and spreads out). The overall shape stays the same.

---

### 11–13. Color images: the wrong way and the right way
| B, G, R each (wrong) | Y of YCrCb only (right) | CLAHE on L of LAB (right) |
|---|---|---|
| ![wrong](output/color_eq_wrong_bgr.png) | ![right](output/color_eq_right_ycrcb.png) | ![lab](output/color_clahe_lab.png) |

```python
# WRONG: three different curves -> colors shift
wrong = cv2.merge([cv2.equalizeHist(c) for c in cv2.split(img)])

# RIGHT: change brightness only, keep the color channels as they are
ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
ycrcb[:, :, 0] = cv2.equalizeHist(ycrcb[:, :, 0])
right = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)
```
Average color of the **red ball** (B, G, R), with its hue and saturation in OpenCV HSV:

| Method | Ball (B, G, R) | Hue | Saturation |
|---|---|---|---|
| Original | (62, 70, 112) | 5 | 115 |
| B, G, R each (wrong) | (107, 107, 117) | 0 | **24** (the ball turns gray-pink) |
| Y only (right) | (87, 95, 137) | 5 | 93 |
| CLAHE on L (right) | (60, 68, 109) | 5 | 117 |

- Per-channel equalization stretches each channel to fill 0–255 on its own, so the **warm tint disappears**, the blue book turns lavender, and the red ball loses most of its color.
- Y-only and L-only keep the **hue at 5**: only brightness and contrast change.

---

## Operations covered
| Operation | Function |
|-----------|----------|
| Histogram | `cv2.calcHist([img], [ch], None, [256], [0, 256])`, `np.bincount` |
| Cumulative histogram (CDF) | `hist.cumsum()` |
| Global equalization | `cv2.equalizeHist(gray)` |
| Equalization from scratch | CDF → LUT → `lut[gray]` |
| CLAHE | `cv2.createCLAHE(clipLimit, tileGridSize).apply(gray)` |
| Color-safe equalization | `cv2.cvtColor(..., COLOR_BGR2YCrCb / BGR2LAB)` + equalize channel 0 |

## Try it yourself
1. Run it on a dark or foggy photo of your own. Compare `equalized_gray.png` with `clahe_clip2.png` and look at the sky and the shadows.
2. Change `TILES` to `(2, 2)` and `(16, 16)`. What happens to the halos and to the fine detail?
3. Write `clahe_on_l(img, clip)` for color photos and try it on a backlit selfie. Then try the "wrong" per-channel version to see the color shift on skin.
