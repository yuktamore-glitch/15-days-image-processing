# Day 03: Brightness & Contrast

> **Goal:** learn *point operations*: change every pixel with the same small formula (add, multiply, power, flip) to fix a dull, dark photo, and avoid the `uint8` overflow trap.

![Day 03 summary](output/day03_summary.png)

---

## What I learned
- A **point operation** changes each pixel using **only its own value**: `out = f(in)`. Neighbours do not matter (that comes on Day 6).
- **Brightness** = add a constant (`in + β`). **Contrast** = multiply (`α · in + β`). **Gamma** = a power curve (`255 · (in/255)^γ`).
- `uint8` only holds 0–255. **NumPy wraps around** (`161 + 120 = 281 → 25`), while **OpenCV clips** (`→ 255`). Use `cv2.add` / `cv2.addWeighted` or convert to float first.
- `cv2.convertScaleAbs` takes the **absolute value**, so a result of `-18` becomes `+18` instead of `0`. Use `cv2.addWeighted` when you need clipping.
- **Contrast stretching** maps the darkest pixel to 0 and the brightest to 255, using the full range for free.
- Because the formula only depends on the value, you can pre-compute all 256 answers once in a **lookup table (LUT)** and apply it with `cv2.LUT`.

## Run
```bash
python Day03_Brightness_Contrast/main.py                 # generated sample image
python Day03_Brightness_Contrast/main.py my_photo.jpg    # your own image
```

---

## Step-by-step results (with micro details)

### 0. Original image
![original](sample.png)

| Property | Value | Meaning |
|---|---|---|
| `img.shape` | `(420, 640, 3)` | 420 rows × 640 columns × 3 channels (B, G, R) |
| min / max | `29` / `170` | the image uses only **141 of the 256** possible levels |
| mean / std | `88.8` / `20.6` | dark (below the middle 128) and flat (small spread) |
| Brightest pixel | `(x=555, y=78)` = `(125, 156, 167)` B, G, R | inside the dull "sun" |

The sample is generated in code: a house, a tree and a sun under a gray sky, with every value squeezed into a narrow, dark range plus a little noise (σ = 3). It looks like an under-exposed photo, which is exactly what point operations fix.

---

### 1. Micro detail: one 8 × 8 patch through every operation
![pixel zoom](output/pixel_zoom_point_ops.png)

- **Top left:** the red box marks an **8 × 8 patch at `(x=186, y=300)`**: 4 columns of house wall (gray ≈ **83**) and 4 columns of dark door (≈ **41**).
- Every other panel is the **same 64 pixels** after one operation, shown as grayscale numbers. Follow the top-left pixel (`83`) and the door pixel (`41`):

| Operation | Formula | wall 83 → | door 41 → | wall − door gap |
|---|---|---|---|---|
| Original | `in` | 83 | 41 | **42** |
| Brightness +60 | `in + 60` | 143 | 101 | 42 (same gap, just lighter) |
| Contrast 1.8× −70 | `1.8·in − 70` | 79.4 ≈ **80** | 3.8 ≈ **4** | **76** (gap almost doubled) |
| Contrast stretch | `(in − 29) / 141 · 255` | 97.7 ≈ **98** | 21.7 (patch shows **21**) | 77 |
| Gamma 0.5 | `255·(in/255)^0.5` | 145.5 ≈ **146** | 102 | 44 (dark values lifted most) |
| Gamma 2.0 | `255·(in/255)^2` | 27.0 ≈ **27** | 6.6 ≈ **7** | 20 |
| Negative | `255 − in` | 172 | 214 | 42 (order flipped: door is now brighter) |

- Brightness **moves** values; contrast **spreads** them. The patch range goes from `39–87` to `2–87` with contrast and `18–105` with stretching.
- Values are rounded to whole numbers, so tiny ±1 differences come from rounding the B, G, R channels before converting to gray.

```python
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
patch = gray[300:308, 186:194]   # 8x8 numbers; do the same on each result
```

---

### 2. Brightness up (+60)
![brightness up](output/brightness_up.png)

```python
brighter = cv2.add(img, np.full_like(img, 60))
```
- Every value goes up by 60: range `29–170` → **`89–230`**, mean `88.8` → **`148.8`**.
- The **std stays 20.6**: adding a constant shifts the histogram right, but does **not** spread it. The picture is lighter but still flat.
- `cv2.add` **saturates**: anything above 255 would be stored as 255 (here nothing reached it, max is 230).

---

### 3. Brightness down (−60)
![brightness down](output/brightness_down.png)

```python
darker = cv2.subtract(img, np.full_like(img, 60))
```
- Range `29–170` → **`0–110`**, mean → **`29.2`**.
- Every value below 60 is clipped to **0**, so dark details (door, trunk, ground) merge into black. The std drops a little, **20.6 → 19.8**, because those pixels lost their differences.
- Clipping **destroys information**: you cannot undo it by adding 60 back.

---

### 4. The overflow trap: NumPy wraps
![numpy wrap](output/overflow_numpy_wrap.png)

```python
wrapped = img + np.uint8(120)    # ⚠️ uint8 math wraps around past 255
```
- `uint8` can only store 0–255, so NumPy keeps only the **remainder after 256**: `value + 120 − 256`.
- **14,426 of 806,400** values were above 135 and wrapped. The brightest pixel `(125, 156, 167)` became **`(245, 20, 31)`**: green and red collapsed, so the bright sun turns **blue**.
- The mean (**204.2**) looks fine, but the image is broken. The range `2–254` shows that some pixels jumped to almost black.

---

### 5. The same +120 done right: OpenCV clips
![cv2 clip](output/overflow_cv2_clip.png)

```python
clipped = cv2.add(img, np.full_like(img, 120))   # stops at 255
```
- The brightest pixel becomes **`(245, 255, 255)`**: the sun is now almost white instead of blue.
- Range **`149–255`**, mean **`208.4`**. Too bright overall, but at least the colors are not scrambled.
- Rule: for `uint8` images, use **`cv2.add` / `cv2.subtract`**, or do the math in `float32` and `np.clip` at the end.

---

### 6. Micro detail: the overflow, pixel by pixel
![overflow zoom](output/pixel_zoom_overflow.png)

- **Left:** the red box marks an **8 × 8 patch at `(x=468, y=91)`** on the left edge of the sun. Shown: the **red channel** only.
- **Original:** sky ≈ **93–105**, sun ≈ **153–165**.
- **NumPy +120:** the sky becomes `213–225` (fine), but the sun becomes **`17–29`**: `161 + 120 = 281`, and `281 − 256 = 25`. The brightest part is now the darkest!
- **cv2.add +120:** the sky is the same (`213–225`), and every sun pixel is safely **255**.

---

### 7. Contrast up (α = 1.8, β = −70)
![contrast up](output/contrast_up.png)

```python
contrast = cv2.addWeighted(img, 1.8, np.zeros_like(img), 0, -70)   # 1.8*img - 70, clipped
```
- Multiplying by **α = 1.8** pulls values apart; **β = −70** moves them back down so the middle stays about the same.
- Mean stays ≈ the same (**88.8 → 89.8**), but the **std almost doubles: 20.6 → 37.0**. That is what "more contrast" means.
- Range `29–170` → **`0–236`**. Worked example: `1.8 × 170 − 70 = 236`. Anything below `70 / 1.8 ≈ 39` becomes 0.
- **Trap:** `cv2.convertScaleAbs(img, alpha=1.8, beta=-70)` gave **2,021 different values** (max difference **18**), because `1.8 × 29 − 70 = −17.8` becomes `|−18| = 18` instead of 0.

---

### 8. Contrast stretching (min-max)
![contrast stretch](output/contrast_stretch.png)

```python
stretched = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX)
# by hand: (img - img.min()) / (img.max() - img.min()) * 255
```
- Input range **`29–170`** → output **`0–255`**. Scale factor = `255 / 141 = 1.809`.
- Mean **88.8 → 108.1**, std **20.6 → 37.2**. The image uses the full range, with **no pixels lost** to clipping (only the darkest and brightest values reach exactly 0 and 255).
- My NumPy version and `cv2.normalize` match exactly: **max difference = 0**.
- This is automatic. No need to guess α and β: they come from the image's own min and max.

---

### 9. Gamma 0.5 (brighten the shadows)
![gamma 0.5](output/gamma_0.5.png)

```python
lut = np.round(255 * (np.arange(256) / 255) ** 0.5).astype(np.uint8)   # 256 answers
bright = cv2.LUT(img, lut)
```
- Lookup table samples: **32 → 90, 64 → 128, 128 → 181, 192 → 221**.
- Dark values get a **big lift** (32 → 90 is almost ×3) while bright values barely move (192 → 221). That is why gamma looks more natural than adding a constant.
- Range `29–170` → **`86–208`**, mean **88.8 → 149.4**. Black still stays 0 and white still stays 255, so **nothing is ever clipped**.
- Per-pixel NumPy `power` and `cv2.LUT` match exactly: **max difference = 0**. The LUT is faster: 256 calculations instead of 806,400.

---

### 10. Gamma 2.0 (darken, deepen the midtones)
![gamma 2.0](output/gamma_2.0.png)

```python
dark = cv2.LUT(img, gamma_lut(2.0))
```
- Lookup table samples: **32 → 4, 64 → 16, 128 → 64, 192 → 145**.
- Worked example: `255 × (128 / 255)² = 255 × 0.252 = 64.3 → 64`. The middle gray becomes a dark gray.
- Range → **`3–113`**, mean **88.8 → 32.6**. Useful for washed-out, overexposed photos (not this one).
- Rule of thumb: **γ < 1 brightens**, **γ > 1 darkens**, **γ = 1 does nothing**.

---

### 11. Negative
![negative](output/negative.png)

```python
negative = 255 - img    # always safe: the result is always 0..255
```
- Range `29–170` → **`85–226`**: the darkest pixel (29) becomes the brightest (226), and 170 becomes 85.
- Mean `88.8` → **`166.2`** (= 255 − 88.8). The std stays **20.6**: the histogram is mirrored, not spread.
- The dark door is now light, and the sun turns blue (the opposite of its warm yellow).

---

### 12. Tone curves: every operation as one graph
![tone curves](output/tone_curves.png)

- X-axis = input value, Y-axis = output value. A point operation is **completely described** by this curve.
- **Dashed diagonal** = no change. **Steeper than the diagonal** = more contrast (red contrast line). **Flat at the top** = clipping at 255.
- **Gamma 0.5** (green) bends up and passes through **128 → 181**. **Gamma 2.0** (purple) bends down.
- The **gray dotted** NumPy `+120` line jumps from 255 straight down to 0 at input **136**: that cliff is the overflow bug.
- The **negative** (blue) is the diagonal flipped: slope −1.

---

### 13. Histograms: before and after
![histograms](output/histograms.png)

```python
hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
```
- **Original** (gray): all pixels packed into **33–156**, std **19.7**. The small bump near 150 is the sun; near 40 is the door.
- **Contrast stretch:** the same shape, pulled out to **8–230**, std **35.6**. The gaps between bars appear because 141 input levels are spread over 256 output levels.
- **Gamma 0.5:** the whole histogram moves right to **92–199** and gets **squeezed** (std **16.6**): shadows lifted, highlights compressed.
- **Contrast 1.8× −70:** spread to **0–211** (std **35.5**), with a small pile-up at 0 from the clipped door pixels.
- Tomorrow (Day 04) I will use the histogram itself to choose the curve automatically (equalization and CLAHE).

---

## Operations covered
| Operation | Function |
|-----------|----------|
| Brightness (safe) | `cv2.add(img, β)`, `cv2.subtract(img, β)` |
| Contrast `α·x + β` | `cv2.addWeighted(img, α, zeros, 0, β)` (clips) |
| Contrast (with abs) | `cv2.convertScaleAbs(img, alpha, beta)` |
| Contrast stretching | `cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX)` |
| Gamma correction | lookup table + `cv2.LUT(img, lut)` |
| Negative | `255 - img` |
| Overflow-safe NumPy | `np.clip(img.astype(np.float32) * α + β, 0, 255).astype(np.uint8)` |
| Histogram | `cv2.calcHist` |

## Try it yourself
1. Run it on a dark phone photo. Which looks better: brightness +60, contrast stretch or gamma 0.5? Compare their histograms.
2. Make a slider-free "auto gamma": choose γ so the image mean becomes 128 (`γ = log(128/255) / log(mean/255)`).
3. Build a LUT for a **posterize** effect (only 4 gray levels: `lut = (np.arange(256) // 64) * 85`) and apply it with `cv2.LUT`.
