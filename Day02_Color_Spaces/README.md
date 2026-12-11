# Day 02: Pixels & Color Spaces

> **Goal:** learn that one color can be written in different ways (BGR, HSV, LAB), and use HSV to find objects by their color, even when they are in shadow.

![Day 02 summary](output/day02_summary.png)

---

## What I learned
- **BGR mixes color and brightness together.** A red ball in shadow has completely different B, G, R numbers from the same ball in light.
- **HSV separates them:** **H**ue = which color, **S**aturation = how pure/strong, **V**alue = how bright. A shadow mostly changes only V.
- In OpenCV (8-bit), **hue goes 0–179** (degrees ÷ 2), and S and V go 0–255.
- **Red sits at both ends of the hue circle** (near 0 *and* near 179), so a red mask needs **two ranges**.
- **LAB** splits lightness (L) from two color axes: **a** (green → red) and **b** (blue → yellow).
- Hue means nothing for grayish pixels (low S), so always add a **minimum saturation** to color masks.

## Run
```bash
python Day02_Color_Spaces/main.py                 # generated sample image
python Day02_Color_Spaces/main.py my_photo.jpg    # your own image
```

---

## Step-by-step results (with micro details)

### 0. Original image
![original](sample.png)

| Property | Value | Meaning |
|---|---|---|
| `img.shape` | `(420, 640, 3)` | 420 rows × 640 columns × 3 channels (B, G, R) |
| Objects | 2 red balls, 1 yellow square, 1 green triangle, 1 blue ball | what we want to find by color |
| Lighting | 100% brightness on the left → 40% on the right | a fake **shadow** to make the task harder |
| Noise | small random noise (σ = 4) | like a real camera, so values are not perfectly flat |

The two red balls are the same kind of red, but the right one sits in the shadow. That is the whole challenge of today.

---

### 1. Micro detail: the same pixels in BGR and HSV
![pixel zoom](output/pixel_zoom_hsv.png)

- **Top left:** the red box marks an **8 × 8 patch** at `(x=461, y=296)`, on the left edge of the red ball **in shadow**.
- **Top right:** every pixel's `R, G, B`. The ball pixels have **R ≈ 120** only, far below the "bright red" you might expect.
- **Bottom left:** the same pixels as `H, S, V`. The ball pixels have **H = 1–5 or 178–179** (red) and **S ≈ 196–228** (very pure), while the table has **S ≈ 7–57** (grayish).
- **Bottom right:** the two masks for each pixel. Top number = HSV mask (`255` on the ball), bottom number = naive BGR mask (`0` everywhere: it misses the ball).
- Worked example, bottom-right pixel `B,G,R = (24, 27, 121)`:
  - `V = max = 121`
  - `S = (max − min) / max × 255 = (121 − 24) / 121 × 255 = 204`
  - `H = 60° × (G − B) / (max − min) = 60 × 3 / 97 = 1.86°` → OpenCV stores `1.86 / 2 ≈ 1` → **H = 1**. Matches `(1, 204, 121)`.

```python
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
print(hsv[303, 468])    # -> [  1 204 121]  (H, S, V)
```

---

### 2. HSV: Hue
![hue](output/hsv_hue.png)

```python
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
H, S, V = cv2.split(hsv)
```
- Range here: **0 → 179** (mean 52.3). Shown as gray: dark = small hue, bright = big hue.
- The lit red ball is **bright** (H ≈ 177) but the shadow red ball is **black** (H ≈ 2). Both are red: the hue circle wraps around.
- The shadow ball looks "speckled" because noise pushes some pixels from 0 over to 179.
- The background is noisy: gray pixels have no real hue, so tiny noise changes it a lot.

---

### 3. HSV: Saturation
![saturation](output/hsv_saturation.png)

- Range **0 → 255**, mean **59.5**.
- All five objects are **bright** (pure colors). The table is **dark** (grayish, S < 60).
- Both red balls look the **same**: saturation barely changes in shadow (**221 → 216**).
- This is why masks use `S >= 100`: it throws away the whole gray table in one step.

---

### 4. HSV: Value
![value](output/hsv_value.png)

- Range **67 → 216**, mean **138.2**. `V = max(B, G, R)`.
- This channel carries the **shadow**: bright on the left, dark on the right.
- The red ball's V drops from **193 → 110** in the shadow. Only V changes a lot, so we keep the V limit low (`V >= 40`).

---

### 5. LAB channels
| L (lightness) | a (green → red) | b (blue → yellow) |
|---|---|---|
| ![L](output/lab_L.png) | ![a](output/lab_a.png) | ![b](output/lab_b.png) |

```python
lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
L, A, B = cv2.split(lab)
```
- **L** (38 → 207, mean 135.4) is close to "grayscale": it shows the shadow, like V.
- **a** (81 → 197): **red objects are bright**, the **green triangle is dark**, neutral gray = 128.
- **b** (88 → 197): the **yellow square is bright**, the **blue ball is dark**.
- LAB is built to match how humans see color differences, so it is popular for color comparison and white balance.

---

### 6. Hue only (S and V forced to 255)
![hue colorized](output/hue_colorized.png)

```python
hue_only = cv2.cvtColor(cv2.merge([H, full_255, full_255]), cv2.COLOR_HSV2BGR)
```
- Keeps only "which color" and removes brightness and grayness.
- Now **both red balls look equally red**: the shadow is gone!
- The table becomes noisy yellow-green: its true hue is about 45 (greenish gray), but with S so low the hue is unreliable.

---

### 7. Red mask: naive BGR rule
![naive mask](output/mask_red_naive_bgr.png)

```python
mask_rgb = (r > 150) & (g < 100) & (b < 100)
```
- Finds **11,289 pixels → 1 object**. Only the lit ball.
- The shadow ball has mean `R = 110`, below 150, so it is **missed completely**.
- Lowering 150 to fix this would start catching other dark colors. BGR rules break when lighting changes.

---

### 8. Red mask: HSV range
![hsv mask](output/mask_red_hsv.png)

```python
mask = cv2.inRange(hsv, (0, 100, 40), (10, 255, 255)) | \
       cv2.inRange(hsv, (170, 100, 40), (179, 255, 255))
```
- Finds **20,766 pixels → 2 objects** (areas **11,289** and **9,477**).
- Two `inRange` calls are joined with `|` (OR) because red is at **both ends** of the hue range.
- The lit ball area (11,289) is exactly the same as the BGR mask: HSV did not lose anything, it only added the shadow ball.

---

### 9. Red objects extracted
![red objects](output/red_objects.png)

```python
red_objects = cv2.bitwise_and(img, img, mask=mask)
```
- Keeps the original pixel wherever the mask is 255, and sets everything else to black (0).
- You can see the shadow ball is really dark red: mean `B,G,R = (17, 23, 110)` vs lit `(43, 26, 193)`.

---

### 10. Lit vs shadow: why HSV wins
![lit vs shadow](output/lit_vs_shadow.png)

| | B, G, R | H, S, V |
|---|---|---|
| Lit red ball (left) | `(43, 26, 193)` | `(177, 221, 193)` |
| Shadow red ball (right) | `(17, 23, 110)` | `(2, 216, 110)` |

- In RGB, **R drops by 83** and B drops by 26: the whole color "moves".
- In HSV, **S changes by only 5** and **V carries the shadow** (193 → 110, same numbers as R).
- Hue 177 vs 2 *looks* far apart, but on the circle 177 → 179 → 0 → 2 is only **5 steps**.

---

### 11. Hue histogram
![hue histogram](output/hue_histogram.png)

```python
colorful = (S >= 100) & (V >= 40)
hist = np.bincount(H[colorful], minlength=180)
```
- Gray bars = all pixels. Black bars = only colorful pixels (S ≥ 100, V ≥ 40).
- The table makes a huge gray hill around **H = 45** (spike **8,988 px**). The Y-axis is capped so the objects stay visible.
- Black peaks sit neatly inside the shaded bands: **red at ~2 and ~177**, yellow at ~27, green at ~62, blue at ~105.
- A histogram like this is the easiest way to **choose hue ranges** for your own images.

---

### 12. Color segmentation (every pixel labeled)
![segmentation](output/color_segmentation.png)

```python
for name, ranges in COLOR_RANGES.items():
    m = hue_mask(hsv, ranges)
    segmented[m > 0] = DISPLAY_COLOR[name]
```

| Color | Hue range | Pixels | Objects |
|---|---|---|---|
| red | 0–10 and 170–179 | 20,766 | 2 |
| yellow | 20–35 | 10,201 | 1 |
| green | 40–85 | 7,991 | 1 |
| blue | 95–130 | 7,845 | 1 |

- Dark gray = "no strong color" (the table).
- All **5 objects** are found with the right color, including the one in shadow.

---

### 13. From scratch: BGR → HSV with NumPy
```python
v = max(b, g, r);   s = (v - min) / v * 255
h = 60 * (g - b) / (v - min)        # if v == r   (and similar for g, b)
h = round(h / 2) % 180              # degrees -> OpenCV units
```
- Compared with `cv2.cvtColor` on all 268,800 pixels:
  - max difference: **H = 1, S = 1, V = 0**
  - **95.37%** of pixels are identical in all 3 channels, **100%** are within 1.
- The tiny 1-step differences come from rounding (OpenCV uses a slightly different rounding inside).

---

## Operations covered
| Operation | Function |
|-----------|----------|
| BGR → HSV / LAB | `cv2.cvtColor(img, cv2.COLOR_BGR2HSV / COLOR_BGR2LAB)` |
| HSV → BGR | `cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)` |
| Split / merge channels | `cv2.split`, `cv2.merge` |
| Range mask | `cv2.inRange(hsv, lower, upper)` |
| Combine masks | `mask1 \| mask2`, `cv2.bitwise_or` |
| Apply mask | `cv2.bitwise_and(img, img, mask=mask)` |
| Count objects | `cv2.connectedComponentsWithStats` |
| Mean inside a mask | `cv2.mean(img, mask=mask)` |

## Try it yourself
1. Change the mask to find only the **blue** ball (hue 95–130), then try it on a photo of the sky.
2. Run it on a photo with fruit and look at `hue_histogram.png` to pick the hue range for an orange or a banana.
3. Build the red mask using the **LAB `a` channel** instead (e.g. `a > 150`) and compare its pixel count with the HSV mask.
