# Day 11: Geometric Transforms

> **Goal:** move pixels to *new places* (instead of changing their values) with affine and perspective warps, and build a **document scanner** that turns a tilted photo of a page into a flat, top-down scan.

![Day 11 summary](output/day11_summary.png)

---

## What I learned
- A geometric transform is a **matrix that maps every (x, y) to a new (x', y')**. Affine = **2×3** matrix (6 numbers), perspective = **3×3** matrix (8 numbers + a fixed 1).
- Affine (translate, rotate, scale, shear) keeps **straight lines straight and parallel lines parallel**. It is fixed by **3 point pairs**.
- Perspective (a "homography") can make parallel lines **meet**, exactly like a camera looking at a page at an angle. It is fixed by **4 point pairs**.
- OpenCV warps by **inverse mapping**: for each *output* pixel it asks "where in the source do I come from?". That spot is usually **between pixels**, so the value is **interpolated** (nearest, bilinear, cubic).
- Document scanner = Otsu mask (Day 05) → biggest contour + `approxPolyDP` (Day 10) → **4 ordered corners** → `getPerspectiveTransform` → `warpPerspective` → adaptive threshold (Day 05).
- I re-built `getPerspectiveTransform` (an 8×8 linear system) and `warpPerspective` (inverse map + bilinear) in NumPy: same matrix to `2e-16`, and **99.99 %** identical pixels.

## Run
```bash
python Day11_Geometric_Transforms/main.py                 # generated sample photo
python Day11_Geometric_Transforms/main.py my_page.jpg     # your own photo of a page
```
For your own photo, put a light page on a darker table so the Otsu mask can find it. If no big 4-cornered shape is found, the script falls back to `minAreaRect` or the whole image.

---

## Step-by-step results (with micro details)

### 0. Original image
![original](sample.png)

| Property | Value | Meaning |
|---|---|---|
| `img.shape` | `(480, 640, 3)` | 480 rows × 640 columns × 3 channels (BGR) |
| Gray mean | `98.6` | a bright page on a dark desk |
| Page corners (true) | TL (215, 40), TR (455, 75), BR (420, 445), BL (150, 405) | where the 300×420 invoice was placed |

The sample is drawn in code: a flat **300 × 420** invoice (title, table, total, signature, red PAID stamp) is warped with a perspective matrix onto a dark wooden desk. Then a **lamp effect** (bright top-left → 28 % darker bottom-right) and a little noise (σ = 3) are added, so it looks like a real phone photo. The flat invoice is kept as the **ground truth** to score the scanner at the end.

---

### 1. Translation (shift)
![translate](output/translate.png)

```python
M = np.float32([[1, 0, 60],
                [0, 1, 40]])           # x' = x + 60,  y' = y + 40
translated = cv2.warpAffine(img, M, (w, h))
```
- The last column of the 2×3 matrix is the **shift**: `tx = 60`, `ty = 40`.
- Pixel `(100, 100)` = `[40, 51, 69]` is now at `(160, 140)` = `[40, 51, 69]`, the same value. The whole shifted block is **identical** (`True`): pure shifts by whole pixels need no interpolation.
- The uncovered strip on the top and left is filled with black: **16.9 %** of the pixels.
- `cv2.warpAffine` keeps the output size you ask for (`640×480`), so the right and bottom edges fall off.

---

### 2. Rotation + scale
![rotate scale](output/rotate_scale.png)

```python
M = cv2.getRotationMatrix2D(center=(320, 240), angle=30, scale=0.8)
rotated = cv2.warpAffine(img, M, (w, h))
```
- The matrix OpenCV builds:
  ```
  [[ 0.693   0.4     2.297]
   [-0.4     0.693 201.723]]
  ```
- `a = s·cos 30° = 0.8 × 0.866 = 0.693` and `b = s·sin 30° = 0.8 × 0.5 = 0.400`. The last column is chosen so that the **center stays put**: `(320, 240) → (320.0, 240.0)`.
- I wrote the same formula by hand (`my_rotation_matrix`): max difference **0.00e+00**.
- Positive angle = **counter-clockwise**; scale 0.8 makes everything 20 % smaller, so the page fits.

---

### 3. Shear
![shear](output/shear.png)

```python
M = np.float32([[1, 0.3, 0],
                [0, 1,   0]])          # x' = x + 0.3·y
sheared = cv2.warpAffine(img, M, (int(w + 0.3 * h), h))
```
- Each row slides right by `0.3 × y`: the top row moves **0 px**, the bottom row (y = 479) moves **143.7 px**.
- The canvas must grow to `w + k·h = 640 + 0.3 × 480 = 784` px wide, or the bottom-right part would be cut off.
- Rectangles become **parallelograms**, but parallel lines stay parallel: shear is still an affine transform.

---

### 4. Affine from 3 point pairs
![affine 3 points](output/affine_3pt.png)

```python
src = np.float32([[0, 0], [639, 0], [0, 479]])        # red, green, blue dots
dst = np.float32([[60, 90], [570, 20], [120, 430]])
M = cv2.getAffineTransform(src, dst)
aff = cv2.warpAffine(img, M, (w, h))
```
- 3 points give 6 equations → exactly the **6 numbers** of the 2×3 matrix:
  ```
  [[ 0.798  0.125 60. ]
   [-0.11   0.71  90. ]]
  ```
- You cannot choose the 4th corner: affine **forces** `(639, 479) → (630.0, 360.0)`, which is `dst1 + dst2 − dst0 = (570 + 120 − 60, 20 + 430 − 90)`. That is why affine can only make **parallelograms**.

---

### 5. Affine vs perspective (on a square grid)
![affine vs perspective](output/affine_vs_perspective.png)

```python
M_aff = cv2.getAffineTransform(3 corners, 3 new corners)        # 2x3
M_per = cv2.getPerspectiveTransform(4 corners, 4 new corners)   # 3x3
cv2.warpAffine(grid, M_aff, size);  cv2.warpPerspective(grid, M_per, size)
```
| | left edge angle | right edge angle | top length | bottom length |
|---|---|---|---|---|
| Affine | −98.4° | −98.4° | 261.7 px | 261.7 px |
| Perspective | −71.0° | −109.0° | 160.0 px | 360.0 px |

- Affine: left and right edges have the **same angle**, top and bottom the **same length** → still parallel.
- Perspective: the edges lean towards each other and the top is **less than half** the bottom → the grid looks like a road going away from you.
- The difference is the **bottom row** of the 3×3 matrix: `[0, −0.002, 1]`. After multiplying, x and y are **divided by** `0·x − 0.002·y + 1`, so things higher up (small y) get shrunk more. An affine matrix always has `[0, 0, 1]` there.

---

### 6. Micro detail: nearest vs bilinear interpolation
![pixel zoom interpolation](output/pixel_zoom_interpolation.png)

```python
M = cv2.getRotationMatrix2D(center, 15, 1.0)
near = cv2.warpAffine(gray, M, (w, h), flags=cv2.INTER_NEAREST)
lin  = cv2.warpAffine(gray, M, (w, h), flags=cv2.INTER_LINEAR)
```
- The red box marks an **8 × 8** patch at `(x=202, y=182)`, on the letters of "Item" after a 15° rotation.
- **Nearest** copies the single closest source pixel: values jump hard (e.g. row 0: `174, 29, 141, 224`), which makes edges look jagged.
- **Linear** mixes the 4 surrounding pixels: row 0 becomes `133, 64, 140, 218`, softer steps. It also creates **new in-between values**: 55 different values in the patch vs 48 for nearest.
- Right panel: `|nearest − linear|` is **24.3** on average in this edge patch (max **90**), but only **1.96** over the whole image, because flat areas look the same with both methods.

---

### 7. Document scanner, step 1: page mask
![doc mask](output/doc_mask.png)

```python
blur = cv2.GaussianBlur(gray, (5, 5), 0)
t, mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
```
- Otsu picks **t = 129**: the bright page becomes white, the dark desk black.
- Closing (Day 09) fills the dark text holes, so the page is one solid white shape.
- `findContours` finds **1** contour; it covers **31.0 %** of the image.

---

### 8. Document scanner, step 2: 4 ordered corners
![doc corners](output/doc_corners.png)

```python
peri = cv2.arcLength(biggest, True)
approx = cv2.approxPolyDP(biggest, 0.02 * peri, True)    # -> 4 points
corners = order_corners(approx)                          # TL, TR, BR, BL
```
- `approxPolyDP` with ε = 2 % of the **1315 px** perimeter simplifies the outline to **4 corners**.
- Contour points come in any order, so I sort them: **TL** has the smallest `x + y`, **BR** the largest; **TR** has the smallest `y − x`, **BL** the largest.
- Found: TL (215, 40), TR (455, 76), BR (420, 444), BL (150, 404). Error vs the true corners: **0.0, 1.0, 1.0, 1.0 px**.
- Getting the order wrong would flip or twist the scan, so this little step matters a lot.

---

### 9. Document scanner, step 3: perspective warp
![warped](output/warped.png)

```python
out_w = max(|TR - TL|, |BR - BL|)       # 242.7 vs 272.9 -> 273
out_h = max(|BL - TL|, |BR - TR|)       # 369.8 vs 369.7 -> 370
dst = np.float32([[0, 0], [out_w-1, 0], [out_w-1, out_h-1], [0, out_h-1]])
H = cv2.getPerspectiveTransform(corners, dst)
warped = cv2.warpPerspective(img, H, (out_w, out_h))
```
- The output size is estimated from the longest edges: **273 × 370** (true page: 300 × 420, a similar shape: 0.74 vs 0.71 width/height).
- The 3×3 matrix:
  ```
  [[   1.104    0.197 -245.274]
   [  -0.167    1.112   -8.62 ]
   [  -0.       0.       1.   ]]
  ```
- The page is now straight and top-down. But the lamp is still visible: left third mean **198.6**, right third **191.2**.

---

### 10. Document scanner, step 4: clean black-and-white scan
![scanned](output/scanned.png)

```python
scanned = cv2.adaptiveThreshold(cv2.GaussianBlur(wg, (3, 3), 0), 255,
                                cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 25, 12)
clean_border(scanned)      # paint a 3 px margin white
```
- Adaptive threshold (Day 05) compares each pixel with its **own 25 × 25 neighbourhood**, so the uneven light disappears.
- **13.1 %** of the pixels are black ink.
- The outermost pixels mix page and desk, which turned into a dashed black frame; `clean_border` paints a 3 px margin white.

---

### 11. Scan vs ground truth
![scan error](output/scan_error.png)

```python
truth_bw = np.where(truth_gray > 128, 255, 0)        # the flat invoice, black/white
wrong = scan_t != truth_bw                           # scan warped to the same 300x420
```
- **95.36 %** of the pixels agree. Wrong: **5,846** of 126,000.
- Red = extra ink in the scan (**5,600**), blue = missing ink (**246**).
- Almost all errors are a thin red outline around every letter: the scan's strokes are **about 1 px thicker**. The anti-aliased gray edge pixels fall below the local mean − 12 and become black. No text is lost.

---

### 12. Micro detail: one scan pixel, bilinear by hand
![pixel zoom bilinear](output/pixel_zoom_bilinear.png)

```python
u, v, s = np.linalg.inv(H) @ [130, 36, 1];  u, v = u/s, v/s   # (325.34, 89.30)
x0, y0, fx, fy = 325, 89, 0.34, 0.30
value = (1-fx)(1-fy)·I[89,325] + fx(1-fy)·I[89,326] + (1-fx)fy·I[90,325] + fx·fy·I[90,326]
```
- Scan pixel **(130, 36)**, on the "#" of the title, comes from photo position **(325.34, 89.30)**: between 4 pixels (red dot, yellow box).
- Neighbours `109, 188 / 158, 218`, weights `0.462, 0.234 / 0.202, 0.102` (they add up to 1; the closest pixel gets the most).
- `0.462·109 + 0.234·188 + 0.202·158 + 0.102·218 = 148.51 → 149`. `cv2.warpPerspective` gave **149** too.
- The blue dots are where the 3 × 3 neighbouring scan pixels land: a **tilted, slightly stretched grid**. That is the perspective warp seen at pixel level.

---

### 13. From scratch vs OpenCV
```python
my_H = my_perspective_matrix(corners, dst)                 # 8x8 np.linalg.solve
mine, valid = my_warp_perspective(gray, my_H, (273, 370))  # inverse map + bilinear
```
- Each point pair gives 2 equations, `u·(h6·x + h7·y + 1) = h0·x + h1·y + h2` (and the same for v) → 4 pairs = **8 equations, 8 unknowns**.
- My matrix vs `cv2.getPerspectiveTransform`: max difference **2.22e-16** (just float rounding).
- My warp vs `cv2.warpPerspective` over **101,010** pixels: **99.99 %** identical, **100.00 %** within 1 level, max difference **1**.
- The tiny 1-level differences happen because OpenCV rounds the bilinear weights to steps of 1/32 for speed.

---

## Operations covered
| Operation | Function |
|-----------|----------|
| Affine warp (2×3) | `cv2.warpAffine(img, M, (w, h))` |
| Translation / shear | hand-made `np.float32([[1, k, tx], [0, 1, ty]])` |
| Rotation + scale | `cv2.getRotationMatrix2D(center, angle, scale)` |
| Affine from 3 points | `cv2.getAffineTransform(src3, dst3)` |
| Perspective from 4 points | `cv2.getPerspectiveTransform(src4, dst4)` |
| Perspective warp (3×3) | `cv2.warpPerspective(img, H, (w, h))` |
| Transform points only | `cv2.transform`, `cv2.perspectiveTransform` |
| Interpolation | `flags=cv2.INTER_NEAREST / INTER_LINEAR / INTER_CUBIC` |
| Find the page | `cv2.threshold(... THRESH_OTSU)`, `cv2.findContours`, `cv2.approxPolyDP` |
| Clean scan | `cv2.adaptiveThreshold` |
| From scratch | `np.linalg.solve` (homography), inverse mapping + bilinear in NumPy |

## Try it yourself
1. Take a phone photo of a page on a dark table and run the scanner on it. Does `approxPolyDP` find exactly 4 corners? Try ε = 1 % and 5 %.
2. Shuffle the 4 corners before `getPerspectiveTransform` (skip `order_corners`) and look at what happens to the scan.
3. Make the output always A4-shaped: keep `out_w`, but set `out_h = int(out_w * 1.414)`, and compare the score against the ground truth.
