# Day 09: Morphology

> **Goal:** clean up black & white masks with the four basic morphological operations: **erosion, dilation, opening and closing**.

![Day 09 summary](output/day09_summary.png)

---

## What I learned
- Morphology works on **binary masks** (0 = background, 255 = object). It looks at every pixel's **neighbourhood**, chosen by a small **kernel** (structuring element).
- **Erosion = minimum** of the neighbourhood → white shrinks. **Dilation = maximum** → white grows. I re-built both in NumPy and they match OpenCV with **0 different pixels**.
- **Opening = erode, then dilate** → removes white specks smaller than the kernel. **Closing = dilate, then erode** → fills black holes and thin cracks.
- **Open + close together** turned a mask with **1,256 wrong pixels and 258 objects** into one with only **33 wrong pixels and the correct 11 objects**.
- **Top-hat** shows what opening removed, **black-hat** shows what closing filled, and **gradient** (dilate − erode) gives the outline.
- A **bigger kernel** has a stronger effect: a 7×7 opening cuts a thin bridge, so two touching circles become two separate objects (11 → 12).

## Run
```bash
python Day09_Morphology/main.py                 # generated sample image
python Day09_Morphology/main.py my_photo.jpg    # your own image
```

---

## Step-by-step results (with micro details)

### 0. Original image
![original](sample.png)

| Property | Value | Meaning |
|---|---|---|
| `img.shape` | `(480, 640, 3)` | 480 rows × 640 columns × 3 channels |
| Gray mean | `79.5` | mostly dark background (gray 40) with bright shapes (gray 200) |
| Clean truth | `11 objects, 24.97 % white` | the "perfect" mask the sample was made from |

The sample is a **"noisy scan"** generated in code: a circle, a rectangle, a ring, two circles joined by a **4 px bridge**, the word **MORPH**, a triangle and a square. Then it is damaged on purpose:
- **250 white specks** (1×1 or 2×2 px, "salt") on the background,
- **150 black holes** (1×1 or 2×2 px, "pepper") inside the shapes,
- a **2 px wide crack** that cuts the rectangle into two pieces,
- camera noise (σ = 8).

Because we know the clean truth, we can count exactly how many pixels each step gets wrong.

---

### 1. Grayscale and Otsu mask
| Gray | Otsu mask |
|---|---|
| ![gray](output/gray.png) | ![mask](output/mask_otsu.png) |

```python
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
t, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
```
- Otsu (Day 05) picks **t = 76**. The mask has only two values: `[0, 255]`.
- White pixels: **76,642 (24.95 %)**, almost the same as the truth, but they are in the **wrong places**: **1,256 wrong pixels**.
- `cv2.connectedComponents` counts **258 objects** instead of 11: every speck counts as an object, and the crack splits the rectangle in two.
- Morphology treats **white as the object**. If your mask is mostly white, the script inverts it first.

---

### 2. Micro detail: erosion and dilation, pixel by pixel
![pixel zoom erode dilate](output/pixel_zoom_erode_dilate.png)

- The red box is an **8 × 8 patch at (x = 248, y = 48)**, right on the top-left corner of the rectangle.
- The kernel is **3 × 3, all 1s**: every pixel looks at itself and its 8 neighbours.
- **Erosion (min):** a pixel stays 255 only if **all 9** values are 255. The outer row and column of the corner turn 0. White pixels in the patch: **36 → 25**.
- **Dilation (max):** a pixel becomes 255 if **any** of the 9 values is 255. The corner grows by one pixel. White pixels: **36 → 49**.
- Worked example: pixel at row 2, col 2 (the corner) has neighbours `0 0 0 / 0 255 255 / 0 255 255` → min = **0** (erosion), max = **255** (dilation).

---

### 3. Erosion and dilation (3×3)
| Eroded | Dilated |
|---|---|
| ![eroded](output/eroded.png) | ![dilated](output/dilated.png) |

```python
k3 = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))   # = np.ones((3, 3), np.uint8)
eroded  = cv2.erode(mask, k3)
dilated = cv2.dilate(mask, k3)
```
- **Erosion:** white **24.95 % → 22.61 %**. All the tiny specks disappear (objects **258 → 12**), but the black holes **grow** and every shape gets 1 px thinner.
- **Dilation:** white **24.95 % → 27.55 %**. The holes and the crack are filled, but the specks **grow** too (still **253** objects).
- Each one alone makes things worse: **7,243** and **7,910** wrong pixels (vs 1,256 before). They are only useful as a **pair**, which is what opening and closing are.

---

### 4. Structuring elements (kernel shapes)
![structuring elements](output/structuring_elements.png)

```python
cv2.getStructuringElement(cv2.MORPH_RECT,    (7, 7))   # 49 ones
cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))   # 33 ones
cv2.getStructuringElement(cv2.MORPH_CROSS,   (7, 7))   # 13 ones
```
- The kernel is a small grid of **0s and 1s**. Only the positions with a **1** count as neighbours.
- **Dilating a single white pixel** "stamps" the kernel shape (bottom row). That is a nice way to see what dilation does: it puts a copy of the kernel on every white pixel.
- **Rect** keeps sharp corners, **ellipse** rounds them (good for round objects), **cross** only looks up/down/left/right.

---

### 5. Kernel size effect
![kernel size effect](output/kernel_size_effect.png)

```python
k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (s, s))   # s = 3, 9, 15
```
| Kernel | Erode → white | Dilate → white |
|---|---|---|
| 3×3 | 23.11 % | 26.91 % |
| 9×9 | 16.34 % | 35.59 % |
| 15×15 | 9.79 % | 46.86 % |

- Starting point: **24.95 %** white. Bigger kernel = more pixels change.
- With **15×15** erosion the word **MORPH disappears** completely: its strokes are only 13 px thick, thinner than the kernel.
- With **15×15** dilation every speck becomes a big blob and the letters melt together.
- Rule: pick a kernel **bigger than the noise** but **smaller than the real details**.

---

### 6. Opening and closing
| Opened (erode → dilate) | Closed (dilate → erode) |
|---|---|
| ![opened](output/opened.png) | ![closed](output/closed.png) |

```python
opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  k3)
closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k3)
```
- **Opening:** the erosion deletes the specks, then the dilation grows the shapes back to their size. Objects **258 → 12**, wrong pixels **1,256 → 684**. The holes are still there.
- **Closing:** the dilation fills the holes and the crack, then the erosion shrinks the shapes back. Wrong pixels **1,256 → 617**, but the specks remain (**256** objects).
- Unlike plain erosion/dilation, the shapes keep (almost) their **original size**: white is 24.75 % and 25.17 %, close to 24.95 %.

---

### 7. Micro detail: a speck removed, a hole filled
![pixel zoom open close](output/pixel_zoom_open_close.png)

- **Top (opening):** patch at **(x = 344, y = 237)**, a 2×2 white speck on the background. White pixels **4 → 0**.
  - Why? A 3×3 window never fits fully inside a 2×2 speck, so erosion removes all 4 pixels. Nothing is left for dilation to grow back.
- **Bottom (closing):** patch at **(x = 321, y = 174)**, a 2×2 black hole inside the rectangle. White pixels **60 → 64**.
  - Why? Dilation fills the hole from its white neighbours. The erosion afterwards can't bring it back, because now the whole 3×3 window is white.
- Rule: **opening deletes white things smaller than the kernel, closing fills black things smaller than the kernel.**

---

### 8. Cleaned mask: open + close (and the other order)
| Open → Close | Close → Open |
|---|---|
| ![cleaned open close](output/cleaned_open_close.png) | ![cleaned close open](output/cleaned_close_open.png) |

```python
cleaned = cv2.morphologyEx(cv2.morphologyEx(mask, cv2.MORPH_OPEN, k3), cv2.MORPH_CLOSE, k3)
```
- Both steps together: wrong pixels **1,256 → 33** (a **97 %** reduction) and objects **258 → 11**, exactly the truth.
- White **24.97 %**, the same as the clean truth.
- The crack is gone, so the rectangle is one object again.
- Here both orders give the same result (**33** wrong) because the specks and holes are far apart. With specks touching a shape, the order can matter: try it!
- The 33 leftover pixels are all on edges: single-pixel tips of the circles (e.g. the top of the big circle at x = 120, y = 50) that are too thin for the 3×3 kernel. Running open + close on the **perfect** truth mask removes the same 33 pixels, so the noise itself is 100 % fixed.

---

### 9. Morphological gradient (outline)
![morph gradient](output/morph_gradient.png)

```python
gradient = cv2.morphologyEx(cleaned, cv2.MORPH_GRADIENT, k3)   # dilate - erode
```
- Dilated minus eroded = a band about **2 px** wide around every edge: **9,648 white pixels (3.14 %)**.
- It is a simple edge detector for masks (compare to Canny on Day 08).
- Look at the bridge between the two circles: its outline is drawn as two parallel lines.

---

### 10. Top-hat and black-hat
| Top-hat (mask − opened) | Black-hat (closed − mask) |
|---|---|
| ![top hat](output/top_hat.png) | ![black hat](output/black_hat.png) |

```python
top_hat   = cv2.morphologyEx(mask, cv2.MORPH_TOPHAT,   k3)
black_hat = cv2.morphologyEx(mask, cv2.MORPH_BLACKHAT, k3)
```
- **Top-hat = exactly what opening removed**: **610 pixels**, the white specks.
- **Black-hat = exactly what closing filled**: **691 pixels**, the black holes plus the 2 px crack (the vertical line).
- These are useful to **find** small bright or dark details, e.g. dust on a scan or small text on an uneven background.

---

### 11. Separating touching objects with a bigger opening
| Opened 7×7 ellipse | Labels after cleaning | Labels after 7×7 opening |
|---|---|---|
| ![separated](output/separated_big_open.png) | ![labels cleaned](output/labels_cleaned.png) | ![labels separated](output/labels_separated.png) |

```python
k_big = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
separated = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, k_big)
n, labels = cv2.connectedComponents(separated)        # n - 1 objects
```
- The bridge is only **4 px** thick, thinner than the 7×7 kernel, so the opening **cuts it**. Objects **11 → 12**: the two circles are now separate (different colors in the label image).
- The letters survive because their strokes (13 px) are thicker than 7 px.
- Cost: corners get rounded, white **24.97 % → 24.85 %**, and there are **406** wrong pixels vs the truth (the bridge itself and the rounded corners).
- This trick is the first step of the coin counter on **Day 10**.

---

### 12. Cleanup scores
![cleanup scores](output/cleanup_scores.png)

| Step | Objects | Wrong pixels |
|---|---|---|
| Otsu mask | 258 | 1,256 |
| Opened 3×3 | 12 | 684 |
| Closed 3×3 | 256 | 617 |
| **Open + close** | **11** | **33** |
| Opened 7×7 | 12 | 406 |

- **Opening** fixes the **object count**, **closing** fixes the **holes**. You need both.

---

### 13. From scratch: erosion and dilation in NumPy
```python
def my_morph(mask, kernel, op):
    pad_val = 255 if op == "erode" else 0           # border value that can never win
    padded = np.pad(mask, kh // 2, constant_values=pad_val)
    windows = np.lib.stride_tricks.sliding_window_view(padded, kernel.shape)
    values = windows[..., kernel.astype(bool)]      # only the kernel's 1s
    return values.min(-1) if op == "erode" else values.max(-1)
```
| Test | Pixels different from OpenCV |
|---|---|
| erode, 3×3 rect | 0 |
| dilate, 3×3 rect | 0 |
| erode, 5×5 ellipse | 0 |
| dilate, 5×5 ellipse | 0 |
| opening (my erode → my dilate) vs `MORPH_OPEN` | 0 |

- Erosion really is just a **minimum filter** and dilation a **maximum filter** over the kernel's 1s.
- The border is padded with 255 for erosion and 0 for dilation, so the image edge never changes the result. That is also what OpenCV does by default.

---

## Operations covered
| Operation | Function |
|-----------|----------|
| Binary mask | `cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)` |
| Kernel | `cv2.getStructuringElement(cv2.MORPH_RECT / MORPH_ELLIPSE / MORPH_CROSS, (k, k))` |
| Erosion / dilation | `cv2.erode(mask, k)`, `cv2.dilate(mask, k)` |
| Opening / closing | `cv2.morphologyEx(mask, cv2.MORPH_OPEN / MORPH_CLOSE, k)` |
| Gradient | `cv2.morphologyEx(mask, cv2.MORPH_GRADIENT, k)` |
| Top-hat / black-hat | `cv2.morphologyEx(mask, cv2.MORPH_TOPHAT / MORPH_BLACKHAT, k)` |
| Count objects | `cv2.connectedComponents(mask)` |
| From scratch | `np.lib.stride_tricks.sliding_window_view` + `min` / `max` |

## Try it yourself
1. Use `cv2.erode(mask, k3, iterations=3)` and compare it with one erosion using a 7×7 kernel. Are they the same?
2. Change `N_SALT` to 2000 and see how many wrong pixels are left after open + close. Does a 5×5 kernel do better?
3. Photograph some handwriting, run the script on it, and use closing to join broken letter strokes.
