# Day 10: Contours

> **Goal:** find the outline (contour) of every object in a mask, then **draw, measure, classify and count** them. Mini project: a **coin counter** that adds up the money on a table.

![Day 10 summary](output/day10_summary.png)

---

## What I learned
- A **contour** is just a list of `(x, y)` points that walk around the edge of a white object in a 0/255 mask. `cv2.findContours` needs **white objects on a black background**.
- **`RETR_EXTERNAL`** gives only the outer outlines (**17**), **`RETR_TREE`** also gives the holes and a parent/child **hierarchy** (**19** = 17 outer + 2 holes).
- Small contours are usually dust: an **area filter** (`area >= 100`) removed **5 specks** and kept the **12** real objects.
- From one contour you can measure **area, perimeter, centroid, bounding boxes, enclosing circle, circularity and solidity**, and `approxPolyDP` turns it into a polygon so you can count corners (3 = triangle, 4 = rectangle, 6 = hexagon).
- I re-built **area (shoelace formula), perimeter and centroid** in NumPy: they match `cv2.contourArea`, `cv2.arcLength` and `cv2.moments` (differences **0**, **3.8e-06** and **5.7e-14 px**).
- Coin counter: round + no hole = coin, the radius tells the value → **8 coins = 36 Rs**. The washer is round too, but its **hole** (found with the hierarchy) says "not a coin".

## Run
```bash
python Day10_Contours/main.py                 # generated sample image
python Day10_Contours/main.py my_photo.jpg    # your own image
```

---

## Step-by-step results (with micro details)

### 0. Original image
![original](sample.png)

| Property | Value | Meaning |
|---|---|---|
| `img.shape` | `(480, 640, 3)` | 480 rows × 640 columns × 3 channels |
| Gray mean | `94.3` | mostly brown wood (gray ≈ 78) with bright objects |
| Objects | 8 coins, washer, hex nut, eraser, triangle | 12 real objects |
| Dust | 5 tiny white specks (5×5 to 7×7 px) | should **not** be counted |

The sample is a **table top seen from above**, drawn in code: 8 coins in **4 sizes** (radius 22, 28, 34, 40 px = **1, 2, 5, 10 Rs**), silver and gold, each with an embossed rim. There is also a **washer** and a **hex nut** (both have a hole), a rotated pink **eraser**, a green **triangle**, 5 dust specks, wood grain stripes and a little camera noise (σ = 5).

---

### 1. Grayscale and mask
| Gray | Mask (blur + Otsu) |
|---|---|
| ![gray](output/gray.png) | ![mask](output/mask.png) |

```python
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
blur = cv2.GaussianBlur(gray, (5, 5), 0)
t, mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
```
- Otsu (Day 05) picks **t = 127**, between the wood (≈ 78) and the objects (≈ 155–200).
- White pixels: **48,642 (15.83 %)** of the image.
- The 5×5 blur removes the wood-grain noise, so the outlines are smooth instead of jagged.
- The embossed rim on the coins is darker, but still above 127, so the coins are **solid white discs** (no fake holes).

---

### 2. Find contours: EXTERNAL vs TREE
| `RETR_EXTERNAL` (17) | `RETR_TREE` (19, red = holes) |
|---|---|
| ![external](output/contours_external.png) | ![tree](output/contours_tree.png) |

```python
ext,  _    = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
tree, hier = cv2.findContours(mask, cv2.RETR_TREE,     cv2.CHAIN_APPROX_NONE)
cv2.drawContours(vis, ext, -1, (0, 255, 0), 2)      # -1 = draw all of them
```
- `RETR_EXTERNAL` finds **17** outlines: 12 objects + 5 dust specks. Holes are ignored.
- `RETR_TREE` finds **19**: the same 17 outer outlines + **2 holes** (washer and nut).
- Each contour has a hierarchy row **`[next, previous, first_child, parent]`**. The nut's hole is `[-1, -1, -1, 1]`: no next/previous sibling, no child, **parent = contour 1** (the nut). The washer's hole has **parent = contour 17**.
- `-1` in the hierarchy means "none". A contour whose parent is `-1` is an **outer** outline.

---

### 3. Micro detail: a contour is a list of points
![pixel zoom contour](output/pixel_zoom_contour.png)

- The red box is an **8 × 8 patch at (x = 93, y = 338)**, on the top edge of the biggest coin. The numbers are the 0/255 **mask** values.
- The red dots are the **contour points**. They sit **on the outer white pixels**, not between pixels.
- `findContours` starts at the top-left white pixel: the first points of the coin are `(94, 340), (93, 341), (92, 341), (91, 341), (90, 341), (89, 341)`.
- **`CHAIN_APPROX_NONE`** keeps every border pixel: **8 points** in this patch (**226** for the whole coin).
- **`CHAIN_APPROX_SIMPLE`** keeps only the two ends of each straight run: **4 points** here (**112** for the coin). The middle points can be re-drawn with straight lines, so nothing is lost.

---

### 4. Area filter (remove dust)
![area filter](output/area_filter.png)

```python
areas = [cv2.contourArea(c) for c in ext]
objs  = [c for c, a in zip(ext, areas) if a >= 100]
```
- **17 → 12** contours. The 5 removed specks have areas **16, 20, 27, 32 and 36** px² (red boxes).
- The smallest real object (a 1 Rs coin) has area **1,458**, so any limit between ~40 and ~1,400 works. I used **100**.
- Some specks are not perfect squares any more (area 20, 27, 32) because the blur + threshold rounds their corners.
- This is the contour version of Day 09's "opening": throw away anything too small to matter.

---

### 5. Micro detail: why contour area < pixel count
![pixel zoom area](output/pixel_zoom_area.png)

- The red box is a **5 × 5 dust speck at (x = 300, y = 290)**: **25 white pixels**.
- But `cv2.contourArea` says **16**. Why? The contour joins the **centers** of the border pixels, so the polygon is only **4 × 4 = 16**.
- Its 16 points are the border pixels: `(300, 290) … (300, 294) … (304, 294) … (304, 290) …`.
- Shoelace check by hand: corners `(300,290), (300,294), (304,294), (304,290)` → `½·|Σ(xᵢ·yᵢ₊₁ − xᵢ₊₁·yᵢ)| = ½·32 = 16` ✅.
- For big objects the difference is small: the biggest coin has contourArea **4,960** vs **5,074** filled pixels (about 2 %).

---

### 6. Measurements
![measurements](output/measurements.png)

```python
area   = cv2.contourArea(c)
perim  = cv2.arcLength(c, True)                      # True = closed shape
m      = cv2.moments(c);  cx, cy = m["m10"] / m["m00"], m["m01"] / m["m00"]
x, y, w, h        = cv2.boundingRect(c)              # upright box (cyan)
rect              = cv2.minAreaRect(c)               # rotated box (red)
(ex, ey), radius  = cv2.minEnclosingCircle(c)        # enclosing circle (yellow)
```
| # | Object | Area | Perimeter | Centroid | Box w × h | Radius | Circularity | Roundness | Solidity |
|---|---|---|---|---|---|---|---|---|---|
| 3 | 10 Rs coin | 4,911 | 260.5 | (460.0, 95.0) | 79 × 79 | 40.1 | 0.91 | 0.97 | 0.99 |
| 6 | 1 Rs coin | 1,458 | 143.9 | (215.0, 225.0) | 43 × 45 | 22.3 | 0.89 | 0.93 | 0.98 |
| 7 | eraser | 7,583 | 404.6 | (389.5, 234.5) | 142 × 108 | 70.9 | 0.58 | 0.48 | 0.98 |
| 8 | triangle | 4,211 | 314.8 | (588.3, 256.8) | 84 × 100 | 59.0 | 0.53 | 0.38 | 0.98 |
| 11 | hex nut | 7,835 | 343.9 | (439.8, 389.6) | 109 × 96 | 54.9 | 0.83 | 0.83 | 0.99 |

- **Circularity** = `4π·area / perimeter²` (1.0 = perfect circle). Coin #3: `4π·4911 / 260.5² = 0.91`.
- **Roundness** = `area / (π·radius²)`: how much of the enclosing circle is filled. Coin #3: `4911 / (π·40.1²) = 0.97`; triangle only **0.38**.
- **Solidity** = `area / convex hull area`: 0.97–0.99 for every object, because none of them have dents.
- The eraser is rotated 25°, so its **upright** box (142 × 108) is much bigger than its **rotated** box (≈ 130 × 60).
- Circularity is only 0.89 for a perfect digital circle (the staircase edge makes the perimeter too long). Roundness (0.93–0.97) separates circles from the hexagon (0.83) much better, so the classifier uses it.

---

### 7. Shape classification
![shapes](output/shapes_labeled.png)

```python
approx = cv2.approxPolyDP(c, 0.02 * perim, True)    # simplify to a polygon
if roundness > 0.9:        label = "washer" if has_hole else "circle"
elif len(approx) == 3:     label = "triangle"
elif len(approx) == 4:     label = "rectangle"      # "square" if w ≈ h
elif len(approx) == 6:     label = "hexagon"
```
- Red dots are the polygon corners. Triangle → **3**, eraser → **4**, nut → **6** vertices.
- Circles give **8 or 10** vertices: a circle has no real corners, so the vertex count is not reliable. That is why circles are checked first, by roundness (**0.93–0.97** > 0.9).
- The washer has roundness **0.97** like a coin, but it has a hole, so it is labelled **washer**.
- All **12** objects are labelled correctly.

---

### 8. approxPolyDP: the epsilon value
![approx epsilon](output/approx_epsilon.png)

```python
cv2.approxPolyDP(c, eps * cv2.arcLength(c, True), True)   # eps = 0.005, 0.02, 0.05, 0.1
```
| eps × perimeter | 0.005 | 0.02 | 0.05 | 0.1 |
|---|---|---|---|---|
| Coin (P = 264.9) | 16 | 8 | 4 | 4 |
| Nut (P = 343.9) | 8 | **6** ✅ | 6 | 4 |

- **Epsilon** = the maximum distance (in px) the polygon may move away from the real outline.
- Too **small** (0.005): the nut gets **8** corners (extra corners on the staircase edges).
- Too **big** (0.1 = 34.4 px): the nut collapses to **4** corners and the coin to a diamond.
- **2 %** of the perimeter is the usual starting point: it gives the nut exactly **6** corners.

---

### 9. CHAIN_APPROX_NONE vs SIMPLE
![chain approx](output/chain_approx.png)

```python
cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)     # every border pixel
cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)   # only corners of runs
```
- All contours: **2,634 → 1,458 points (44.6 % fewer)** with SIMPLE.
- Coin: **226 → 112**. Its top, bottom, left and right edges have long flat runs that compress well.
- Eraser: only **340 → 315**, because it is rotated: its edges are staircases with very short runs.
- The area does not change: **4,960** with both. Use SIMPLE to save memory, NONE when you need every pixel.

---

### 10. Coin counter
![coin counter](output/coin_counter.png)

```python
if label == "circle":                               # round AND no hole
    (ex, ey), r = cv2.minEnclosingCircle(c)
    size  = min(COIN_SIZES, key=lambda s: abs(s - r))  # nearest known radius
    total += COIN_SIZES[size]                       # {22: 1, 28: 2, 34: 5, 40: 10}
```
| Measured radius | Nearest size | Value | Count |
|---|---|---|---|
| 22.3, 22.3 | 22 px | 1 Rs | 2 |
| 28.0, 28.1 | 28 px | 2 Rs | 2 |
| 34.3, 34.3 | 34 px | 5 Rs | 2 |
| 40.1, 40.5 | 40 px | 10 Rs | 2 |

- **8 coins = 36 Rs** (`2·1 + 2·2 + 2·5 + 2·10`).
- Measured radii are within **0.5 px** of the drawn ones, so the nearest-size rule never gets confused (sizes are 6 px apart).
- The washer, eraser, triangle and nut are drawn in red as **"not a coin"**.
- ⚠️ The sizes are in **pixels**, so for your own photo you must change `COIN_SIZES` (they depend on the camera distance).

---

### 11. From scratch (NumPy) vs OpenCV
```python
def my_area(pts):        # shoelace formula
    x, y = pts[:, 0], pts[:, 1]
    return 0.5 * abs(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))

def my_perimeter(pts):   # sum of edge lengths, including the closing edge
    d = np.diff(np.vstack([pts, pts[:1]]), axis=0)
    return np.sum(np.hypot(d[:, 0], d[:, 1]))
```
| Measure | NumPy | OpenCV | Max difference |
|---|---|---|---|
| Area | shoelace formula | `cv2.contourArea` | **0** (17 contours) |
| Perimeter | sum of edge lengths | `cv2.arcLength` | **3.78e-06** (float rounding) |
| Centroid | polygon centroid `Cx = Σ(xᵢ+xᵢ₊₁)·crossᵢ / 6A` | `cv2.moments` | **5.68e-14 px** |

- So OpenCV's contour measurements are **plain polygon geometry** on the contour points, nothing magic.
- Diagonal steps count as **√2 ≈ 1.414** in the perimeter, straight steps as **1**.

---

## Operations covered
| Operation | Function |
|-----------|----------|
| Mask | `cv2.GaussianBlur`, `cv2.threshold(..., THRESH_OTSU)` |
| Find contours | `cv2.findContours(mask, mode, method)` |
| Retrieval modes | `cv2.RETR_EXTERNAL`, `cv2.RETR_TREE` (+ hierarchy) |
| Point storage | `cv2.CHAIN_APPROX_NONE`, `cv2.CHAIN_APPROX_SIMPLE` |
| Draw | `cv2.drawContours` |
| Area / perimeter | `cv2.contourArea`, `cv2.arcLength` |
| Centroid | `cv2.moments` |
| Boxes / circle | `cv2.boundingRect`, `cv2.minAreaRect`, `cv2.boxPoints`, `cv2.minEnclosingCircle` |
| Convex hull | `cv2.convexHull` |
| Polygon | `cv2.approxPolyDP` |
| From scratch | shoelace area, edge-sum perimeter, polygon centroid (NumPy) |

## Try it yourself
1. Put some real coins on a dark cloth, take a photo from straight above, and run the script on it. Measure your coins' radii from the console and update `COIN_SIZES`.
2. Draw two coins that **touch** in `make_sample_image`. The counter sees one big blob: fix it with the Day 09 trick (a big opening) or with `cv2.distanceTransform`.
3. Add a 5-pointed star and use **solidity** (`area / hull area`) to recognise it: a star has big dents, so its solidity is much lower than 0.98.
