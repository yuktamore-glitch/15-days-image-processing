# Day 01: Image Basics

> **Goal:** understand what an image *really* is inside a computer, and do the basic operations every image processing project needs.

![Day 01 summary](output/day01_summary.png)

---

## What I learned
- An image is just a **NumPy array**: `(height, width, channels)` of `uint8` numbers from **0 (dark) to 255 (bright)**.
- **OpenCV loads images as BGR**, not RGB. Convert before showing with Matplotlib.
- Cropping is plain array slicing: `img[y1:y2, x1:x2]` (**rows (y) first, then columns (x)**).
- Slicing shares memory. Use `.copy()` before editing.
- Grayscale = 1 channel; color = 3 channels (B, G, R).

## Run
```bash
python Day01_Image_Basics/main.py                 # generated sample image
python Day01_Image_Basics/main.py my_photo.jpg    # your own image
```

---

## Step-by-step results (with micro details)

### 0. Original image
![original](sample.png)

| Property | Value | Meaning |
|---|---|---|
| `img.shape` | `(420, 640, 3)` | 420 rows (height) × 640 columns (width) × 3 color channels |
| `img.dtype` | `uint8` | each value is an unsigned 8-bit integer → range **0–255** |
| Total pixels | `268,800` | 420 × 640 |
| Memory | `787.5 KB` | 268,800 pixels × 3 bytes |
| Center pixel `img[210, 320]` | `(127, 127, 127)` | B, G, R values. Equal values = a gray color |

The sample is generated in code (no download needed): a blue→red gradient across, a green gradient down, a white circle, a black square and text.

---

### 1. Micro detail: an image is a grid of numbers
![pixel zoom](output/pixel_zoom.png)

- **Left:** the red box marks a tiny **8 × 8 patch** on the edge of the white circle.
- **Middle:** the same patch zoomed in. Every square is **one pixel**, with its `R, G, B` values written inside.
  - White pixels = `(255, 255, 255)`. All channels are at maximum.
  - The bluish-gray background ≈ `(100, 127, 154)`. A mix of medium red, green and blue.
- **Right:** the grayscale version. Each pixel now has **one number** instead of three.
  - Formula OpenCV uses: `Gray = 0.299·R + 0.587·G + 0.114·B`.
  - Example: `0.299·100 + 0.587·127 + 0.114·154 ≈ 122`, which matches the patch.
- Notice the **edge of the circle is a staircase**. Curves are made of square pixels.

```python
patch = img[y:y+8, x:x+8]      # 8x8x3 array of numbers
print(img[206, 245])           # -> [255 255 255]  (B, G, R)
```

---

### 2. Grayscale
![gray](output/gray.png)

```python
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
```
- Shape goes from `(420, 640, 3)` → **`(420, 640)`**: the channel dimension disappears.
- **3× less memory**. Most algorithms (edges, thresholding, contours) work on grayscale.
- Green counts the most (0.587) because human eyes are most sensitive to green.

---

### 3. Resize (half size)
![resized](output/resized_half.png)

```python
small = cv2.resize(img, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
```
- `640×420` → **`320×210`**. Note: `cv2.resize` takes **(width, height)**, but `.shape` gives **(height, width)**.
- Pixel count drops 4× (half width × half height).
- `INTER_AREA` averages groups of pixels → best for **shrinking**. Use `INTER_LINEAR` / `INTER_CUBIC` for **enlarging**.

---

### 4. Crop (center)
![crop](output/crop_center.png)

```python
crop = img[h//4 : 3*h//4, w//4 : 3*w//4]   # rows 105–315, cols 160–480
```
- Cropping needs no function. It is **NumPy slicing**.
- Result is `320×210`: the middle half of the image in each direction.
- ⚠️ `crop` is a **view**: editing it also changes `img`. Use `crop.copy()` to be safe.

---

### 5. Rotate 30°
![rotated](output/rotated_30.png)

```python
M = cv2.getRotationMatrix2D(center, 30, 1.0)   # 2x3 matrix
rotated = cv2.warpAffine(img, M, (new_w, new_h))
```
- The output canvas grows to **`764×683`** so the corners are not cut off.
  - `new_w = h·|sin θ| + w·|cos θ|`, `new_h = h·|cos θ| + w·|sin θ|`
- Empty areas are filled with a dark gray `(40, 40, 40)` border.
- Positive angle = **counter-clockwise** in OpenCV.

---

### 6. Flip horizontal (mirror)
![flipped](output/flipped_horizontal.png)

```python
cv2.flip(img, 1)   # 1 = horizontal, 0 = vertical, -1 = both
```
- Pixel at column `x` moves to column `w - 1 - x`. The text becomes mirrored.
- Same as `img[:, ::-1]` in NumPy.
- Values are only moved, never changed, so the mean stays **137.4**.

---

### 7. Direct pixel edits
![pixel edits](output/pixel_edits.png)

```python
edited = img.copy()
edited[20:80, 20:200] = (0, 255, 255)        # yellow bar (B=0, G=255, R=255)
edited[h-100:h-20, w-180:w-20] //= 3         # darken bottom-right region
```
- You can **assign a color to a whole region** in one line.
- Yellow in BGR is `(0, 255, 255)`, **not** `(255, 255, 0)` (that would be cyan!).
- `//= 3` divides every value in the region by 3 → the area becomes darker.

---

### 8. Inverted (negative)
![inverted](output/inverted.png)

```python
inverted = 255 - img
```
- Every value `v` becomes `255 - v`: white ↔ black, blue ↔ yellow, red ↔ cyan.
- Mean brightness goes from **137.4 → 117.6** (because 255 − 137.4 = 117.6).
- Used in medical images (X-rays) and to make dark details easier to see.

---

### 9. Color channels split
| Blue | Green | Red |
|---|---|---|
| ![b](output/channel_blue.png) | ![g](output/channel_green.png) | ![r](output/channel_red.png) |

```python
b, g, r = cv2.split(img)    # each is a (420, 640) grayscale image
```
- Each channel is shown as grayscale: **bright = a lot of that color**.
- Blue is bright on the **left**, red on the **right**, green at the **bottom**, exactly how the gradient was built.
- The white circle is bright in **all three** (white = 255, 255, 255). The black square is dark in all three.
- Channel means: Blue **133.2**, Green **137.4**, Red **141.7**.

---

### 10. Histogram: how many pixels have each value
![histogram](output/histogram.png)

```python
hist = cv2.calcHist([img], [channel], None, [256], [0, 256])
```
- X-axis: pixel value 0 → 255. Y-axis: how many pixels have that value.
- The huge **spike at 255** (~28,000 pixels) is the white circle and text. The Y-axis is capped so the rest is visible.
- The color channels are spread evenly, because the image is made of smooth gradients.
- Histograms are the base for **contrast adjustment & thresholding** (Days 3–5).

---

## Operations covered
| Operation | Function |
|-----------|----------|
| Read / write | `cv2.imread`, `cv2.imwrite` |
| Color conversion | `cv2.cvtColor(img, cv2.COLOR_BGR2GRAY / BGR2RGB)` |
| Resize | `cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)` |
| Crop | `img[y1:y2, x1:x2]` |
| Rotate | `cv2.getRotationMatrix2D` + `cv2.warpAffine` |
| Flip | `cv2.flip(img, 1)` |
| Pixel edit | `img[y1:y2, x1:x2] = (B, G, R)` |
| Negative | `255 - img` |
| Channels | `cv2.split`, `cv2.merge` |
| Histogram | `cv2.calcHist` |

## Try it yourself
1. Run it on your own photo and look at its `pixel_zoom.png`. Find a skin, sky or leaf pixel and read its values.
2. Rotate by 90° using `cv2.rotate` and compare with `warpAffine`.
3. Make a 2×2 mirrored "kaleidoscope" using `cv2.flip` and `np.hstack` / `np.vstack`.
