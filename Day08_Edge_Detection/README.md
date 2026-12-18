# Day 08: Edge Detection

> **Goal:** find the edges in an image (the places where brightness changes quickly) with Sobel, Laplacian and Canny, and turn a picture into a pencil sketch.

![Day 08 summary](output/day08_summary.png)

---

## What I learned
- An **edge = a big change in brightness** between neighbouring pixels. Edge detectors measure that change (the *derivative*) with small kernels.
- **Sobel** gives two numbers per pixel: **Gx** (change left→right) and **Gy** (change top→bottom). Together they give the edge **strength** `sqrt(Gx² + Gy²)` and **direction**.
- The **Laplacian** is the *2nd* derivative: it is **zero exactly on the edge**, but it amplifies noise a lot (std 1.44 → 17.77 on a flat area).
- **Always blur first.** Derivatives turn noise into fake edges. Canny without blur found 3,220 edge pixels instead of 2,865.
- **Canny** = blur + Sobel + thin the edges to 1 pixel + two thresholds (*strong* edges are kept, *weak* ones only if they touch a strong one).
- Keep negative values! Use `cv2.CV_64F` for Sobel/Laplacian; `uint8` would cut every negative edge to 0.

## Run
```bash
python Day08_Edge_Detection/main.py                 # generated sample image
python Day08_Edge_Detection/main.py my_photo.jpg    # your own image
```

---

## Step-by-step results (with micro details)

### 0. Original image
![original](sample.png)

| Property | Value | Meaning |
|---|---|---|
| `img.shape` | `(480, 640, 3)` | 480 rows × 640 columns × 3 color channels |
| Gray mean | `162.1` | a fairly bright scene |
| Noise | Gaussian, σ = 6 | like a real camera; makes edge detection harder |

The scene is generated in code: a red circle, a dark blue rectangle, a green triangle, white text and a **barely visible square** (only 24 brighter than the background) to test the Canny thresholds.

---

### 1. Grayscale and blur
| Gray (noisy) | Blurred (5×5 Gaussian, σ = 1.4) |
|---|---|
| ![gray](output/gray.png) | ![blurred](output/blurred.png) |

```python
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
blur = cv2.GaussianBlur(gray, (5, 5), 1.4)
```
- Edge detectors work on **one channel**, so we convert to gray first.
- On a flat background area the noise std drops from **4.08 → 1.28** after the blur.
- `5×5, σ = 1.4` is the classic blur used before Canny.
- Example: pixels `[187 199 188 192 194]` on row 200 become `[191 192 191 192 192]`. The noise is smoothed out, but the real edge stays.

---

### 2. Sobel X and Sobel Y
| Sobel X `|Gx|` (vertical edges) | Sobel Y `|Gy|` (horizontal edges) |
|---|---|
| ![sobel x](output/sobel_x.png) | ![sobel y](output/sobel_y.png) |

```python
gx = cv2.Sobel(blur, cv2.CV_64F, 1, 0, ksize=3)   # dx=1: change along x
gy = cv2.Sobel(blur, cv2.CV_64F, 0, 1, ksize=3)   # dy=1: change along y
```
- Sobel-x kernel `[[-1,0,1],[-2,0,2],[-1,0,1]]` = (right column) − (left column). It only "sees" **vertical** edges: the rectangle's left and right sides are bright, its top and bottom are missing.
- Sobel-y is the same kernel turned 90°: it only sees **horizontal** edges.
- Values go from **−305 to +306** (Gx) and **−314 to +295** (Gy). The sign tells you which side is brighter, so we use `CV_64F`.
- For the pictures, `|value| = 277` (the 99.5th percentile) is mapped to 255.

---

### 3. Gradient magnitude (edge strength)
![magnitude](output/gradient_magnitude.png)

```python
mag = cv2.magnitude(gx, gy)        # sqrt(gx**2 + gy**2)
```
- Combines both directions, so **every** edge shows up: circle, square, triangle, text.
- Max strength = **314**. The faint square is much dimmer because its step is only 24.
- **From scratch:** a NumPy Sobel (pad with `mode="reflect"`, then add up 9 shifted copies × kernel weights) matches `cv2.Sobel` with **max |diff| = 0.000000** for Gx, Gy and the magnitude.

```python
p = np.pad(gray.astype(float), 1, mode="reflect")   # same border as OpenCV
for dy in range(3):
    for dx in range(3):
        out += kernel[dy, dx] * p[dy:dy + h, dx:dx + w]
```

---

### 4. Gradient direction
![direction](output/gradient_direction.png)

```python
angle = cv2.phase(gx, gy, angleInDegrees=True)   # 0..360°
```
- **Color = direction** the brightness increases, **brightness = edge strength**. The wheel in the corner is the color key.
- The circle shows **every color** because its edge points in every direction.
- The rectangle has one color per side: left side and right side are opposite colors (the dark area is on opposite sides).
- Canny uses this direction to know which way to "thin" each edge (step 9).

---

### 5. Laplacian on the noisy vs blurred image
| Laplacian of noisy gray | Laplacian of blurred gray |
|---|---|
| ![lap noisy](output/laplacian_noisy.png) | ![lap blurred](output/laplacian_blurred.png) |

```python
lap = cv2.Laplacian(gray, cv2.CV_64F)   # kernel [[0,1,0],[1,-4,1],[0,1,0]]
```
- The Laplacian measures how the *change itself* changes (2nd derivative). Both pictures show `|lap| × 4`.
- On a flat background: gray std **4.08** → Laplacian std **17.77** on the noisy image. The noise got **4× louder**: the whole picture is "snow".
- On the blurred image the same area has std **1.44**, so the shapes are clean.
- Lesson: the Laplacian is **very** sensitive to noise. Blur first (this combo is called "LoG", Laplacian of Gaussian).

---

### 6. Micro detail: Sobel turns brightness changes into numbers
![gradient zoom](output/pixel_zoom_gradients.png)

- The red box is an **8×8 patch at (x=356, y=96)**, on the top-left corner of the dark rectangle.
- **Gray values:** the background is ~195, the rectangle ~57. The blur made a soft ramp between them.
- **Worked example** (green square, pixel x=359, y=103). Its 3×3 neighbourhood rows are `[180,146,104]`, `[179,146,104]`, `[178,146,104]`:
  - `Gx = (−1)(180) + (1)(104) + (−2)(179) + (2)(104) + (−1)(178) + (1)(104) = −300`
  - cv2.Sobel gives the same **−300**. Negative = it gets **darker** to the right.
  - `Gy = −2` (almost no vertical change here), so magnitude = `sqrt(300² + 2²) = 300`.
- **Gx** is large on the vertical side of the corner, **Gy** on the horizontal side, and the **magnitude** shows both as an "L" shape.
- The magnitude ridge is **2–3 pixels wide**. Canny will thin it to 1 pixel (step 9).

---

### 7. Edge profile: 1st vs 2nd derivative
![edge profile](output/edge_profile.png)

- One row (y=200) across the left side of the dark rectangle: brightness drops from **192 → 58**.
- **Sobel Gx** has a sharp **peak** of **−289 at x=360**: the edge is where the change is biggest.
- The **Laplacian** goes negative, then positive, and **crosses zero between x=359 and x=360**, right at the edge.
- Peak of 1st derivative = zero crossing of 2nd derivative. That is how both detectors find the same edge.

---

### 8. Canny with different thresholds
| Low (20, 60) | Medium (50, 150) | High (120, 250) |
|---|---|---|
| ![low](output/canny_low.png) | ![medium](output/canny_medium.png) | ![high](output/canny_high.png) |

```python
edges = cv2.Canny(blur, low, high)    # result is 0 or 255
```
| Setting | Edge pixels | % of image | Faint-square edge pixels |
|---|---|---|---|
| low (20, 60) | 3,302 | 1.07 % | **437** |
| medium (50, 150) | 2,865 | 0.93 % | 0 |
| high (120, 250) | 1,456 | 0.47 % | 0 |

- **Low** thresholds find everything, even the barely visible square.
- **Medium** drops the faint square but keeps all real shapes and the text.
- **High** keeps only the strongest edges: the triangle and text disappear (their contrast with the background is smaller).
- Rule of thumb: `high ≈ 2–3 × low`.

---

### 9. Micro detail: how Canny decides, pixel by pixel
![canny zoom](output/pixel_zoom_canny.png)

- 8×8 patch at **(x=229, y=103)** on the diagonal edge of the red circle, medium thresholds (50, 150).
- Middle: Canny's gradient `|Gx| + |Gy|` (max **318**). **30** pixels are *strong* (≥ 150, white) and **16** are *weak* (50–149, gray).
- Right: Canny keeps only **13 of 64** pixels: a thin, connected staircase line.
- **Non-maximum suppression:** along the gradient direction, a pixel survives only if it is bigger than both neighbours. That removes the thick sides of the ridge.
- **Hysteresis:** weak pixels survive only if they connect to a strong one. That is why the faint square vanished at (50, 150): it had no strong pixels at all.

---

### 10. Auto Canny and Canny without blur
| Auto thresholds (124, 247) | Medium, no blur |
|---|---|
| ![auto](output/canny_auto.png) | ![no blur](output/canny_no_blur.png) |

```python
med = np.median(blur)                                   # 186
edges = cv2.Canny(blur, int(0.67 * med), int(1.33 * med))
```
- **Auto Canny** picks thresholds from the median brightness: median **186 → low 124, high 247**. Result: **1,456** edge pixels, the same as the "high" setting.
- This trick works well for average photos, but our bright background makes it too strict here.
- **Without blur**, medium Canny finds **3,220** edge pixels instead of **2,865**: about 355 extra pixels, mostly wiggly, noisy edges.

---

### 11. Pencil sketch
| Pencil sketch (color dodge) | Edge sketch (inverted Canny) |
|---|---|
| ![pencil](output/pencil_sketch.png) | ![edge sketch](output/edge_sketch.png) |

```python
inv = 255 - gray
inv_blur = cv2.GaussianBlur(inv, (21, 21), 0)
sketch = cv2.divide(gray, 255 - inv_blur, scale=256)   # "color dodge"
edge_sketch = 255 - cv2.Canny(blur, 50, 150)
```
- **Color dodge:** `gray / (255 − blurred negative) × 256`. In flat areas the two are almost equal → the result is **white paper**. Near edges they differ → **dark pencil lines**.
- Sketch mean = **250.5**; only **1.48 %** of pixels are darker than 200 (the "pencil strokes").
- The dodge gives soft, shaded lines (the dark rectangle even gets some shading). The inverted Canny gives clean 1-pixel ink lines.

---

## Operations covered
| Operation | Function |
|-----------|----------|
| Pre-blur | `cv2.GaussianBlur(gray, (5, 5), 1.4)` |
| Gradients | `cv2.Sobel(img, cv2.CV_64F, dx, dy, ksize=3)` |
| Magnitude / direction | `cv2.magnitude(gx, gy)`, `cv2.phase(gx, gy, angleInDegrees=True)` |
| Sobel from scratch | `np.pad(..., mode="reflect")` + shifted sums |
| 2nd derivative | `cv2.Laplacian(img, cv2.CV_64F)` |
| Canny | `cv2.Canny(img, low, high)` |
| Auto thresholds | `0.67 × median`, `1.33 × median` |
| Pencil sketch | `cv2.divide(gray, 255 - blurred_negative, scale=256)` |

## Try it yourself
1. Run it on a photo of a building or your desk and compare `canny_low.png` and `canny_high.png`. Which edges disappear first?
2. Change `BLUR_KSIZE` to 3 and 9. How do the Canny edge counts and the `laplacian_blurred.png` change?
3. Use Sobel with `ksize=5` (or `cv2.Scharr`) and compare the magnitude image with the 3×3 version.
