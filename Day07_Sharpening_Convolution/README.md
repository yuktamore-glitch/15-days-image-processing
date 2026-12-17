# Day 07: Sharpening & Convolution

> **Goal:** understand **convolution**, the single operation behind blurring, sharpening, edge detection and embossing, by writing it myself, then use it to sharpen a blurry image.

![Day 07 summary](output/day07_summary.png)

---

## What I learned
- A **kernel** is a tiny grid of weights (here 3×3). Every output pixel = **sum of (weight × pixel under it)** over its neighbourhood.
- My NumPy convolution is only 6 lines: loop over the **9 kernel cells** (not over 307,200 pixels), shift the whole image under each cell, multiply, add. It matches `cv2.filter2D` exactly (max difference **0.000046**).
- `cv2.filter2D` actually does **correlation** (the kernel is *not* flipped). True convolution flips the kernel 180°. They only differ for **asymmetric** kernels like Sobel or emboss.
- **Kernel sum** tells you what it does: sum **1** keeps the brightness (blur, sharpen, emboss), sum **0** keeps only the edges (Laplacian, Sobel).
- Sharpening = **image + amount × (image − blurred image)** ("unsharp masking"). It makes edges steeper, but too much creates bright/dark **halos** and **clipping** at 0/255.
- Sharpening cannot invent detail that blurring destroyed: the best result scored **31.52 dB**, still far from the real sharp image.

## Run
```bash
python Day07_Sharpening_Convolution/main.py                 # generated sample image
python Day07_Sharpening_Convolution/main.py my_photo.jpg    # your own image (gray)
```

---

## Step-by-step results (with micro details)

### 0. Sharp original vs blurry input
| Sharp original (ground truth) | Blurry input (`sample.png`) |
|---|---|
| ![sharp](output/original_sharp.png) | ![blurry](output/blurry_input.png) |

```python
sharp  = make_sharp_image()                         # crisp shapes, stripes, text
blurry = cv2.GaussianBlur(sharp, (0, 0), 2.0)       # simulate an out-of-focus photo
```
- Shape `(480, 640)`, `uint8`, mean **127.7**. The scene has a bright circle, a dark rectangle, fine 4-px stripes and text.
- I made the sharp image first, then blurred it with σ = 2. That way I **know the right answer** and can score every sharpening method.
- Blurry vs sharp: **PSNR = 27.59 dB** (PSNR = how close two images are; higher = closer).

---

### 1. The 7 kernels
![kernels](output/kernels.png)

```python
KERNELS = {"sharpen": np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]]), ...}
```
- **identity** (a single 1): output = input. Useful to check your code works (`identity == input ? True`).
- **box_blur** (nine 0.11 = 1/9): average of the 9 neighbours.
- **sharpen** (5 in the middle, −1 around): "pixel + 4·pixel − neighbours" = pixel + how different it is from its neighbours.
- **laplacian** and **sobel_x** sum to **0**: a flat area gives 0, only edges survive.
- **emboss** is asymmetric (−2 top-left, +2 bottom-right), so it lights edges from one side.

---

### 2. Micro detail: one output pixel computed by hand
![worked example](output/conv_worked_example.png)

```python
nb   = img[y-1:y+2, x-1:x+2]       # 3x3 neighbourhood
out  = (nb * kernel).sum()         # multiply cell by cell, add up
```
- The red box marks an **8×8 patch** at `(x=376, y=196)` on the **left edge of the dark rectangle**. The blur turned the sharp step 131 → 40 into a soft ramp `128, 122, 111, 95, 76, 60, 49, 44`.
- Pixel `(x=380, y=199)` has value **76**. Its 3×3 neighbourhood is `95 76 60` in every row.
- Products with the sharpen kernel: `5·76 = 380`, minus the 4 neighbours `76 + 95 + 60 + 76`:
  `380 − 76 − 95 − 60 − 76 = 73`.
- The output is **73**: the dark side of the edge got **darker** (76 → 73). The output patch row becomes `132, 127, 116, 98, 73, 55, 43, 42`: brights brighter, darks darker → a steeper edge.

---

### 3. My NumPy convolution vs `cv2.filter2D`
```python
def conv2d_numpy(img, kernel, flip=True):
    k = kernel[::-1, ::-1] if flip else kernel
    padded = np.pad(img.astype(np.float32), 1, mode="reflect")   # = BORDER_REFLECT_101
    out = np.zeros(img.shape, np.float32)
    for dy in range(3):
        for dx in range(3):
            out += k[dy, dx] * padded[dy:dy+h, dx:dx+w]
    return out
```
| Kernel | max \|float diff\| | uint8 pixels different |
|---|---|---|
| identity | 0.000000 | 0 |
| box_blur | 0.000046 | 0 |
| sharpen | 0.000000 | 0 |
| sharpen_strong | 0.000000 | 0 |
| laplacian | 0.000000 | 0 |
| sobel_x | 0.000000 | 0 |
| emboss | 0.000000 | 0 |

- **Identical** to OpenCV for all 7 kernels. The tiny 0.000046 for box blur is float rounding of 1/9.
- The border trick matters: NumPy `mode="reflect"` mirrors without repeating the edge pixel, which is exactly OpenCV's default `BORDER_REFLECT_101`.

---

### 4. Micro detail: correlation vs convolution (impulse test)
![impulse](output/impulse_correlation_vs_convolution.png)

```python
corr = cv2.filter2D(impulse, -1, k)        # correlation
conv = conv2d_numpy(impulse, k, flip=True) # true convolution
```
- Input: a 7×7 image of zeros with a single **1** in the middle (an "impulse"). Kernel: the numbers 1..9.
- `cv2.filter2D` gives the kernel **upside-down**: top row `[9, 8, 7]`.
- True convolution gives it back **as written**: top row `[1, 2, 3]`.
- For symmetric kernels (blur, sharpen, Laplacian) both are the same. For Sobel-x, flipping just flips the sign: `filter2D == −1 × convolution ? True`.

---

### 5. Identity
![identity](output/k_identity.png)

```python
cv2.filter2D(img, -1, KERNELS["identity"])
```
- Output range **[40, 243]**, same as the input, mean **127.7**.
- `np.array_equal(result, img)` → **True**. A good first test for any convolution code.

---

### 6. Box blur
![box blur](output/k_box_blur.png)

```python
cv2.filter2D(img, -1, np.ones((3, 3)) / 9)
```
- Every pixel becomes the average of its 9 neighbours: range **[40.0, 242.3]**, the brightest text pixels dropped a little.
- Mean stays **127.7** because the weights sum to 1.
- The opposite of what we want today, but it shows blurring is just convolution too (Day 6).

---

### 7. Sharpen (5 in the center)
![sharpen](output/k_sharpen.png)

```python
cv2.filter2D(img, -1, np.array([[0,-1,0],[-1,5,-1],[0,-1,0]]))
```
- Range grows from [40, 243] to **[37, 249]**: edges get a little more contrast. **0** pixels clipped.
- Sharpness score (variance of Laplacian) **5.5 → 19.7**. PSNR vs the sharp original **27.59 → 29.10 dB**.
- Only a small improvement: a 3×3 kernel only "sees" 1 pixel away, but our blur (σ = 2) spread each edge over ~8 pixels.

---

### 8. Strong sharpen (9 in the center, −1 all around)
![sharpen strong](output/k_sharpen_strong.png)

```python
cv2.filter2D(img, -1, np.array([[-1,-1,-1],[-1,9,-1],[-1,-1,-1]]))
```
- Uses all 8 neighbours, so it pushes harder: float range **[22, 275]**, **837** pixels clipped at 255.
- Sharpness **64.9** and the best PSNR of the day: **31.52 dB**.
- The stripes are visibly crisper, but a faint vertical texture appears in the gradient background: sharpening also amplifies tiny steps and noise.

---

### 9. Laplacian (edges only)
![laplacian](output/k_laplacian.png)

```python
lap = conv2d_numpy(img, KERNELS["laplacian"])       # float, can be negative
view = np.clip(np.abs(lap) * 6, 0, 255)             # shown as |value| x 6
```
- Kernel sum = 0 → flat areas become 0. Float range only **[−19, 21]** because the image is blurry (gentle slopes).
- **42,877** pixels are negative: the Laplacian is negative on the bright side of an edge and positive on the dark side. That sign is why the image is shown as `|value| × 6`.
- Every edge shows as a **double line**, one on each side. This is exactly the "detail" sharpening adds back: `sharpen = img − laplacian`.

---

### 10. Sobel-x (vertical edges)
![sobel x](output/k_sobel_x.png)

```python
sob = conv2d_numpy(img, np.array([[-1,0,1],[-2,0,2],[-1,0,1]]))
view = np.clip(np.abs(sob) * 2, 0, 255)
```
- Measures **left → right change**: range **[−228, 228]**, shown as `|value| × 2`.
- The rectangle's **left and right sides** light up, its top and bottom stay black (no horizontal change there). The circle is bright on its left/right, dark at top/bottom.
- More on Sobel tomorrow (Day 08: edge detection).

---

### 11. Emboss
![emboss](output/k_emboss.png)

```python
cv2.filter2D(img, -1, np.array([[-2,-1,0],[-1,1,1],[0,1,2]]))
```
- Sum = 1, so flat areas keep their brightness (mean **126.6**). Edges facing bottom-right become bright, top-left edges dark → a 3D "stamped" look.
- Big float range **[−66, 412]**: **2,174** pixels clipped at 0 and **5,040** at 255.

---

### 12. Unsharp mask: the detail layer
![detail layer](output/unsharp_detail_layer.png)

```python
blur   = cv2.GaussianBlur(img.astype(np.float32), (0, 0), 2.0)
detail = img - blur                  # what the blur removes
view   = 128 + 3 * detail            # 128 gray = "no detail"
```
- The detail layer is **image − its own blur**. It is ~0 (gray 128) in flat areas and only non-zero at edges.
- Range **[−30.0, 27.8]**, shown ×3 around 128 so you can see it.
- Bright rim on the bright side of each edge, dark rim on the dark side: adding it makes the edge jump bigger.

---

### 13. Unsharp mask, amount 0.5
![unsharp 0.5](output/unsharp_amount_0.5.png)

```python
sharp = img + 0.5 * detail
# same thing in OpenCV:  cv2.addWeighted(img, 1.5, blur, -0.5, 0)
```
- Gentle: range **[37.9, 248.3]**, **0** pixels clipped.
- Sharpness **5.5 → 9.5**, PSNR **28.52 dB**.
- My formula and `cv2.addWeighted` match exactly (max difference **0.000000**).

---

### 14. Unsharp mask, amount 1.5
![unsharp 1.5](output/unsharp_amount_1.5.png)

```python
sharp = img + 1.5 * detail
```
- Range **[28.8, 266.7]**, **692** pixels clipped. Sharpness **22.9**, PSNR **30.25 dB**.
- Patch row at y=200 goes from `128, 122, 111, 95, 76, 60, 49, 44` to `138, 134, 121, 99, 71, 50, 37, 36`.
- The far ends (138 and 36) **overshoot** the true values (131 and 40): that is the start of a halo.

---

### 15. Unsharp mask, amount 3.0
![unsharp 3.0](output/unsharp_amount_3.0.png)

```python
sharp = img + 3.0 * detail
```
- Range **[8.7, 305.3]**, **1,525** pixels clipped. Sharpness **48.1**, PSNR **31.29 dB**.
- Visible **halos**: a white ring around the dark rectangle and a dark ring around the bright circle.
- Matches `addWeighted` within **0.000031**.

---

### 16. Micro detail: the same 8×8 patch before and after
![pixel zoom](output/pixel_zoom_sharpen.png)

| Version | Row y=200, x=376..383 |
|---|---|
| Blurry input | `128, 122, 111, 95, 76, 60, 49, 44` |
| Sharpen kernel | `132, 127, 116, 98, 73, 55, 43, 42` |
| Unsharp 1.5 | `138, 134, 121, 99, 71, 50, 37, 36` |
| Sharp original | `131, 131, 131, 132, 40, 40, 40, 40` |

- The true image jumps **132 → 40 in one pixel**. The blur spread that over the whole patch.
- Both sharpening methods push the left side **up** and the right side **down**, making the ramp steeper.
- But none of them gets back the one-pixel jump: the middle values (95–99, 71–76) are still in between. Lost detail stays lost.

---

### 17. Edge profile (one row across the edge)
![edge profile](output/edge_profile.png)

```python
plt.plot(xs, row[x_from:x_to])     # row y=200, x = 350..409
```
- Dashed black = the sharp truth: a perfect step from **132 to 40** at x=380.
- Gray (blurry) is an S-curve. Blue (sharpen kernel) is barely different: min **39** / max **132**.
- Green (unsharp 1.5): **35.1 / 137.7**. Red (unsharp 3.0): **25.2 / 147.3**. The bumps above and below the step are the **halos** (overshoot).
- Steeper is not always better: unsharp 3.0 overshoots by ~15 levels on each side.

---

### 18. Scores
![scores](output/scores.png)

| Image | Sharpness (var of Laplacian) | PSNR vs sharp original |
|---|---|---|
| blurry input | 5.5 | 27.59 dB |
| sharpen | 19.7 | 29.10 dB |
| sharpen_strong | 64.9 | **31.52 dB** |
| unsharp 0.5 | 9.5 | 28.52 dB |
| unsharp 1.5 | 22.9 | 30.25 dB |
| unsharp 3.0 | 48.1 | 31.29 dB |
| sharp original | 492.9 | (same image) |

- Every method moves closer to the truth (+0.9 to +3.9 dB), and more sharpening = more edge energy.
- Even the best result has sharpness **64.9**, versus **492.9** for the real sharp image.
- PSNR rewards steeper edges here, but it does not "see" halos. Always look at the image too.

---

## Operations covered
| Operation | Function |
|-----------|----------|
| Convolution (OpenCV, really correlation) | `cv2.filter2D(img, -1, kernel)` |
| Convolution from scratch | `np.pad(..., mode="reflect")` + loop over kernel cells |
| Flip a kernel 180° | `kernel[::-1, ::-1]` |
| Sharpen kernel | `[[0,-1,0],[-1,5,-1],[0,-1,0]]` |
| Edge kernels | Laplacian `[[0,1,0],[1,-4,1],[0,1,0]]`, Sobel-x |
| Unsharp masking | `cv2.GaussianBlur` + `cv2.addWeighted(img, 1+a, blur, -a, 0)` |
| Sharpness score | `cv2.Laplacian(img, cv2.CV_64F).var()` |
| Similarity score | `cv2.PSNR(ref, test)` |

## Try it yourself
1. Take a photo with your phone slightly out of focus, run the script on it, and compare `k_sharpen.png` with `unsharp_amount_1.5.png`. Which looks more natural?
2. Make a 5×5 sharpen kernel (24 in the middle, −1 everywhere else) and check its sum. Does it fix the σ = 2 blur better than the 3×3 one?
3. Write a "motion blur" kernel (a 1×9 row of 1/9) with `cv2.filter2D`, then try to undo it with unsharp masking.
