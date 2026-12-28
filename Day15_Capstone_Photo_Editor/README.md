# Day 15: Capstone - Mini Photo Editor

> **Goal:** put the whole challenge together in one small app that **finds faces**, turns a photo into a **cartoon**, and applies **photo edits** one after another.

![Day 15 summary](output/day15_summary.png)

---

## What I learned
- A bigger project is just **small steps from earlier days in the right order**: color masks, morphology, contours, filters and thresholds.
- Skin tones differ mostly in **brightness (Y)**. Their **redness (Cr)** and **blueness (Cb)** are close, so one color range finds light and dark skin.
- Color alone is not enough. A wooden sign and a ball also look like skin, so I check the **shape** and look for **two eyes**.
- **K-means** finds the best few colors for a photo. A cartoon = smooth + few colors + black outlines.
- Edits can be **chained**, and their **order matters**.
- Every method has limits. Under blue light, my face finder finds **0 of 3** faces.

## Run
```bash
python Day15_Capstone_Photo_Editor/main.py                              # generated sample
python Day15_Capstone_Photo_Editor/main.py my_photo.jpg                 # your own photo
python Day15_Capstone_Photo_Editor/main.py my_photo.jpg privacy cartoon # your own recipe
```
Edits you can use: `contrast`, `warm`, `sharpen`, `vignette`, `sketch`, `cartoon`, `privacy`, `negative`. The result is saved as `output/edited.png`.

---

## Step-by-step results (with micro details)

### 0. Original image
![sample](sample.png)

- The sample is `(440, 720, 3)` and is drawn in code: three people with different skin tones in a park.
- It also has two **traps**: a wooden sign and a ball, both skin colored.
- A little camera noise is added. That is why this simple drawing has **118,196** different colors.

---

### 1. Skin mask (raw)
![skin mask raw](output/skin_mask_raw.png)

```python
ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
raw = cv2.inRange(ycrcb, (60, 135, 77), (255, 173, 127))   # Y, Cr, Cb
```
- **YCrCb** splits a color into brightness (Y), redness (Cr) and blueness (Cb).
- White = the color looks like skin. That is **36,989 pixels (11.7 %)** of the image.
- All three skin tones are found, but so are the sign and the ball.
- The mask has **106** separate blobs. Most are tiny noise specks.

---

### 2. Micro detail: why the eye is a hole in the mask
![pixel zoom skin](output/pixel_zoom_skin.png)

- The patch is on the edge of the first person's eye: skin on the left, white of the eye in the middle, dark iris on the right.
- **First pixel**, skin, `(R, G, B) = (239, 204, 171)`:
  - `Y = 0.299·239 + 0.587·204 + 0.114·171 = 210.7`
  - `Cr = 0.713·(239 − 210.7) + 128 = 148.2`, and OpenCV gives **148**. That is between 135 and 173 → **skin (255)**.
- **Last pixel**, iris, `(40, 35, 42)`: Cr is **130**, which is too low → **not skin (0)**.
- White and black have no redness, so their Cr stays near 128. Only **13 of 64** pixels here are skin.

---

### 3. Skin mask (cleaned)
![skin mask clean](output/skin_mask_clean.png)

```python
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
clean = cv2.morphologyEx(raw, cv2.MORPH_OPEN, kernel)      # Day 9
```
- Opening removes the specks: **106 → 5 blobs**. Those are 3 faces, 1 sign and 1 ball.
- Only 326 pixels are lost (36,989 → **36,663**).
- The eyes, eyebrows and mouths stay as black holes. We need them in the next step.

---

### 4. Candidates: face or not?
![candidates](output/candidates.png)

```python
ratio = h / w
if not 0.8 <= ratio <= 2.2:  reason = "no: shape"
elif has_two_eyes(...):      reason = "FACE"
else:                        reason = "no: 2 eyes missing"
```
| Object | Height / width | Result |
|---|---|---|
| Wooden sign | 0.30 | rejected: much too wide |
| Face 1 | 1.22 | **face** |
| Face 2 | 1.22 | **face** |
| Face 3 | 1.21 | **face** |
| Ball | 0.98 | rejected: good shape, but no eyes |

- `has_two_eyes` looks for one hole on the left and one on the right, at about the same height, in the upper part of the box.

---

### 5. Faces found
![faces detected](output/faces_detected.png)

- All **3 of 3** faces are found, with no false alarms.
- **IoU** = shared area ÷ total area of two boxes. It compares my box with the true face box: **0.698**, **0.686** and **0.691** (1 = perfect).
- It is not higher because hair covers the forehead, so my box starts too low. It also includes a bit of the neck.
- Real apps use a **trained** face detector instead, for example `cv2.FaceDetectorYN`. It is much more reliable, but it needs a model file to be downloaded.

---

### 6. When it fails: the color of the light
![limits light](output/limits_light.png)

```python
blue = img * [1.25, 1.0, 0.75]                   # B, G, R: more blue, less red
fixed = blue * (means.mean() / means)            # gray-world white balance
```
- Blue light makes skin less red, so it leaves the skin range: **3 → 0** faces.
- **Gray-world** white balance gives B, G and R the same mean: (159.2, 142.7, 96.5) → about **132.8** each.
- Now all 3 faces are back, but the ball is wrongly called a face too: **4** found.
- Why? The fix made the ball a bit too red. Its mask is now full of small holes, and two of them look like eyes.
- On the landscape from Day 14, it calls **2 houses** faces: pinkish walls look like skin and windows look like eyes. So expect mistakes on real photos.

---

### 7. Cartoon step 1: smooth
![cartoon smooth](output/cartoon_1_smooth.png)

```python
for _ in range(4):
    smooth = cv2.bilateralFilter(smooth, 9, 20, 7)         # Day 6
```
- The bilateral filter removes noise but keeps edges sharp.
- Different colors: **118,196 → 6,858**.

---

### 8. Cartoon step 2: only 16 colors
![cartoon colors](output/cartoon_2_colors.png)

```python
# K-means: repeat these two steps until nothing changes
centers[i] = pixels[labels == i].mean(axis=0)              # 1) average of each group
labels = nearest_center(pixels, centers)                   # 2) regroup the pixels
```
- Every pixel gets the closest of 16 colors: **6,858 → 16** colors.
- My NumPy k-means stops after **17 steps** on 20,000 random pixels.
- It gives the same colors as `cv2.kmeans`: the biggest difference is **0.0000** gray levels.
- The smooth sky turns into visible bands. This is called **posterization**.

---

### 9. The color palette
![color palette](output/color_palette.png)

- The most used color is the grass green `(108, 162, 83)` with **14.3 %** of the pixels.
- Five of the 16 colors are sky blues, because the sky is large and changes slowly.
- I first tried 8 colors. That was too few: the skin tones turned yellow and red.

---

### 10. Cartoon step 3: outlines
![cartoon lines](output/cartoon_3_lines.png)

```python
gray = cv2.medianBlur(gray, 5)
lines = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                              cv2.THRESH_BINARY, 9, 4)     # Day 5
```
- A pixel turns black if it is more than 4 levels darker than the mean of its 9×9 neighbourhood.
- **7.2 %** of the pixels become outline.
- The median blur first removes noise, otherwise it would show up as black dots.

---

### 11. Cartoon: final
![cartoon final](output/cartoon_4_final.png)

```python
cartoon = cv2.bitwise_and(flat, flat, mask=lines)          # black where lines = 0
```
- The flat colors stay where `lines` is 255, and become black where it is 0.
- That makes **17** colors: 16 + pure black.

---

### 12. Micro detail: the cartoon, pixel by pixel
![pixel zoom cartoon](output/pixel_zoom_cartoon.png)

- The same 64 pixels at every step: **61 → 16 → 3 → 3** different colors.
- The first pixel: `(239, 204, 171)` → smoothed `(240, 197, 171)` → palette color `(236, 211, 196)` → outline `(0, 0, 0)`.
- Skin and the white of the eye get the **same** palette color here. The outline is what still separates them.

---

### 13. Editor tools: light and color
| Contrast | Warm |
|---|---|
| ![contrast](output/tool_contrast.png) | ![warm](output/tool_warm.png) |

| Sharpen | Vignette |
|---|---|
| ![sharpen](output/tool_sharpen.png) | ![vignette](output/tool_vignette.png) |

```python
lab[..., 0] = cv2.createCLAHE(2.0, (8, 8)).apply(lab[..., 0])   # contrast (Day 4)
warm = img * [0.88, 1.0, 1.10]                                  # less blue, more red
sharp = cv2.addWeighted(img, 1.6, blur, -0.6, 0)                # sharpen (Day 7)
vignette = img * (1 - 0.3 * distance ** 2)                      # darker corners
```
| Tool | Mean | Std (contrast) |
|---|---|---|
| Original | 135.4 | 60.9 |
| Contrast | 133.5 | 63.1 |
| Warm | 134.2 | 59.7 |
| Sharpen | 135.3 | 62.7 |
| Vignette | 107.4 | 51.2 |

- CLAHE and sharpening raise the contrast, but they also make the **noise** stronger. Look at the sky.
- In the vignette, a corner has distance² = 2, so it keeps `1 − 0.3·2 = 0.4` = 40 % of its brightness. The center keeps 100 %.

---

### 14. Editor tools: effects
| Privacy | Sketch | Negative |
|---|---|---|
| ![privacy](output/tool_privacy.png) | ![sketch](output/tool_sketch.png) | ![negative](output/tool_negative.png) |

```python
tiny = cv2.resize(face, (9, 11), interpolation=cv2.INTER_AREA)       # average big blocks
face[:] = cv2.resize(tiny, (w, h), interpolation=cv2.INTER_NEAREST)  # big squares
sketch = cv2.divide(gray, blurred_gray, scale=256)                   # Day 8
negative = 255 - img                                                 # Day 3
```
- **Privacy** uses the boxes from step 5. Face 1 (97×118) becomes 9×11 squares, and its colors drop from **7,717 to 89**.
- The image mean stays **135.4**, because averaging a block (almost) does not change its mean.
- ⚠️ Pixelating is a fun effect, not real protection. To truly hide a face, cover it with a solid color.
- **Sketch** is almost white (mean **244.6**). **Negative** has mean 255 − 135.4 = **119.6**.

---

### 15. Recipe: one edit after another
![recipe steps](output/recipe_steps.png)

```python
for name in ["contrast", "warm", "sharpen", "vignette"]:
    current = TOOLS[name](current, faces)
```
- `TOOLS` is a dictionary: **name → function**. That is what makes the editor easy to extend.
- "Warm" lowers the blue mean **133.1 → 117.1** and raises the red mean **126.6 → 138.9**.
- **Order matters.** The same four edits in reverse order give a different image: **7.26** levels different on average, **62** at most.

---

### 16. The finished photo
![edited](output/edited.png)

- Mean brightness goes from 135.4 to **105.0**, mostly because of the vignette.
- The dark corners pull your eye to the people in the middle.

---

## Operations covered
| Operation | Function |
|-----------|----------|
| Skin color mask | `cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)`, `cv2.inRange` |
| Clean a mask | `cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)` |
| Find candidates | `cv2.findContours`, `cv2.boundingRect`, `cv2.contourArea` |
| Find the eye holes | `cv2.connectedComponentsWithStats` |
| Edge-keeping blur | `cv2.bilateralFilter` |
| Reduce colors | `cv2.kmeans` (and `kmeans_numpy` from scratch) |
| Outlines | `cv2.medianBlur`, `cv2.adaptiveThreshold` |
| Combine colors and outlines | `cv2.bitwise_and` |
| Local contrast | `cv2.createCLAHE` |
| Sharpen | `cv2.GaussianBlur` + `cv2.addWeighted` |
| Pixelate | `cv2.resize` with `INTER_AREA`, then `INTER_NEAREST` |
| Sketch | `cv2.divide` |

## Try it yourself
1. Run the recipe `privacy cartoon` on your own photo. If it misses a face, open `skin_mask_clean.png` to see why.
2. Change `COLORS` to 4, 8 and 32. When does the photo stop looking like a cartoon?
3. Add your own tool, for example `tool_blur_background`: blur the whole image, then copy the sharp faces back in. Add it to `TOOLS` and use it in a recipe.

---

🎉 **That was the last day. 15 days, 15 projects.**
