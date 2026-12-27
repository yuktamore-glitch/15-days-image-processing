# Day 14: Image Stitching and Blending

> **Goal:** join two overlapping photos into one wide **panorama**, hide the seam between them, and paste an object into a photo so that it looks like it was always there.

![Day 14 summary](output/day14_summary.png)

---

## What I learned
- A panorama is Day 13 + Day 11: **find matching points**, compute a **homography**, then **warp** one photo onto the other.
- Lining the photos up is not enough. If one photo is brighter, you see a hard **seam**: here a jump of **32.44** gray levels.
- **Feather blending** is a weighted average. Each photo fades out toward its own edge.
- **Gain compensation** makes both photos equally bright *before* blending. It cut the average error from **15.06 to 2.70**.
- **Multi-band blending** blends fine detail over a short distance and big shapes over a long distance.
- **Seamless cloning** copies the *changes* between pixels, not the pixel values, so the pasted object takes on the colors around it.

## Run
```bash
python Day14_Stitching_Blending/main.py                  # generated landscape
python Day14_Stitching_Blending/main.py my_photo.jpg     # your own wide photo
```
With your own photo, the script cuts two overlapping "photos" out of it and joins them again. Pick a wide photo with a lot of detail. If there are too few matches, it stops with a message.

---

## Step-by-step results (with micro details)

### 0. The full scene
![sample](sample.png)

- The scene is `(430, 900, 3)` and is drawn in code: sky, clouds, mountains, houses, stones and bushes.
- We never give this image to the stitching code. We only use it at the end, to **measure** how good the panorama is.

---

### 1. Two photos of the same scene
| Left photo | Right photo |
|---|---|
| ![left](output/photo_left.png) | ![right](output/photo_right.png) |

```python
right = cv2.warpPerspective(scene, inverse_of_H, (480, 361))   # tilted view
right = cv2.convertScaleAbs(right, alpha=1.25)                 # 25 % brighter
```
- Both photos are `(361, 480, 3)`. The right one is slightly **tilted**, as if the camera had turned.
- The right one is also **brighter**: mean **166.9** against **131.3**. Real cameras do this too, because they choose the exposure again for every photo.
- Find the light green house with the yellow windows: it is in **both** photos. That shared part is the **overlap**.

---

### 2. Matching points
![matches](output/matches.png)

```python
sift = cv2.SIFT_create()
pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(desc_right, desc_left, k=2)
good = [a for a, b in pairs if a.distance < 0.75 * b.distance]      # ratio test
H, inliers = cv2.findHomography(src, dst, cv2.RANSAC, 2.0)
```
- SIFT finds **323** keypoints on the left and **396** on the right. **91** matches pass the ratio test.
- RANSAC keeps **55 of 91 (60.4 %)**: the **green** lines. The **red** ones are wrong, mostly windows and stones that look alike.
- Day 13 used ORB. **SIFT** is slower but places its points more exactly, and on this scene it lined up the photos better.
- SIFT descriptors are normal numbers, not bits, so we compare them with `NORM_L2` (straight-line distance) instead of Hamming.

---

### 3. Warping the right photo
![warped right](output/warped_right.png)

```python
move = [[1, 0, 0], [0, 1, 23], [0, 0, 1]]            # shift so nothing is cut off
big_right = cv2.warpPerspective(right, move @ H, (842, 399))
```
- The top-left corner of the right photo lands at **(350, 6)** in the left photo, and the top-right corner at **(827, -22)**.
- `-22` is above the left photo, so everything moves down by **23** pixels. The new canvas is **842×399**.
- We know the true position, so we can check it: the corners are off by **1.85 px** on average and **3.68 px** at worst.
- The far right corners are the hardest, because all the matches are in the overlap, far away from them.

---

### 4. The overlap
![overlap](output/overlap_map.png)

- **Blue** = only the left photo, **orange** = only the right photo, **green** = both.
- The overlap is **47,591 pixels**, which is **27.5 %** of one photo. For real panoramas, aim for about 30 % or more.
- The green area does two jobs: it gives the matches, and it is where we can blend.

---

### 5. Simple join
![simple join](output/join_simple.png)

```python
panorama = big_right.copy()
panorama[left_mask] = big_left[left_mask]      # the left photo goes on top
```
- The shapes line up, but the brightness does not. There is a clear vertical line at `x = 480`, where the left photo ends.
- The average jump across that line is **32.44** gray levels. In the true scene it is only **1.05**.

---

### 6. Feather weights
![weights](output/feather_weights.png)

```python
dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)    # distance to the edge of the photo
w = dist_left / (dist_left + dist_right)              # weight of the left photo
```
- A pixel in the middle of a photo gets a big weight, and a pixel at its edge gets a weight near 0.
- On row 199 the overlap goes from `x = 343` to `x = 479` (**137 px**). There the left weight falls from 1 to 0 while the right weight rises from 0 to 1.
- The two weights always add up to **1**, so the blending itself never makes the image brighter or darker.

---

### 7. Micro detail: feathering is a weighted average
![feather zoom](output/pixel_zoom_feather.png)

- The **8 × 8 patch** at `(x=406, y=247)` is on the wall of the light green house. Only the green channel is shown.
- Worked example, first pixel: `0.529 × 194 + 0.471 × 244 = 217.6`, stored as **218**.
- The weight goes from **0.53** to **0.48** in only 8 pixels: this is the middle of the overlap, so both photos count about the same.
- The edge of the wall is in the same columns in A and B. If the photos were not lined up, you would see it twice (**ghosting**).

---

### 8. Feather blending
![feather](output/join_feather.png)

```python
result = (A * wa + B * wb) / (wa + wb)
```
- The hard line is gone: the jump drops from **32.44 to 2.65**.
- But look at the sky: the left is still dark and the right is still bright. Feathering only **stretches** the brightness change over the overlap.
- The average error even goes **up** a little (15.06 → **17.17**), because more pixels now contain some of the too-bright photo.
- The NumPy version (`feather_numpy`) and `cv2.blendLinear` give **100 % identical** values.

---

### 9. Gain compensation
![gain](output/join_gain.png)

```python
gain = left[overlap].mean() / right[overlap].mean()    # 134.30 / 166.95 = 0.804
right = cv2.convertScaleAbs(right, alpha=gain)
```
- In the overlap both photos show the **same things**, so their means should be equal. They are **134.30** and **166.95**.
- The gain is **0.804**. We made the photo 1.25× brighter, so the perfect answer is `1 / 1.25 = 0.800`.
- Even with a simple join, the jump is now only **2.35** and the average error drops from 15.06 to **2.70**.
- The clouds on the right look slightly yellow-green. Their blue values were cut off at 255 when the photo was made brighter, and lost values cannot be brought back.

---

### 10. Gain + feather
![gain feather](output/join_gain_feather.png)

- Both ideas together: the jump is **1.86** and the average error is **2.67**. This is the version used for the final panorama.

---

### 11. Micro detail: the pixels across the seam
![seam zoom](output/pixel_zoom_seam.png)

The red line is where the left photo ends. First row of each patch:

| Method | Left of the seam | Right of the seam | Step between the halves |
|---|---|---|---|
| Simple join | `131 130 131 129` | `164 164 164 164` | **+33.2** |
| Feather | `160 162 162 163` | `164 164 164 164` | **+1.9** |
| Gain + feather | `132 132 132 132` | `132 132 132 132` | **-0.3** |

- With feathering, the left side has been pulled **up** to the bright photo (about 162). With gain, the right side came **down** to the left photo (about 132).

---

### 12. Brightness from left to right
![profile](output/seam_profile.png)

- Each line is the average of 10 rows of sky (rows 53 to 62). The bumps are clouds.
- **Red** (simple join) jumps straight up at the dashed line.
- **Orange** (feather) climbs slowly through the overlap instead, but ends at the same bright level.
- **Blue** (gain + feather) stays at about 132 on both sides.

---

### 13. The Laplacian pyramid
![pyramid](output/laplacian_pyramid.png)

```python
smaller = cv2.pyrDown(img)               # blur and halve the size
detail = img - cv2.pyrUp(smaller)        # what got lost = the detail
```
- The left photo is split into 5 detail layers (`480x361` down to `30x23`) plus one tiny blurry image of `15x12`.
- **Gray** means "no change". Level 0 has only thin edges, and later levels have bigger and bigger shapes.
- Adding all the layers back together gives the original again: the error is **0.0000**.

---

### 14. Multi-band blending
![multiband](output/join_multiband.png)

```python
for A, B in zip(pyramid_left, pyramid_right):
    layers.append(A * mask + B * (1 - mask))
    mask = cv2.pyrDown(mask)             # the mask gets smaller and softer
```
- Every layer is blended on its own, and then the layers are added together.
- Fine detail switches over a few pixels (no ghosting). Big, smooth areas like the sky switch over a wide area (no visible line).

| Method | Jump at the seam | Average error |
|---|---|---|
| Simple join | 32.44 | 15.06 |
| Feather | 2.65 | 17.17 |
| Gain + simple join | 2.35 | 2.70 |
| Gain + feather | **1.86** | **2.67** |
| Gain + multi-band | **1.86** | 2.70 |

- Here multi-band is **not better** than feathering, because the photos already line up well. It helps more when they are slightly misaligned.

---

### 15. The final panorama
![panorama](output/panorama.png)

- The canvas had black corners: **8.9 %** of it was empty.
- `crop_valid` cuts one row or column at a time, always from the emptiest side, until no black is left: **842×399 → 827×354**.
- The result is much wider than either photo (480 px).

---

### 16. OpenCV's ready-made Stitcher
![stitcher](output/opencv_stitcher.png)

```python
status, pano = cv2.Stitcher_create().stitch([left, right])
```
- One line does all the steps above. The result is **813×370**.
- It does not crop the black borders, and here the sky still gets brighter toward the right.
- Always check `status`: it is `0` (`cv2.Stitcher_OK`) only if the photos could be joined.

---

### 17. The object to paste
| Balloon photo | Mask |
|---|---|
| ![balloon](output/balloon.png) | ![mask](output/balloon_mask.png) |

- The balloon photo is `120×120` and has its **own sky color**, different from the panorama.
- The mask is a loose oval of **7,941** pixels. It does not have to follow the balloon exactly.

---

### 18. Simple paste
![simple paste](output/clone_simple.png)

- Copying the pixels also copies the wrong sky, so there is an ugly oval around the balloon.
- Just inside the mask the mean gray value is **166.9**, and just outside it is **153.0**.

---

### 19. Seamless clone
![normal clone](output/clone_normal.png)

```python
result = cv2.seamlessClone(balloon, panorama, mask.copy(), center, cv2.NORMAL_CLONE)
```
- The oval is gone: **154.0** just inside and **153.5** just outside.
- The balloon changes color a little, from `(42, 40, 209)` to `(44, 28, 190)` in BGR, because it adapts to the new sky.
- ⚠️ `seamlessClone` **changes the mask you give it**: 7,941 pixels before, 3,372 after. If you use the same mask twice, the second result is wrong. So pass `mask.copy()`. This bug really happened while making this project!
- `center` is the center of the mask's **bounding box**, not of the balloon photo.

---

### 20. Micro detail: the border of the pasted area
![clone zoom](output/pixel_zoom_clone.png)

- The patch is on the left border of the oval, where it cuts through a white cloud.
- **Simple paste:** the values drop from about 198 to 167 in one pixel (step **-31.0**).
- **Seamless clone:** they go down slowly, `196 → 197 → 197 → 194 → 193` in the first row (step **-2.5** between the halves).

---

### 21. Mixed clone
![mixed clone](output/clone_mixed.png)

- `cv2.MIXED_CLONE` compares both images at every pixel and keeps the **stronger** change.
- So the clouds next to the balloon stay visible instead of being smoothed away.
- The price: the cloud edges also shine through the balloon a little, as lighter and darker areas.

---

### 22. Poisson blending from scratch
![numpy clone](output/clone_numpy.png)

```python
detail = source - average_of_4_neighbours(source)
for _ in range(8000):
    result[inside] = average_of_4_neighbours(result) + detail
```
- The idea: start with the panorama, and keep asking every pixel to differ from its neighbours exactly as it does in the balloon photo. The colors flow in from the border.
- After **8,000** repeats, the last step changes no pixel by more than **0.00407**, so it is finished.
- Compared with OpenCV, the mean difference is **2.13** levels and the largest is **16**. **68.5 %** of the values are within 2 levels.
- It is not identical, because OpenCV solves the problem in a different way. By eye the two look the same.

---

## Operations covered
| Operation | Function |
|-----------|----------|
| Keypoints | `cv2.SIFT_create().detectAndCompute` |
| Matching | `cv2.BFMatcher(cv2.NORM_L2).knnMatch` + ratio test |
| Line up two photos | `cv2.findHomography(src, dst, cv2.RANSAC)` + `cv2.warpPerspective` |
| Distance to the edge | `cv2.distanceTransform` |
| Feather blending | `cv2.blendLinear`, `feather_numpy` |
| Gain compensation | `cv2.convertScaleAbs(img, alpha=gain)` |
| Pyramids | `cv2.pyrDown`, `cv2.pyrUp` |
| Automatic panorama | `cv2.Stitcher_create().stitch([a, b])` |
| Seamless cloning | `cv2.seamlessClone(src, dst, mask.copy(), center, flag)` |

## Try it yourself
1. Take two real photos with your phone. Stand still, turn a little, and keep about 30 % overlap. Join them with `cv2.Stitcher_create()`.
2. Change `BRIGHTER` to `1.0` and then to `1.6`. How does the seam change? What happens to the clouds at 1.6?
3. Set `POISSON_STEPS = 200` and look at `clone_numpy.png`. Why does the middle of the balloon have the wrong color?
