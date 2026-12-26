# Day 13: Feature Detection and Matching

> **Goal:** find special points in an image, give each one a short code, and use the codes to find the **same points in another image**. The mini project finds a poster inside a messy scene.

![Day 13 summary](output/day13_summary.png)

---

## What I learned
- A **feature** (or keypoint) is a point that is easy to find again, like a corner. Flat areas and plain edges look the same in many places.
- **Harris** gives every pixel a score `R`: large and positive = corner, negative = edge, near zero = flat.
- Harris only says **where** corners are. **ORB** also stores a size, an angle and a 256-bit code called a **descriptor**.
- Descriptors are compared with the **Hamming distance**: count how many bits are different. Few different bits = probably the same point.
- Many "best" matches are still wrong. The **ratio test** raised the correct ones from **68.2 % to 96.9 %**.
- **RANSAC** finds the one position that most matches agree on, and throws away the rest: **100 %** of the final 183 matches are correct.

## Run
```bash
python Day13_Feature_Detection/main.py                # generated poster + scene
python Day13_Feature_Detection/main.py my_book.jpg    # your own flat object
```
With your own photo, the script pastes it (rotated and tilted) into the same messy scene. Pick something with a lot of detail, like a book cover.

---

## Step-by-step results (with micro details)

### 0. Original images
| Object (`sample.png`) | Scene (`sample_scene.png`) |
|---|---|
| ![object](sample.png) | ![scene](sample_scene.png) |

- The poster is `(340, 260, 3)` and the scene is `(480, 640, 3)`.
- In the scene the poster is **rotated 25°**, **shrunk to 85 %**, slightly tilted, darker and noisier.
- The words "Day" and "SALE" and the colored shapes are there to **confuse** the matching.
- The scene is made in code, so we know exactly where every poster point should land. That lets us count correct and wrong matches.

---

### 1. Micro detail: flat, edge or corner?
![corner types](output/pixel_zoom_corner_types.png)

```python
Sxx = window_sum(Ix * Ix)      # how much brightness changes left-right
Syy = window_sum(Iy * Iy)      # how much it changes up-down
Sxy = window_sum(Ix * Iy)
R = (Sxx * Syy - Sxy**2) - 0.04 * (Sxx + Syy)**2
```

| Place | Sxx | Syy | L1 | L2 | R | Meaning |
|---|---|---|---|---|---|---|
| flat (137, 215) | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.00000 | nothing changes |
| edge (158, 319) | 0.2642 | 0.0000 | 0.2642 | 0.0000 | **-0.00279** | changes in one direction only |
| corner (213, 215) | 0.1537 | 0.1550 | 0.1559 | 0.1527 | **0.02001** | changes in both directions |

- `L1` and `L2` are the strengths of change in the two main directions. A corner needs **both** to be large.
- **Edge patch:** along a row the values jump `28 → 79 → 186 → 238`, but going down a column they stay almost the same (`79, 80, 81`).
- **Corner patch:** a tiny star. The brightness changes whichever way you move.
- Worked example for the corner: `Sxx·Syy - Sxy² = 0.1537 × 0.1550 - 0.0015² ≈ 0.0238`, then `0.0238 - 0.04 × (0.1537 + 0.1550)² ≈ 0.0200`.
- For the edge: `0 - 0.04 × 0.2642² = -0.00279`. That is why edges are **negative**.

---

### 2. Harris score for every pixel
![harris response](output/harris_response.png)

```python
R = cv2.cornerHarris(gray, blockSize=3, ksize=3, k=0.04)
```
- **Red** = corner, **blue** = edge, **white** = flat. All the straight lines are blue and only their ends are red.
- `R` goes from **-0.00279** to **0.02001**. The colors stop at about ±0.003 so that weaker corners are visible too.
- The whole formula is also written from scratch in NumPy (`harris_numpy`). The biggest difference from OpenCV is **0.0000000042**, which is only rounding.

---

### 3. Micro detail: the score around the best corner
![harris zoom](output/pixel_zoom_harris.png)

- **Left:** the red box marks the **8 × 8 patch** at `(x=209, y=211)`.
- **Middle:** gray values. The star's center is **253** and the sky around it is about **36**.
- **Right:** the score × 1000. It is **20** at the center, 15 to 16 next to it, 6 to 7 two pixels away, and 0 outside.
- One corner gives a **group** of high scores, not a single pixel. So we keep only the highest one in each small area (next step).

---

### 4. Choosing the threshold
![harris thresholds](output/harris_thresholds.png)

```python
local_max = cv2.dilate(R, np.ones((7, 7)))            # best score in each 7x7 area
corners = (R > 0.01 * R.max()) & (R == local_max)
```

| Threshold | Pixels above it | Corners after keeping only the best |
|---|---|---|
| 0.01 × max | 2,833 | **190** |
| 0.2 × max | 361 | **97** |
| 0.5 × max | 26 | **3** |

- Too low = many weak corners. Too high = only 3 bright stars are left.
- At 0.2 the red window on the rocket loses its 4 corners. Red on light gray is a weak jump in **gray** values.

---

### 5. Harris corners
![harris corners](output/harris_corners.png)

- These are the **190** corners at `0.01 × max`.
- They sit on letters, stars, the rocket and the black blocks. The plain blue and cream areas have none.
- Harris stops here: it gives positions, but no way to say "this corner is the same as that one".

---

### 6. Micro detail: the FAST ring used by ORB
![fast zoom](output/pixel_zoom_fast.png)

- ORB finds corners with a faster test called **FAST**. It looks at a **ring of 16 pixels** around the center.
- Rule: it is a corner if at least **9 ring pixels in a row** are all brighter than `center + 20`, or all darker than `center - 20`.
- Here the center `(162, 205)` is **254**, so "darker" means below **234**.
- All **16 of 16** ring pixels are darker (the brightest is 158), so this is clearly a corner.
- It needs only simple comparisons and no multiplications, which makes it very fast.

---

### 7. ORB keypoints
| Object (80 strongest) | Scene (all) |
|---|---|
| ![orb object](output/orb_keypoints_object.png) | ![orb scene](output/orb_keypoints_scene.png) |

```python
orb = cv2.ORB_create(nfeatures=500)
keypoints, descriptors = orb.detectAndCompute(gray, None)
```
- The object gives **459** keypoints and the scene gives **1,984** (its limit is set to 2,000).
- **Circle size** = the area being described. **Line** = the direction (angle) of the keypoint.
- ORB searches 8 smaller and smaller copies of the image (a **pyramid**), so it can match objects of different sizes. Keypoints per level: `109, 90, 75, 63, 52, 44, 20, 6`.
- The strongest keypoint is at `(136.8, 167.0)`, on level 2, with size **44.6** (`31 × 1.2² = 44.6`) and angle **33.1°**.
- **Lesson from testing:** with only 500 keypoints for the scene, the clutter used up many of them, and only 27.2 % of the best matches were correct. With 2,000 it is 68.2 %.

---

### 8. Micro detail: a descriptor is 256 bits
![descriptor zoom](output/pixel_zoom_descriptor.png)

```python
bits = np.unpackbits(descriptors[i])       # 32 bytes -> 256 zeros and ones
different = np.count_nonzero(bits_a ^ bits_b)
```
- Every bit answers one question: "is point A darker than point B?" for a fixed pair of points near the keypoint.
- **Left and middle:** the same point in the poster and in the scene. The codes look almost identical.
- **Right (XOR):** 1 where the bits differ. Only **9 of 256** are different, even though the poster is rotated, smaller, darker and noisier.
- The same keypoint compared with **all** scene keypoints differs in **128.3** bits on average. That is about half, like random coin flips.
- The first byte is `87` in both images, which is `01010111` in bits.

---

### 9. All best matches
![all matches](output/matches_all.png)

```python
matches = cv2.BFMatcher(cv2.NORM_HAMMING).match(d1, d2)
```
- "Brute force": every object keypoint is compared with every scene keypoint, `459 × 1,984 = 910,656` comparisons.
- **Green = correct** (within 4 px of the true position), **red = wrong**.
- **313 of 459** are correct (**68.2 %**). Every keypoint gets a best match, even if its real partner was never found.
- The from-scratch NumPy version finds the same best distance as OpenCV for **100 %** of the keypoints.

---

### 10. Are small distances better?
![distance histogram](output/distance_histogram.png)

- Correct matches differ in **33.9** bits on average, wrong ones in **50.9**.
- Below 20 bits every match is correct. Above 65 bits every match is wrong.
- In the middle the colors overlap, so a simple rule like "distance below 45" would still keep wrong matches. We need a smarter test.

---

### 11. Ratio test
![ratio matches](output/matches_ratio.png)

```python
pairs = matcher.knnMatch(d1, d2, k=2)                     # best and second best
good = [a for a, b in pairs if a.distance < 0.75 * b.distance]
```
- Idea: a real match should be **clearly better** than the second best one.
- Kept example: best 44, second 60 → `44 / 60 = 0.73` ✅
- Rejected example: best 77, second 77 → `1.00` ❌ (two places look equally good, so we cannot trust either).
- Matches: **459 → 193**. Correct: **68.2 % → 96.9 %** (187 of 193).
- The price: some correct matches are thrown away too (313 → 187). Fewer but reliable is better here.

---

### 12. RANSAC: keep only matches that agree
![ransac matches](output/matches_ransac.png)

```python
H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
```
- RANSAC picks 4 random matches, computes a perspective transform (Day 11), and counts how many other matches agree within 3 px. It repeats this and keeps the best one.
- **183 of 193** matches agree (**inliers**), and all 183 are correct.
- Wrong matches point in random directions, so they cannot agree with each other.

---

### 13. Object found
![object found](output/object_found.png)

```python
corners = cv2.perspectiveTransform(poster_corners, H)
cv2.polylines(scene, [corners], True, (0, 255, 0), 4)
```

| Corner | Found | True | Error |
|---|---|---|---|
| top-left | (172.4, 157.5) | (168.8, 155.7) | 4.05 px |
| top-right | (360.9, 77.1) | (361.1, 76.3) | 0.83 px |
| bottom-right | (482.9, 316.8) | (481.2, 316.3) | 1.78 px |
| bottom-left | (291.3, 417.1) | (290.9, 417.7) | 0.68 px |

- The mean corner error is only **1.83 px** in a 640 × 480 image.
- The top-left corner is the worst (**4.05 px**). There are no matched points right at the corner, so its position is a guess based on points further inside.
- If fewer than 15 matches agree, the script prints a warning, because then the position is often wrong.

---

### 14. How much change can ORB survive?
![robustness](output/robustness.png)

- **Rotation:** 280 to 339 correct matches at every angle. ORB turns its test pattern by the keypoint's angle, so rotation hardly matters.
- 0°, 90° and 180° are a little better, because pixels only move to new places and are not blended.
- **Size:** harder. Correct matches drop from **339** (same size) to **190** at ×0.7, **105** at ×0.5 and only **3** at ×0.25.
- At ×0.25 the poster is just 65 × 85 pixels. The small details are gone, so there is almost nothing left to match.

---

## Operations covered
| Operation | Function |
|-----------|----------|
| Harris score | `cv2.cornerHarris(gray, blockSize, ksize, k)` |
| Keep local maximum | `score == cv2.dilate(score, kernel)` |
| ORB keypoints + descriptors | `cv2.ORB_create(nfeatures).detectAndCompute(gray, None)` |
| Draw keypoints | `cv2.drawKeypoints` |
| Hamming distance | `np.unpackbits`, XOR, count the ones |
| Match descriptors | `cv2.BFMatcher(cv2.NORM_HAMMING).match / knnMatch` |
| Ratio test | `best.distance < 0.75 * second.distance` |
| Find position with RANSAC | `cv2.findHomography(src, dst, cv2.RANSAC, 3.0)` |
| Move points with a homography | `cv2.perspectiveTransform` |

## Try it yourself
1. Change `RATIO` to 0.6 and then 0.9. How do the number of matches and the % correct change?
2. Set `SCENE_FEATURES` to 500 and watch the correct matches drop. Then try 5000.
3. Run it on a photo of a book cover, then on a photo of a plain wall or the sky. Why does the second one fail?
