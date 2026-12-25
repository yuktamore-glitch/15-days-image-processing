# Day 12: Hough Transforms

> **Goal:** find straight lines and circles by letting every edge pixel **vote**, then use this to detect lane lines on a road and coins on a tray.

![Day 12 summary](output/day12_summary.png)

---

## What I learned
- An edge image is only a set of white dots. The **Hough transform** tells us which dots form a line or a circle.
- A line is stored as two numbers: **rho** (distance from the top-left corner) and **theta** (angle): `rho = x·cos(theta) + y·sin(theta)`.
- Every edge pixel **votes** for all lines that could pass through it. The cell with the most votes is a real line.
- `HoughLines` gives **endless lines**. `HoughLinesP` gives **segments with end points**, which is usually more useful.
- A **region of interest** matters a lot: here it cuts 30 detected lines down to 12, and all 12 belong to the lanes.
- `HoughCircles` uses the same voting idea, but the votes are for **circle centers**. `param2` sets how strict it is.

## Run
```bash
python Day12_Hough_Transforms/main.py                # generated road + coins
python Day12_Hough_Transforms/main.py my_road.jpg    # your own photo
```
The lane part expects a photo taken from inside a car, with the road in the lower middle.

---

## Step-by-step results (with micro details)

### 0. Original images
| Road (`sample.png`) | Coins (`sample_coins.png`) |
|---|---|
| ![road](sample.png) | ![coins](sample_coins.png) |

- The road is `(400, 640, 3)`: a **solid** left line, a **dashed** right line and a little noise.
- The mountains, the horizon and the pole are there on purpose. They are straight edges too, but they are **not lanes**.
- The tray has **7 coins** with radius 26 to 45 px, plus one **square** that must not be called a circle.
- Both are made in code, so we know the true positions and can measure the error.

---

### 1. Canny edges
![edges](output/edges.png)

```python
blur  = cv2.GaussianBlur(gray, (5, 5), 0)
edges = cv2.Canny(blur, 60, 150)
```
- Only **2,605** of 256,000 pixels are edges. Only these pixels will vote, so the voting is fast.
- Each painted line gives **two** edges: its left side and its right side.
- The border between grass and road is missing. The colors differ, but their **gray** values are close, so Canny sees no strong jump.

---

### 2. Region of interest (ROI)
| Kept area (bright) | Edges inside it |
|---|---|
| ![roi](output/roi.png) | ![edges roi](output/edges_roi.png) |

```python
mask = np.zeros((h, w), np.uint8)
cv2.fillPoly(mask, [trapezoid], 255)
roi = cv2.bitwise_and(edges, mask)
```
- The camera in a car does not move, so the road is always in the same **trapezoid**.
- `bitwise_and` keeps an edge pixel only where the mask is 255.
- Edge pixels: **2,605 → 1,290**. Mountains, horizon and pole are gone.

---

### 3. Micro detail: which pixels are allowed to vote
![pixel zoom edges](output/pixel_zoom_edges.png)

- **Left:** the red box marks an **8 × 8 patch** at `(x=183, y=303)`, on the left lane line.
- **Middle:** gray values go from about **71** (dark road) to **249** (white paint).
- In row 307 the values are `75, 76, 73, 96, 127, 193, 232, 247`. The biggest jump is **127 → 193**.
- **Right:** Canny marks exactly those two pixels (x = 187 and 188) as 255.
- **13 of the 64** pixels are edges. The other 51 do not vote.

---

### 4. How one pixel votes
![voting curves](output/voting_curves.png)

```python
rho = x * np.cos(theta) + y * np.sin(theta)    # one rho for each theta 0..179
```
- Many lines can pass through one pixel, one for each angle. So one pixel becomes a **curve** of votes.
- Take 3 pixels on the same lane edge and use theta = 39° (`cos = 0.7771`, `sin = 0.6293`):

| Pixel (x, y) | x·cos + y·sin | Votes in row |
|---|---|---|
| (260, 217) | 338.62 | **339** |
| (187, 307) | 338.53 | **339** |
| (129, 379) | 338.76 | **339** |

- All three vote for the **same cell** (rho = 339, theta = 39), so their curves cross there.
- **Pixels on one line = curves that cross at one point.** That is the whole trick.

---

### 5. The vote table (accumulator)
![accumulator](output/accumulator.png)

```python
for deg in range(180):
    rho = np.rint(xs * np.cos(t) + ys * np.sin(t)).astype(int)
    acc[:, deg] = np.bincount(rho + max_rho, minlength=2 * max_rho + 1)
```
- The table has shape `(2081, 180)`: 2,081 possible rho values and 180 angles.
- Total votes = 1,290 pixels × 180 angles = **232,200**.
- Strongest left line: **234 votes** (rho = 339, theta = 39°). Strongest right line: **138 votes** (rho = -150, theta = 139°).
- The right line has fewer votes because it is **dashed**, so it has fewer edge pixels.
- **From scratch vs OpenCV:** on 12 lines, 10 vote counts (**83.3 %**) are identical and the other 2 differ by only **1 vote**. In those two, one pixel sits almost exactly on a rounding border (`.5`), so a tiny decimal difference moves its vote to the next row.

---

### 6. Micro detail: votes around the peak
![pixel zoom votes](output/pixel_zoom_votes.png)

- **Right:** each square is one cell of the vote table, with its real vote count.
- The peak is **234**, while the patch average is only **44.9**.
- The cell above it still has **125** votes, because an edge is slightly wobbly and some pixels round to 338.
- Another strong cell is **137** at (342, 37°). It has a slightly different angle, because the painted line gets thinner far away.
- This is why `HoughLines` often returns **several almost equal lines** for one real line.

---

### 7. `cv2.HoughLines`: endless lines
| Full image: 30 lines | Region only: 12 lines |
|---|---|
| ![full](output/hough_lines_full.png) | ![roi](output/hough_lines_roi.png) |

```python
lines = cv2.HoughLines(roi, 1, np.pi / 180, 60)   # rho step, theta step, min votes
```
- A cell needs at least **60 votes** to count as a line.
- Without the ROI we get **30** lines, also on the mountains, the horizon and the pole.
- With the ROI we get **12**, all on the two lanes.
- The lines cross the whole picture, because `(rho, theta)` says nothing about where a line **starts or ends**.

---

### 8. `cv2.HoughLinesP`: segments
![segments](output/hough_segments.png)

```python
segments = cv2.HoughLinesP(roi, 1, np.pi / 180, threshold=20,
                           minLineLength=20, maxLineGap=10)
```
- Each result is `(x1, y1, x2, y2)`, so we know both end points. The **dashes** are now visible as dashes.
- `minLineLength=20` drops tiny pieces. `maxLineGap=10` joins pieces that are up to 10 px apart.
- **18 segments: 6 left** (red) and **12 right** (blue).
- They are sorted by slope. In images **y grows downward**, so the left lane `/` has a **negative** slope and the right lane `\` a positive one.
- Nearly flat segments (`|slope| < 0.5`) would be ignored. Here there were **0**.

---

### 9. Lane lines
![lane lines](output/lane_lines.png)

```python
fit = np.polyfit(ys, xs, 1, w=np.sqrt(lengths))   # x = m*y + c, long segments count more
```
- All segments of one side are joined into **one line**. This also fills the gaps between the dashes.
- We fit `x = m·y + c` (not `y = m·x + c`) because lanes are steep, and a vertical line has no normal slope.
- Example for the left lane: `x = -0.796·y + 435.4`. At the bottom, y = 399, this gives x ≈ **117.9**.

| Lane | Found x (bottom, top) | True x (bottom, top) | Error |
|---|---|---|---|
| Left | 117.9, 292.2 | 120.0, 292.1 | 2.1 px, 0.0 px |
| Right | 542.3, 352.6 | 540.0, 353.5 | 2.3 px, 1.0 px |

- The lane is **424 px** wide at the bottom and its center is at x = 330. The image center is 320, so the car is **10 px left** of the lane center. Lane-keeping systems use a number like this to steer.

---

### 10. Circles: how strict should we be?
![param2](output/circles_param2.png)

```python
cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, dp=1, minDist=50,
                 param1=120, param2=30, minRadius=20, maxRadius=60)
```
- `param2` is the number of votes a circle center needs.
- **8 (too low): 9 circles.** Two are false: one on the empty tray and one on the square.
- **30 (good): 7 circles**, exactly the 7 coins.
- **70 (too high): 6 circles.** The smallest coin is lost, because a small circle has fewer edge pixels to vote.

---

### 11. Coins found
![circles](output/circles.png)

- Every coin is found with a **center error of 0.7 px**, and every radius is within **0.4 px**.
- Example: true `(80, 85, r=45)` → found `(79.5, 84.5, r=45.3)`.
- The square is ignored: its edges do not point to one common center.
- `minDist=50` stops OpenCV from reporting the same coin twice.

---

### 12. Edges used for circle voting
![coin edges](output/coin_edges.png)

```python
coin_gray  = cv2.medianBlur(gray, 5)
coin_edges = cv2.Canny(coin_gray, 60, 120)
```
- **2,131** edge pixels: 7 circles and the square.
- The median blur (Day 6) removes the noise first, so the empty tray has no edges.
- Each edge pixel will now ask: "If I am on a circle with radius 45, where could its center be?"

---

### 13. Micro detail: votes for circle centers
![pixel zoom circle votes](output/pixel_zoom_circle_votes.png)

```python
cx = xs - radius * np.cos(t)      # all possible centers are on a circle
cy = ys - radius * np.sin(t)      # around the edge pixel
np.add.at(acc, (cy, cx), 1)
```
- **Middle:** only the two coins with radius 45 get a bright dot. Coins with another radius only make a dark ring, because their votes **miss** the center.
- **Right:** the peak has **80 votes** at `(80, 84)`, and cells only 4 px away have about 11 to 19.
- The from-scratch peak is **0.7 px** from OpenCV's center `(79.5, 84.5)`.
- Our version needs a **known radius**. OpenCV also finds the radius. It is faster too, because it uses the gradient direction (Day 8) and votes only along that direction.

---

## Operations covered
| Operation | Function |
|-----------|----------|
| Edges | `cv2.Canny(blur, 60, 150)` |
| Region of interest | `cv2.fillPoly` + `cv2.bitwise_and` |
| Endless lines | `cv2.HoughLines(edges, 1, np.pi/180, votes)` |
| Lines with vote counts | `cv2.HoughLinesWithAccumulator` |
| Line segments | `cv2.HoughLinesP(edges, 1, np.pi/180, threshold, minLineLength=, maxLineGap=)` |
| Circles | `cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, ...)` |
| Vote table from scratch | `np.bincount` (lines), `np.add.at` (circles) |
| Join segments into one line | `np.polyfit(ys, xs, 1, w=...)` |
| Transparent overlay | `cv2.addWeighted` |

## Try it yourself
1. Change `threshold` in `main()` from 60 to 30, then to 150. How many lines do you get, and which lane disappears first?
2. Set `maxLineGap=60` in `cv2.HoughLinesP`. What happens to the dashes on the right?
3. Change the radius in `hough_circle_numpy` to 32. Which coins light up now?
