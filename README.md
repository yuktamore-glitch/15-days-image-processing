# 15 Days of Image Processing Challenge

One small, hands-on image processing project every day for 15 days, using **Python, OpenCV, NumPy and Matplotlib**.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

Each day lives in its own folder. Run a day with:

```bash
python Day01_Image_Basics/main.py
```

Outputs are written to each day's `output/` folder.

## Roadmap

| Day | Topic | Project | Status |
|-----|-------|---------|--------|
| 01 | Image basics | Load, inspect, convert, resize, crop, rotate, flip & save images | ✅ |
| 02 | Pixels & color spaces | RGB / HSV / LAB channels, color-based object masking | ✅ |
| 03 | Brightness & contrast | Point operations, gamma correction, image negatives | ✅ |
| 04 | Histograms | Histogram plotting, equalization, CLAHE | ✅ |
| 05 | Thresholding | Global, Otsu & adaptive thresholding — document scanner prep | ✅ |
| 06 | Smoothing filters | Mean, Gaussian, median, bilateral — noise removal | ✅ |
| 07 | Sharpening & convolution | Write your own 2D convolution, custom kernels | ✅ |
| 08 | Edge detection | Sobel, Laplacian, Canny — pencil sketch effect | ✅ |
| 09 | Morphology | Erosion, dilation, opening, closing — clean binary masks | ✅ |
| 10 | Contours | Find, draw & measure shapes — coin/object counter | ✅ |
| 11 | Geometric transforms | Affine & perspective warp — document scanner | ✅ |
| 12 | Hough transforms | Line & circle detection — lane lines | ✅ |
| 13 | Feature detection | Harris, ORB keypoints & matching | ✅ |
| 14 | Image stitching / blending | Panorama or seamless cloning | ✅ |
| 15 | Capstone | Face detection / cartoonizer / mini photo editor app | ✅ |

## Progress log

- **Day 01** — Image basics: reading, inspecting, grayscale, resize, crop, rotate, flip, pixel edits, saving.
- **Day 02**: Pixels & color spaces: HSV/LAB channels, NumPy HSV from scratch, and a hue mask that finds red objects even in shadow.
- **Day 03**: Brightness & contrast: brightness, contrast, min-max stretching and gamma LUTs (all re-built in NumPy), plus the uint8 overflow trap (NumPy wraps, OpenCV clips).
- **Day 04**: Histograms: histogram + CDF, equalization re-built in NumPy (identical to OpenCV), CLAHE clip limits vs noise, and color-safe equalization on Y / L only.
- **Day 05**: Thresholding: global vs Otsu vs adaptive on a shadowed invoice (18.9 % / 37.3 % / 0.2 % pixels wrong), Otsu and adaptive-mean re-built in NumPy (identical to OpenCV), and a tiny pre-blur that removes 587 of 591 noise specks.
- **Day 06**: Smoothing filters: mean, Gaussian, median and bilateral on Gaussian vs salt & pepper noise (median wins salt & pepper at 32.3 dB, bilateral wins Gaussian noise at 32.3 dB and keeps edges sharp), with mean, median and one bilateral pixel re-built in NumPy (identical to OpenCV).
- **Day 07**: Sharpening & convolution: 2D convolution written from scratch in NumPy (identical to cv2.filter2D), correlation vs convolution shown with an impulse, 7 custom kernels, and unsharp masking that lifts a blurry image from 27.59 to 31.29 dB (with visible halos at amount 3.0).
- **Day 08**: Edge detection: Sobel (re-built in NumPy, identical to cv2.Sobel), gradient magnitude and direction, Laplacian noise blow-up (std 1.44 blurred vs 17.77 noisy), Canny at three thresholds (only the low one finds the faint square), pixel-level Canny thinning, and a pencil sketch effect.
- **Day 09**: Morphology: erosion and dilation re-built in NumPy as min / max filters (identical to OpenCV), opening + closing that cut a noisy mask from 1,256 to 33 wrong pixels and 258 to the true 11 objects, top-hat / black-hat / gradient, and a 7x7 opening that separates two touching circles.
- **Day 10**: Contours: RETR_EXTERNAL vs RETR_TREE (17 vs 19 contours, holes found via the hierarchy), an area filter that drops 5 dust specks, area / perimeter / centroid re-built in NumPy (identical to OpenCV), shape labels with approxPolyDP, and a coin counter that finds 8 coins = 36 Rs.
- **Day 11**: Geometric transforms: translation, rotation, shear and 3-point affine warps, affine vs perspective on a grid (parallel lines stay parallel only with affine), nearest vs bilinear at pixel level, and a document scanner that finds the page corners within 1 px and flattens it (95.4 % agreement with the true page), with getPerspectiveTransform and warpPerspective re-built in NumPy (99.99 % identical).
- **Day 12**: Hough transforms: a line vote table re-built in NumPy (within 1 vote of OpenCV), HoughLines vs HoughLinesP, a region of interest that cuts 30 lines to 12, a lane detector within 2.3 px of the true lanes, and HoughCircles that finds all 7 coins and ignores a square.
- **Day 13**: Feature detection: Harris corners and Hamming matching re-built in NumPy (matching OpenCV), ORB keypoints with 256-bit descriptors, a ratio test that lifts correct matches from 68.2 % to 96.9 %, and RANSAC that finds a rotated poster in a cluttered scene within 1.83 px on average.
- **Day 14**: Image stitching / blending: two overlapping photos joined into a panorama with SIFT + RANSAC (1.85 px mean corner error), gain + feather blending that cuts the seam jump from 32.44 to 1.86 gray levels (feather re-built in NumPy, identical to OpenCV), multi-band blending with Laplacian pyramids, and a balloon pasted into the sky with seamless cloning (Poisson solver re-built in NumPy).
- **Day 15**: Capstone: a mini photo editor that finds 3 of 3 faces with skin color, shape and eye checks (and 0 of 3 under blue light), a cartoon effect with k-means re-built in NumPy (matching OpenCV), and 8 edits that can be chained into a recipe.
