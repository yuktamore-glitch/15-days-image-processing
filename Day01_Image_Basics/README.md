# Day 01 — Image Basics

## What I learned
- An image is just a **NumPy array**: `(height, width, channels)` of `uint8` values 0–255.
- **OpenCV loads images as BGR**, not RGB — convert before showing with Matplotlib.
- Cropping is plain array slicing: `img[y1:y2, x1:x2]` (rows first, then columns).
- Slicing shares memory — use `.copy()` before editing.
- Grayscale = 1 channel; color = 3 channels (B, G, R).

## Operations covered
| Operation | Function |
|-----------|----------|
| Read / write | `cv2.imread`, `cv2.imwrite` |
| Color conversion | `cv2.cvtColor(img, cv2.COLOR_BGR2GRAY / BGR2RGB)` |
| Resize | `cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)` |
| Crop | `img[y1:y2, x1:x2]` |
| Rotate | `cv2.getRotationMatrix2D` + `cv2.warpAffine` |
| Flip | `cv2.flip(img, 1)` |
| Negative | `255 - img` |
| Channels | `cv2.split`, `cv2.merge` |

## Run
```bash
python Day01_Image_Basics/main.py                 # generated sample image
python Day01_Image_Basics/main.py my_photo.jpg    # your own image
```

## Result
![Day 01 summary](output/day01_summary.png)

## Try it yourself
1. Run it on your own photo.
2. Rotate by 90° using `cv2.rotate` and compare with `warpAffine`.
3. Make a 2×2 mirrored "kaleidoscope" using `cv2.flip` and `np.hstack` / `np.vstack`.
