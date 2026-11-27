# Weeks 1–3 Lab: Image Pixels, Filters, and Edges

Name: Aziz Ahmed  
Roll No: 2k24/CSEE/20  
Initials on card: AA

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run

From the repository root:

```bash
python3 weeks01-03_image_lab.py
```

Screenshot of a successful run: ![Terminal output of the lab run](docs/run_output.png)

This reads `images/original.jpg` and writes `outputs/pixel_views.png`, `outputs/adjustments.png`, and `outputs/blur_and_edges.png`. No GUI window is opened.

## Task 1: Image data

Fill these in from the script's printed output:

| Property | Value |
|---|---|
| Width | 1280 |
| Height | 960 |
| Channels | 3 |
| NumPy shape | [960, 1280, 3] |
| Pixel count | 1,228,800 |
| Estimated size (8 bits/channel) | 3,686,400 bytes |
| Loaded color order | BGR |

Explanation: In NumPy the shape is (height, width, channels): rows come first, so height is `shape[0]` and width is `shape[1]`. Pixel count is width × height, and the estimated size is pixel count × channels × 1 byte. `cv2.imread` returns channels in Blue, Green, Red order, so I convert to RGB before showing the image with Matplotlib.

## Task 2: Color and resolution (`outputs/pixel_views.png`)

- Downsampled size: 640 × 480 (half the original width and height)
- One detail lost when downsampled: The small printed text on the red Sooper biscuit wrapper ("The Nation's Favourite", "Rs. 20") and the fine technical specifications printed on the white Vivo charger adapter become blurry and unreadable.
- One channel difference: The red Sooper biscuit wrapper appears very bright (high intensity) in the Red channel, whereas it turns very dark in both the Green and Blue channels; similarly, the blue stapler body appears brighter in the Blue channel than in the Red channel.

## Task 3: Adjustments (`outputs/adjustments.png`)

- Brightness: add 40 to each grayscale pixel, clip to 0–255
- Contrast: multiply by 1.5, clip to 0–255
- Threshold: 127; pixels greater than 127 become white (255), all others black (0)
- Observations: Adding +40 brightness washes out the light silver HP laptop lid and white desk background near 255, while multiplying contrast by 1.5 makes the dark smartphone screen and stapler shadows deeper black while clipping bright surfaces. In the binary threshold (> 127) image, the dark smartphone, blue stapler, red biscuit packet, and watch dial turn completely solid black (0), whereas the silver laptop lid and white charger turn solid white (255), removing all mid-tone shading and texture.

## Task 4: Blur and edges (`outputs/blur_and_edges.png`)

- Mean blur kernel: 5×5; Sobel kernel size 3, gradient magnitude scaled to 0–255
- Edge comparison: The rectangular outer border of the black smartphone and the circular HP logo in the center of the laptop lid show sharp, thin high-contrast outlines in the original Sobel edge map, whereas in the blurred Sobel edge map those edges become noticeably thicker, softer, and slightly lower in peak intensity.
- Detail reduced by blur: The fine surface grain on the silver laptop lid, small scratches/stains on the white charger, and small lettering on the biscuit wrapper are smoothed out by the 5×5 mean blur, eliminating noisy micro-edges in the resulting Sobel gradient image.

## Summary of observations

Splitting an RGB image into individual color channels highlights how strongly specific object colors—such as the red biscuit wrapper and blue stapler—respond to their corresponding wavelength channels, while downsampling by 50% discards fine text and surface textures. Point-wise intensity adjustments like brightness, contrast, and binary thresholding demonstrate the trade-off between enhancing global separation and losing mid-gray detail through clipping. Finally, applying a 5×5 mean blur before Sobel edge detection suppresses background surface noise and small lettering while preserving major object boundaries like the smartphone, stapler, watch, and laptop edges.

## Sources

- OpenCV documentation: https://docs.opencv.org/
- NumPy documentation: https://numpy.org/doc/
- Matplotlib documentation: https://matplotlib.org/stable/
