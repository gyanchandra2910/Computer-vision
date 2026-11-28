"""Assignment 10 - Bokeh Effect Tool. Gyan Chandra."""
from pathlib import Path
import os
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
from urllib.request import urlopen
from io import BytesIO
import cv2
import numpy as np
from PIL import Image


def load_sample():
    """Download the rectified Middlebury Teddy pair once; no ground truth is used."""
    folder = Path(__file__).resolve().parent / "sample_images"
    folder.mkdir(exist_ok=True)
    base = "https://vision.middlebury.edu/stereo/data/scenes2003/newdata/teddy/"
    images = []
    for name, remote in (("left.png", "im2.png"), ("right.png", "im6.png")):
        path = folder / name
        if not path.exists():
            with urlopen(base + remote, timeout=45) as response:
                data = response.read()
            with Image.open(BytesIO(data)) as image:
                image.verify()
            path.write_bytes(data)
        with Image.open(path) as image:
            images.append(np.array(image.convert("RGB")))
    return images


def estimate_disparity(left, right):
    """Estimate left-view disparity in pixels from an aligned stereo pair."""
    if left is None or right is None:
        raise ValueError("Upload both the left and right images of the same scene.")
    left = np.asarray(left, dtype=np.uint8)
    right = np.asarray(right, dtype=np.uint8)
    if left.shape != right.shape or left.ndim != 3 or left.shape[2] != 3:
        raise ValueError("Both inputs must be RGB images with identical dimensions.")
    h, w = left.shape[:2]
    if min(h, w) < 96:
        raise ValueError("Use images at least 96 pixels wide and high.")
    # Resize both views by the same factor to limit processing time and memory.
    scale = min(1.0, 960.0 / max(h, w))
    if scale < 1:
        size = (round(w * scale), round(h * scale))
        left = cv2.resize(left, size, interpolation=cv2.INTER_AREA)
        right = cv2.resize(right, size, interpolation=cv2.INTER_AREA)
    h, w = left.shape[:2]
    if min(h, w) < 64:
        raise ValueError("The image aspect ratio is too extreme for stereo matching.")
    gray_l = cv2.cvtColor(left, cv2.COLOR_RGB2GRAY)
    gray_r = cv2.cvtColor(right, cv2.COLOR_RGB2GRAY)
    # OpenCV requires numDisparities to be a positive multiple of 16.
    count = min(192, max(16, int(np.ceil(w * 0.16 / 16)) * 16))
    count = min(count, ((w - 16) // 16) * 16)
    block = 5
    matcher = cv2.StereoSGBM_create(
        minDisparity=0, numDisparities=count, blockSize=block,
        P1=8 * block**2, P2=32 * block**2,
        disp12MaxDiff=1, preFilterCap=31, uniquenessRatio=8,
        speckleWindowSize=80, speckleRange=2,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )
    right_matcher = cv2.ximgproc.createRightMatcher(matcher)
    raw_l = matcher.compute(gray_l, gray_r)
    raw_r = right_matcher.compute(gray_r, gray_l)
    # WLS uses the colour edges and the second disparity to refine boundaries.
    wls = cv2.ximgproc.createDisparityWLSFilter(matcher)
    wls.setLambda(8000.0)
    wls.setSigmaColor(1.2)
    filtered = wls.filter(raw_l, left, None, raw_r)
    disparity = filtered.astype(np.float32) / 16.0
    # Stereo cannot match the leftmost search border. Crop to the matcher ROI
    # instead of showing invented depth over that wide, unmatched strip.
    x0, y0, rw, rh = wls.getROI()
    crop = np.s_[y0:y0 + rh, x0:x0 + rw]
    left, right = left[crop].copy(), right[crop].copy()
    disparity = disparity[crop].copy()
    confidence = wls.getConfidenceMap()[crop]
    h, w = disparity.shape
    valid = (disparity > 0) & (disparity < count)
    valid &= confidence > 32
    coverage = float(valid.mean())
    if coverage < 0.15:
        raise ValueError(
            "Too few reliable stereo matches. Check left/right order, horizontal "
            "alignment and image texture. Use the sample pair to test the app."
        )
    # Interpolation is only a rendering approximation for occlusions/invalid pixels.
    # It is not a new measurement of depth in those regions.
    filled = disparity.copy()
    x = np.arange(w)
    good_rows = np.flatnonzero(valid.any(axis=1))
    for y in good_rows:
        filled[y] = np.interp(x, x[valid[y]], disparity[y, valid[y]])
    for y in np.flatnonzero(~valid.any(axis=1)):
        nearest = good_rows[np.argmin(np.abs(good_rows - y))]
        filled[y] = filled[nearest]
    near_low, near_high = np.percentile(disparity[valid], [2, 98])
    if near_high - near_low < 1.0:
        raise ValueError("Insufficient depth variation to separate foreground and background.")
    return {
        "left": left, "right": right, "disparity": filled,
        "valid": valid, "coverage": coverage,
        "low": float(near_low), "high": float(near_high),
        "crop": (int(x0), int(y0), int(rw), int(rh)),
    }


def disk_kernel(radius):
    """Circular aperture point-spread function, normalized to preserve brightness."""
    radius = max(1, int(radius))
    y, x = np.ogrid[-radius:radius + 1, -radius:radius + 1]
    kernel = (x*x + y*y <= radius*radius).astype(np.float32)
    return kernel / kernel.sum()


def render_bokeh(state, foreground_cutoff=55, max_radius=18):
    """Keep the near region sharp and progressively blur more distant background."""
    if state is None:
        raise ValueError("Compute depth first.")
    rgb = state["left"]
    disparity = state["disparity"]
    lo, hi = state["low"], state["high"]
    cutoff = lo + float(foreground_cutoff) / 100.0 * (hi - lo)
    foreground = (disparity >= cutoff).astype(np.uint8)
    # Fill tiny gaps in the near region without growing it with a large dilation.
    foreground = cv2.morphologyEx(
        foreground, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)
    )
    if foreground.mean() < 0.005 or foreground.mean() > 0.98:
        raise ValueError("Adjust the depth threshold to obtain foreground and background.")

    max_radius = int(max_radius)
    # For fixed near focus, defocus increases with inverse-depth/disparity difference.
    radius_map = max_radius * np.clip(
        (cutoff - disparity) / max(cutoff - lo, 1e-6), 0.0, 1.0
    )
    # Blur in approximately linear light so bright points produce natural disk bokeh.
    linear = (rgb.astype(np.float32) / 255.0)**2.2
    background = 1.0 - foreground.astype(np.float32)
    weighted = linear * background[..., None]
    if max_radius == 0:
        output = rgb.copy()
    else:
        radii = np.unique(np.rint(np.linspace(0, max_radius, 6)).astype(int))
        blurred = []
        for radius in radii:
            if radius == 0:
                blurred.append(linear)
                continue
            kernel = disk_kernel(radius)
            numerator = cv2.filter2D(weighted, -1, kernel)
            denominator = cv2.filter2D(background, -1, kernel)
            # Excluding foreground prevents its colour leaking into the blurred BG.
            image = numerator / np.maximum(denominator[..., None], 1e-6)
            image[denominator < 1e-6] = linear[denominator < 1e-6]
            blurred.append(image)
        softened = np.zeros_like(linear)
        for i in range(len(radii) - 1):
            low, high = radii[i:i + 2]
            region = (radius_map >= low) & (radius_map <= high)
            if i:
                region &= radius_map > low
            mix = np.clip((radius_map - low) / (high - low), 0, 1)[..., None]
            blend = blurred[i] * (1 - mix) + blurred[i + 1] * mix
            softened[region] = blend[region]
        # A narrow transition outside the foreground softens the compositing edge.
        alpha = cv2.GaussianBlur(foreground.astype(np.float32), (0, 0), 1.0)
        alpha[foreground == 1] = 1.0
        composite = linear * alpha[..., None] + softened * (1 - alpha[..., None])
        output = np.uint8(np.clip(composite, 0, 1)**(1/2.2) * 255 + 0.5)
        output[foreground == 1] = rgb[foreground == 1]

    # Relative depth only: f and B are unknown, so values are not metres.
    depth = 1.0 / np.maximum(disparity, 1e-3)
    z_near, z_far = 1.0 / hi, 1.0 / lo
    depth_normalized = np.clip((depth - z_near) / (z_far - z_near), 0, 1)
    depth_image = cv2.applyColorMap(
        np.uint8((1 - depth_normalized) * 255), cv2.COLORMAP_TURBO
    )
    depth_image = cv2.cvtColor(depth_image, cv2.COLOR_BGR2RGB)
    mask_image = foreground * 255
    return output, depth_image, mask_image


# The bundled sample works offline after the dependencies are installed.
try:
    sample_left, sample_right = load_sample()
except Exception:
    sample_left = sample_right = None

import tempfile
import gradio as gr


def process_pair(left, right, cutoff, radius):
    try:
        state = estimate_disparity(left, right)
        bokeh, depth, mask = render_bokeh(state, cutoff, radius)
    except ValueError as error:
        raise gr.Error(str(error)) from error
    filename = Path(tempfile.mkdtemp(prefix="bokeh_")) / "bokeh_output.png"
    Image.fromarray(bokeh).save(filename)
    h, w = bokeh.shape[:2]
    message = (
        f"**Done.** Output: {w} × {h} pixels, cropped to the valid stereo overlap. "
        "The white mask region is preserved sharp. Depth is relative, not metres."
    )
    return state["left"], bokeh, depth, mask, str(filename), message


def clear_result():
    return None, None, None, None, None, "Inputs changed. Click Generate Bokeh."


with gr.Blocks(title="Assignment 10 | Bokeh Effect Tool",
               theme=gr.themes.Soft(primary_hue="teal")) as demo:
    gr.Markdown(
        "# Bokeh Effect Tool\n"
        "Upload a **rectified left/right stereo pair** of the same static scene. "
        "Keep image dimensions equal and corresponding points on the same rows. "
        "Use the loaded Middlebury Teddy sample or upload your own pair."
    )
    with gr.Row():
        left_input = gr.Image(value=sample_left, type="numpy", image_mode="RGB",
                              sources=["upload"], label="Left image", height=240)
        right_input = gr.Image(value=sample_right, type="numpy", image_mode="RGB",
                               sources=["upload"], label="Right image", height=240)
    with gr.Row():
        cutoff_control = gr.Slider(10, 90, value=55, step=1,
            label="Foreground depth cutoff (%)",
            info="Higher values keep only the nearer region sharp.")
        radius_control = gr.Slider(0, 30, value=18, step=1,
            label="Maximum background blur radius (pixels)")
    with gr.Row():
        generate_button = gr.Button("Generate Bokeh", variant="primary")
        sample_button = gr.Button("Reset to sample pair")
    status = gr.Markdown("Ready. Click Generate Bokeh to process the sample or your uploaded pair.")
    with gr.Row():
        reference_output = gr.Image(label="Original left view (stereo overlap)",
                                     interactive=False, height=300, format="png")
        bokeh_output = gr.Image(label="Bokeh output", interactive=False,
                               height=300, format="png")
    with gr.Row():
        depth_output = gr.Image(label="Estimated relative depth: warm = near, cool = far",
                               interactive=False, height=230, format="png")
        mask_output = gr.Image(label="Depth-based foreground mask: white = sharp",
                              interactive=False, height=230, format="png")
    download_output = gr.File(label="Download Bokeh PNG", interactive=False)
    outputs = [reference_output, bokeh_output, depth_output,
               mask_output, download_output, status]
    generate_button.click(process_pair,
        inputs=[left_input, right_input, cutoff_control, radius_control],
        outputs=outputs, api_name="generate_bokeh")
    sample_button.click(lambda: (sample_left.copy(), sample_right.copy()),
                        outputs=[left_input, right_input])
    left_input.change(clear_result, outputs=outputs)
    right_input.change(clear_result, outputs=outputs)



if __name__ == "__main__":
    demo.launch(inbrowser=True, show_error=True)
