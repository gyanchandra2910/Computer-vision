# Computer Vision

Computer vision coursework by Gyan Chandra. The labs cover image filtering, Fourier transforms, segmentation, stereo matching, homography, and feature-based recognition with Python and OpenCV.

## Labs

| Lab | Exercise |
| --- | --- |
| 01 | [Webcam object detection in Google Colab](labs/lab-01-webcam-object-detection/webcam-object-detection.ipynb) |
| 02 | Spatial filtering with [OpenCV](labs/lab-02-spatial-filtering/opencv-filters.ipynb) and [from scratch](labs/lab-02-spatial-filtering/filters-from-scratch.ipynb) |
| 03 | [Fourier magnitude and phase](labs/lab-03-image-transforms/fourier-magnitude-and-phase.ipynb), [denoising](labs/lab-03-image-transforms/noise-and-denoising.ipynb), and [edge detection](labs/lab-03-image-transforms/edge-detection.ipynb) |
| 04 | [Image sharpening with Canny and Marr–Hildreth edges](labs/lab-04-image-sharpening/) |
| 05 | [Foreground segmentation and image blending](labs/lab-05-image-blending/) |
| 06 | [Watershed segmentation and connected-component counting](labs/lab-06-watershed-segmentation/) |
| 07 | [Stereo disparity and ground-truth comparison](labs/lab-07-stereo-disparity/stereo-disparity.ipynb) |
| 08 | [Checkerboard rectification with a homography](labs/lab-08-image-rectification/image-rectification.ipynb) |
| 09 | [Video dataset collection](labs/lab-09-video-dataset/) |
| 10 | [Depth-based bokeh from a stereo image pair](labs/lab-10-bokeh-effect/) |
| 11 | [SIFT face recognition with Euclidean descriptor matching](labs/lab-11-sift-face-recognition/) |

## Run the labs

Set up the shared environment for Labs 02–08 with Python 3.12. On Windows, create the environment and start JupyterLab from the repository root.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m jupyterlab
```

On macOS and Linux, use `python3 -m venv .venv` and `.venv/bin/python` for the last two commands. Open each notebook from its lab directory so that its relative paths resolve. The desktop apps in Labs 04 and 05 require Tkinter and a desktop display.

Lab 01 uses the Google Colab webcam API. Labs 10 and 11 have their own requirements and launch instructions in their folders. Lab 07 downloads benchmark inputs from Middlebury. Lab 11 requires a local face dataset.

## Study materials

- [Study notes and worked examples](notes/)
- [Lecture slides and revision packs](slides/)
- [Textbook PDFs and dataset sources](references/)
