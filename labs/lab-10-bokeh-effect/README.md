# Lab 10 · Stereo bokeh

Estimate relative depth from a rectified stereo pair and use it to blur the background while preserving the foreground. The app shows the depth map and foreground mask and lets you save the bokeh image.

## Run the app

On Windows, run `.\RUN_LAB10.bat` from this directory. The launcher creates a local Python environment and installs the dependencies on first run.

For a manual setup, create and activate a Python 3.12 virtual environment. Install the requirements and start the app.

```bash
python -m pip install -r requirements.txt
python app.py
```

Open the local address printed in the terminal and select **Generate Bokeh** to try the included pair. For your own scene, upload left and right images of the same size that are horizontally rectified. The foreground cutoff controls which depth range stays sharp. The blur radius controls the amount of background defocus.

The [notebook](stereo-bokeh.ipynb) explains the algorithm and reproduces the demo. The [sample comparison](results/comparison.png) shows the reference, relative depth, foreground mask, and output. Depth is reported on a relative scale because the focal length and camera baseline are unknown.

## Sample data

The sample pair uses `im2.png` and `im6.png` from the Teddy scene of the [Middlebury 2003 stereo dataset](https://vision.middlebury.edu/stereo/data/scenes2003/). Cite D. Scharstein and R. Szeliski, “High-accuracy stereo depth maps using structured light,” *CVPR*, 2003.
