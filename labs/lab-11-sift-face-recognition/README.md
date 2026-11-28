# Lab 11 · SIFT face recognition

A Tkinter desktop app and [notebook](sift-face-recognition.ipynb) demonstrate face recognition using SIFT descriptors. YuNet locates faces. The recognition step scores reference images with Euclidean descriptor matching and Lowe’s ratio test.

## Prepare the dataset

The original local lab keeps face photos, training descriptors, and predictions on the machine. To run the app from a clone, place your own face crops in the layout below. The assignment expects ten images per training class and up to two separate test images per class. Use the class names in `face_engine.py` under `PERSON_IDS`.

```text
dataset/
  train/
    Gyan_Chandra/
    Person_02/
    ... through Person_10/
  test/
    Gyan_Chandra/
    Person_02/
    ... through Person_10/
```

The notebook’s optional training consistency check reads original photos from `uploaded_photos/`. The dataset used for the coursework included nine identities from [Ara V. Nefian’s Georgia Tech Face Database](https://anefian.com/research/face_reco.htm). Subject folders `s01` through `s09` map to `Person_02` through `Person_10`. Images 01–10 were used for training and images 11–12 for testing.

## Run the app

Use Python 3.12 with Tkinter. On Windows, run `.\RUN_APP.bat` from this directory. It creates a local environment and installs dependencies on the first run. The optional `--check` flag verifies that the desktop window, model, and local dataset load.

For manual setup, activate a virtual environment, install the requirements, and start the app.

```bash
python -m pip install -r requirements.txt
python app.py
```

The app builds the SIFT descriptor model from the local training images on first launch. Select an image or capture a webcam frame to recognize it. Use **Evaluate test set** to score the held-out images and **SIFT matches** to inspect the last prediction. The bundled YuNet detector comes with its [license](model/YuNet_LICENSE.txt).
