"""Assignment 11 - SIFT face recognition. Gyan Chandra."""
from pathlib import Path
from collections import Counter
import csv
import hashlib
import json
import time
import cv2
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
PERSON_IDS = ["Gyan_Chandra"] + [f"Person_{i:02d}" for i in range(2, 11)]
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
PARAMETERS = {"image_size": 200, "nfeatures": 400, "contrast_threshold": 0.02,
              "ratio_threshold": 0.75, "minimum_good_matches": 3}
cv2.setNumThreads(2)
cv2.setRNGSeed(42)
_DETECTOR = None


def read_image(path):
    image = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot read image: {path}")
    return image


def image_files(folder):
    folder = Path(folder)
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS) if folder.exists() else []


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pixel_digest(image):
    return hashlib.sha256(str(image.shape).encode() + image.tobytes()).hexdigest()


def crop_face(image):
    """YuNet detects a face only. Identity recognition uses SIFT + Euclidean matching."""
    global _DETECTOR
    if _DETECTOR is None:
        model = BASE_DIR / "model/face_detection_yunet_2023mar.onnx"
        if not model.exists():
            raise ValueError("Restore model/face_detection_yunet_2023mar.onnx from the repository.")
        _DETECTOR = cv2.FaceDetectorYN_create(str(model), "", (320, 320), 0.65, 0.3, 5000)
    h, w = image.shape[:2]
    scale = min(1.0, 960 / max(h, w))
    view = cv2.resize(image, (round(w*scale), round(h*scale))) if scale < 1 else image
    _DETECTOR.setInputSize((view.shape[1], view.shape[0]))
    _, faces = _DETECTOR.detect(view)
    if faces is None:
        raise ValueError("No clear face found. Face the camera or select the 'already cropped' option.")
    face = max(faces, key=lambda row: row[2] * row[3])
    x, y, fw, fh = face[:4] / scale
    margin = 0.12 * max(fw, fh)
    x0, y0 = max(0, int(x-margin)), max(0, int(y-margin))
    x1, y1 = min(w, int(x+fw+margin)), min(h, int(y+fh+margin))
    if min(x1-x0, y1-y0) < 40:
        raise ValueError("The detected face is too small. Move closer to the camera.")
    return image[y0:y1, x0:x1].copy(), (x0, y0, x1, y1)


def extract_features(face):
    gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY) if face.ndim == 3 else face.copy()
    gray = cv2.resize(gray, (PARAMETERS["image_size"], PARAMETERS["image_size"]), interpolation=cv2.INTER_AREA)
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    sift = cv2.SIFT_create(nfeatures=PARAMETERS["nfeatures"], contrastThreshold=PARAMETERS["contrast_threshold"])
    keypoints, descriptors = sift.detectAndCompute(gray, None)
    return gray, keypoints, descriptors


def inspect_dataset():
    training, testing, counts, seen = [], [], {}, {}
    for person in PERSON_IDS:
        train = image_files(BASE_DIR / "dataset/train" / person)
        test = image_files(BASE_DIR / "dataset/test" / person)
        if len(train) != 10:
            raise ValueError(
                f"Provide 10 face images in dataset/train/{person}/ as described in README.md. "
                f"Found {len(train)}."
            )
        if len(test) > 2:
            raise ValueError(f"{person}: at most 2 independent test images are expected.")
        counts[person] = {"train": len(train), "test": len(test), "missing_test": 2-len(test)}
        for split, files, target in (("train", train, training), ("test", test, testing)):
            for path in files:
                digest = pixel_digest(read_image(path))
                if digest in seen:
                    raise ValueError(f"Duplicate train/test image: {path.name}; also {seen[digest]}")
                seen[digest] = str(path.relative_to(BASE_DIR))
                target.append((person, path))
    return training, testing, counts


def train_model(save=True):
    training, _, _ = inspect_dataset()
    references = []
    for person, path in training:
        _, keypoints, descriptors = extract_features(read_image(path))
        if descriptors is None or len(descriptors) < 2:
            raise ValueError(f"Too few SIFT keypoints in {path.name}.")
        references.append({"person": person, "image": str(path.relative_to(BASE_DIR)),
                           "sha256": sha256_file(path), "keypoints": keypoints,
                           "descriptors": descriptors})
    model = {"references": references, "classes": PERSON_IDS.copy()}
    if save:
        save_model(model)
    return model


def save_model(model):
    folder = BASE_DIR / "model"
    folder.mkdir(exist_ok=True)
    arrays, metadata = {}, []
    for index, reference in enumerate(model["references"]):
        arrays[f"des_{index}"] = reference["descriptors"].astype(np.float32)
        arrays[f"xy_{index}"] = np.float32([kp.pt for kp in reference["keypoints"]])
        metadata.append({key: reference[key] for key in ("person", "image", "sha256")})
    np.savez_compressed(folder / "sift_model.npz", **arrays)
    (folder / "sift_model.json").write_text(json.dumps({
        "format_version": 1, "parameters": PARAMETERS, "classes": model["classes"],
        "training_images": len(metadata), "references": metadata,
        "training_method": "SIFT descriptor enrolment; BFMatcher Euclidean L2 + Lowe ratio test",
    }, indent=2), encoding="utf-8")


def load_model():
    folder = BASE_DIR / "model"
    if not (folder / "sift_model.json").exists() or not (folder / "sift_model.npz").exists():
        return train_model()
    meta = json.loads((folder / "sift_model.json").read_text(encoding="utf-8"))
    if meta["parameters"] != PARAMETERS or meta["classes"] != PERSON_IDS:
        return train_model()
    if any(not (BASE_DIR / record["image"]).exists() or
           sha256_file(BASE_DIR / record["image"]) != record["sha256"]
           for record in meta["references"]):
        return train_model()
    references = []
    with np.load(folder / "sift_model.npz", allow_pickle=False) as data:
        for index, record in enumerate(meta["references"]):
            descriptors = data[f"des_{index}"].copy()
            points = data[f"xy_{index}"]
            keypoints = [cv2.KeyPoint(float(x), float(y), 3.0) for x, y in points]
            references.append({**record, "keypoints": keypoints, "descriptors": descriptors})
    return {"references": references, "classes": meta["classes"]}


def predict(model, image, already_cropped=False):
    if already_cropped:
        face, box = image.copy(), None
    else:
        face, box = crop_face(image)
    gray, keypoints, descriptors = extract_features(face)
    if descriptors is None or len(descriptors) < 2:
        return {"person": "Unrecognized", "good_matches": 0, "mean_l2": None,
                "face": face, "gray": gray, "keypoints": keypoints, "reference": None, "matches": [], "box": box}
    matcher = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
    best = None
    for reference in model["references"]:
        pairs = matcher.knnMatch(descriptors, reference["descriptors"], k=2)
        good = [pair[0] for pair in pairs if len(pair) == 2 and pair[0].distance < PARAMETERS["ratio_threshold"]*pair[1].distance]
        mean_distance = float(np.mean([m.distance for m in good])) if good else float("inf")
        rank = (len(good), -mean_distance)
        if best is None or rank > best["rank"]:
            best = {"rank": rank, "reference": reference, "good_matches": len(good),
                    "mean_l2": mean_distance, "matches": good}
    person = best["reference"]["person"] if best["good_matches"] >= PARAMETERS["minimum_good_matches"] else "Unrecognized"
    return {"person": person, "good_matches": best["good_matches"],
            "mean_l2": best["mean_l2"] if np.isfinite(best["mean_l2"]) else None,
            "face": face, "gray": gray, "keypoints": keypoints,
            "reference": best["reference"], "matches": best["matches"], "box": box}


def annotate_prediction(image, prediction):
    """Show the detected face and model prediction on a copy of the input."""
    preview = image.copy()
    if prediction["box"] is None:
        return preview
    x0, y0, x1, y1 = prediction["box"]
    recognized = prediction["person"] != "Unrecognized"
    color = (55, 170, 55) if recognized else (0, 140, 240)
    thickness = max(2, round(min(image.shape[:2]) / 240))
    scale = max(0.6, min(image.shape[:2]) / 500)
    label = prediction["person"].replace("_", " ")
    cv2.rectangle(preview, (x0, y0), (x1 - 1, y1 - 1), color, thickness)
    (width, height), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    text_x = max(0, min(x0, image.shape[1] - width - 12))
    text_y = max(height + 8, y0 - 10)
    cv2.rectangle(preview, (text_x, text_y - height - 6),
                  (text_x + width + 12, text_y + baseline + 5), color, -1)
    cv2.putText(preview, label, (text_x + 6, text_y), cv2.FONT_HERSHEY_SIMPLEX,
                scale, (255, 255, 255), thickness, cv2.LINE_AA)
    return preview


def match_visualization(prediction):
    reference = prediction["reference"]
    if reference is None:
        return cv2.cvtColor(prediction["gray"], cv2.COLOR_GRAY2BGR)
    reference_gray, _, _ = extract_features(read_image(BASE_DIR / reference["image"]))
    return cv2.drawMatches(prediction["gray"], prediction["keypoints"], reference_gray,
                           reference["keypoints"], sorted(prediction["matches"], key=lambda m: m.distance)[:30],
                           None, flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)


def evaluate_model(model, save=True):
    _, testing, counts = inspect_dataset()
    rows = []
    for person, path in testing:
        result = predict(model, read_image(path), already_cropped=True)
        rows.append({"image": str(path.relative_to(BASE_DIR)), "actual": person,
                     "predicted": result["person"], "correct": result["person"] == person,
                     "good_matches": result["good_matches"], "mean_l2": result["mean_l2"]})
    correct = sum(row["correct"] for row in rows)
    accuracy = 100.0 * correct / len(rows) if rows else None
    missing = {p: c["missing_test"] for p, c in counts.items() if c["missing_test"]}
    result = {"training_images": 100, "available_test_images": len(rows), "required_test_images": 20,
              "correct": correct, "available_test_accuracy_percent": accuracy,
              "full_20_image_accuracy_percent": accuracy if not missing else None,
              "missing_test_images": missing,
              "gyan_training_images": 10, "gyan_test_images": counts["Gyan_Chandra"]["test"],
              "data_sources": "10 uploaded Gyan training photos plus 9 public Georgia Tech identities"}
    if save:
        folder = BASE_DIR / "results"
        folder.mkdir(exist_ok=True)
        (folder / "evaluation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        if rows:
            with (folder / "test_predictions.csv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
    return rows, result


def add_gyan_test_photos(paths):
    """Import up to 2 NEW Gyan photos. Uploaded training photos are rejected."""
    destination = BASE_DIR / "dataset/test/Gyan_Chandra"
    destination.mkdir(parents=True, exist_ok=True)
    existing = image_files(destination)
    if len(existing) + len(paths) > 2:
        raise ValueError(f"Gyan needs only {2-len(existing)} more test photo(s).")
    originals = image_files(BASE_DIR / "uploaded_photos")
    original_hashes = {sha256_file(p) for p in originals}
    original_pixels = {pixel_digest(read_image(p)) for p in originals}
    train, tests, _ = inspect_dataset()
    existing_pixels = {pixel_digest(read_image(p)) for _, p in train+tests}
    prepared = []
    for path in paths:
        if sha256_file(path) in original_hashes:
            raise ValueError("This photo was used for training. Choose a newly captured photo.")
        image = read_image(path)
        if pixel_digest(image) in original_pixels or pixel_digest(image) in existing_pixels:
            raise ValueError("This image duplicates an existing training/test photo. Use a new capture.")
        face, _ = crop_face(image)
        digest = pixel_digest(face)
        if digest in existing_pixels:
            raise ValueError("Duplicate training/test photo. Use a new capture.")
        existing_pixels.add(digest)
        prepared.append(face)
    for index, face in enumerate(prepared, len(existing)+1):
        _, encoded = cv2.imencode(".png", face)
        encoded.tofile(str(destination / f"test_{index:02d}.png"))
    return 2-len(image_files(destination))
