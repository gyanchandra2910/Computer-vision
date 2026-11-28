"""SIFT Face Recognition by Gyan Chandra. Launch with python app.py."""
import os
import tempfile
import time
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import cv2
from PIL import Image, ImageTk, ImageOps
import face_engine as engine


class FaceRecognitionApp:
    def __init__(self, window):
        self.window = window
        window.title("Lab 11 - SIFT Face Recognition | Gyan Chandra")
        window.geometry("1020x700")
        window.minsize(960, 650)
        self.camera = None
        self.camera_after = None
        self.last_frame = None
        self.last_prediction = None
        self.model = engine.load_model()
        self.cropped_input = tk.BooleanVar(value=False)
        self.status = tk.StringVar(value="Training images are enrolled. Choose a photo or open the webcam.")
        self.identity = tk.StringVar(value="Select a photo to recognize")
        self.dataset_status = tk.StringVar()
        self.detail = tk.StringVar(value="Recognition uses SIFT descriptors and Euclidean feature matching.")
        style = ttk.Style(window)
        if "clam" in style.theme_names():
            style.theme_use("clam")
        style.configure("Title.TLabel", font=("Segoe UI", 20, "bold"))
        style.configure("Identity.TLabel", font=("Segoe UI", 16, "bold"), foreground="#086b55")
        outer = ttk.Frame(window, padding=15)
        outer.pack(fill="both", expand=True)
        ttk.Label(outer, text="SIFT Face Recognition", style="Title.TLabel").pack(anchor="w")
        ttk.Label(outer, textvariable=self.dataset_status).pack(anchor="w", pady=(3, 10))
        first = ttk.Frame(outer)
        first.pack(fill="x", pady=4)
        ttk.Button(first, text="Recognize photo", command=self.choose_photo).pack(side="left", padx=(0, 6))
        ttk.Button(first, text="Open webcam", command=self.open_camera).pack(side="left", padx=6)
        ttk.Button(first, text="Recognize webcam frame", command=self.recognize_frame).pack(side="left", padx=6)
        ttk.Button(first, text="Stop webcam", command=self.stop_camera).pack(side="left", padx=6)
        ttk.Checkbutton(first, text="Photo is already a face crop", variable=self.cropped_input).pack(side="left", padx=8)
        second = ttk.Frame(outer)
        second.pack(fill="x", pady=4)
        ttk.Button(second, text="Add new Gyan test photos", command=self.import_tests).pack(side="left", padx=(0, 6))
        ttk.Button(second, text="Save webcam as Gyan test", command=self.save_camera_test).pack(side="left", padx=6)
        ttk.Button(second, text="Evaluate test set", command=self.evaluate).pack(side="left", padx=6)
        ttk.Button(second, text="Rebuild training model", command=self.rebuild).pack(side="left", padx=6)
        ttk.Button(second, text="SIFT matches", command=self.show_matches).pack(side="left", padx=6)
        panels = ttk.Frame(outer)
        panels.pack(fill="both", expand=True, pady=10)
        left = ttk.LabelFrame(panels, text="Selected photo / webcam", padding=8)
        right = ttk.LabelFrame(panels, text="Best matching training face", padding=8)
        left.pack(side="left", fill="both", expand=True, padx=(0, 7))
        right.pack(side="left", fill="both", expand=True, padx=(7, 0))
        blank = ImageTk.PhotoImage(Image.new("RGB", (420, 290), "#edf3f5"))
        self.query_view = ttk.Label(left, image=blank, anchor="center")
        self.reference_view = ttk.Label(right, image=blank, anchor="center")
        for label in (self.query_view, self.reference_view):
            label.image = blank
            label.pack(fill="both", expand=True)
        ttk.Label(outer, textvariable=self.identity, style="Identity.TLabel").pack(anchor="w", pady=(2, 4))
        ttk.Label(outer, textvariable=self.detail, wraplength=960).pack(anchor="w")
        ttk.Separator(outer).pack(fill="x", pady=9)
        ttk.Label(outer, textvariable=self.status, wraplength=960).pack(anchor="w")
        window.protocol("WM_DELETE_WINDOW", self.close)
        self.refresh_counts()

    def refresh_counts(self):
        training, tests, counts = engine.inspect_dataset()
        self.dataset_status.set(
            f"Training ready: {len(training)} images / 10 persons | "
            f"Gyan training photos: {counts['Gyan_Chandra']['train']}/10 | Independent tests: {len(tests)}/20")

    def show_image(self, label, bgr):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB) if bgr.ndim == 3 else bgr
        image = ImageOps.contain(Image.fromarray(rgb), (420, 290))
        canvas = Image.new("RGB", (420, 290), "#edf3f5")
        canvas.paste(image, ((420-image.width)//2, (290-image.height)//2))
        photo = ImageTk.PhotoImage(canvas)
        label.configure(image=photo)
        label.image = photo

    def error(self, error):
        self.status.set(str(error))
        messagebox.showerror("Face Recognition", str(error), parent=self.window)

    def recognize(self, image, cropped=False):
        self.status.set("Matching SIFT descriptors...")
        self.window.update_idletasks()
        result = engine.predict(self.model, image, already_cropped=cropped)
        self.last_prediction = result
        self.show_image(self.query_view, engine.annotate_prediction(image, result))
        if result["reference"] is not None:
            self.show_image(self.reference_view, engine.read_image(engine.BASE_DIR / result["reference"]["image"]))
        self.identity.set("Recognized: " + result["person"].replace("_", " "))
        distance = f"{result['mean_l2']:.2f}" if result["mean_l2"] is not None else "not available"
        self.detail.set(f"Accepted SIFT matches: {result['good_matches']} | Mean accepted Euclidean distance: {distance}")
        self.status.set("Recognition complete. Match count is not a probability or an accuracy percentage.")
        return result

    def choose_photo(self):
        filename = filedialog.askopenfilename(parent=self.window,
            initialdir=str(engine.BASE_DIR / "uploaded_photos"), title="Choose a face photo",
            filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp")])
        if not filename:
            return
        try:
            self.stop_camera()
            path = Path(filename).resolve()
            known_crop = path.is_relative_to((engine.BASE_DIR / "dataset").resolve())
            self.recognize(engine.read_image(path), cropped=known_crop or self.cropped_input.get())
            if path.is_relative_to((engine.BASE_DIR / "uploaded_photos").resolve()):
                self.status.set("This supplied photo was used for training. Recognition here is a consistency check; use new photos for evaluation.")
        except Exception as error:
            self.error(error)

    def open_camera(self):
        self.stop_camera()
        self.camera = cv2.VideoCapture(0, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(0)
        if not self.camera.isOpened():
            self.camera.release()
            self.camera = cv2.VideoCapture(0)
        if not self.camera.isOpened():
            self.stop_camera()
            self.error("Cannot open webcam. Check Windows camera permissions or use Recognize photo.")
            return
        self.status.set("Webcam open. Click Recognize webcam frame, or save a new Gyan test photo.")
        self.identity.set("Webcam ready - recognize the current frame")
        self.detail.set("Recognition runs when you click Recognize webcam frame.")
        self.camera_tick()

    def camera_tick(self):
        if self.camera is None:
            return
        ok, frame = self.camera.read()
        if ok:
            self.last_frame = frame.copy()
            self.show_image(self.query_view, frame)
        self.camera_after = self.window.after(70, self.camera_tick)

    def stop_camera(self):
        if self.camera_after is not None:
            self.window.after_cancel(self.camera_after)
            self.camera_after = None
        if self.camera is not None:
            self.camera.release()
            self.camera = None
        self.last_frame = None

    def recognize_frame(self):
        if self.last_frame is None:
            self.error("Open the webcam first.")
            return
        try:
            self.recognize(self.last_frame.copy(), cropped=False)
        except Exception as error:
            self.error(error)

    def import_tests(self):
        files = filedialog.askopenfilenames(parent=self.window, title="Choose NEW Gyan test photos (maximum two in total)",
                    filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp")])
        if not files:
            return
        try:
            missing = engine.add_gyan_test_photos(files)
            self.refresh_counts()
            self.status.set(f"New test photos saved. Gyan still needs {missing} photo(s). Click Evaluate test set.")
        except Exception as error:
            self.error(error)

    def save_camera_test(self):
        if self.last_frame is None:
            self.error("Open the webcam first, then capture a new Gyan photo.")
            return
        path = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as stream:
                path = Path(stream.name)
            _, encoded = cv2.imencode(".png", self.last_frame)
            encoded.tofile(str(path))
            missing = engine.add_gyan_test_photos([path])
            self.refresh_counts()
            self.status.set(f"New Gyan test frame saved. {missing} remaining. Change pose before the next capture.")
        except Exception as error:
            self.error(error)
        finally:
            if path is not None:
                path.unlink(missing_ok=True)

    def evaluate(self):
        try:
            self.status.set("Evaluating the available independent test images...")
            self.window.update_idletasks()
            rows, summary = engine.evaluate_model(self.model)
            n = summary["available_test_images"]
            accuracy = summary["available_test_accuracy_percent"]
            score = f"{accuracy:.2f}%" if accuracy is not None else "not available"
            complete = not summary["missing_test_images"]
            note = "Complete 20-image test set." if complete else "Incomplete test set: add the missing Gyan photos for full 20-image accuracy."
            self.status.set(f"Available-test accuracy: {score} ({summary['correct']}/{n}). {note} Results saved in results/.")
            details = tk.Toplevel(self.window)
            details.title("Test evaluation")
            ttk.Label(details, text=f"Available tests: {n}/20 | Correct: {summary['correct']} | Accuracy: {score}", padding=10).pack()
            columns = ("actual", "file", "predicted", "matches", "correct")
            tree = ttk.Treeview(details, columns=columns, show="headings", height=min(20, max(5, n)))
            for column in columns:
                tree.heading(column, text=column.title())
                tree.column(column, width=140 if column in ("actual", "predicted") else 95)
            for row in rows:
                tree.insert("", "end", values=(row["actual"], Path(row["image"]).name, row["predicted"], row["good_matches"], row["correct"]))
            tree.pack(padx=12, pady=5)
            ttk.Label(details, text=note, padding=10, wraplength=640).pack()
            self.refresh_counts()
        except Exception as error:
            self.error(error)

    def rebuild(self):
        try:
            self.status.set("Rebuilding SIFT descriptors from all 100 bundled training images...")
            self.window.update_idletasks()
            self.model = engine.train_model()
            self.refresh_counts()
            self.status.set("Training complete. All 10 supplied Gyan photos and 90 public photos are enrolled.")
        except Exception as error:
            self.error(error)

    def show_matches(self):
        if self.last_prediction is None:
            self.error("Recognize a photo or webcam frame first.")
            return
        match_image = engine.match_visualization(self.last_prediction)
        popup = tk.Toplevel(self.window)
        popup.title("SIFT correspondences: query and best training reference")
        image = Image.fromarray(cv2.cvtColor(match_image, cv2.COLOR_BGR2RGB))
        image = ImageOps.contain(image, (850, 480))
        photo = ImageTk.PhotoImage(image)
        label = ttk.Label(popup, image=photo)
        label.image = photo
        label.pack(padx=10, pady=10)

    def close(self):
        self.stop_camera()
        self.window.destroy()


def main():
    window = tk.Tk()
    try:
        FaceRecognitionApp(window)
    except Exception as error:
        messagebox.showerror("Startup error", str(error), parent=window)
        window.destroy()
        raise
    window.mainloop()


if __name__ == "__main__":
    main()
