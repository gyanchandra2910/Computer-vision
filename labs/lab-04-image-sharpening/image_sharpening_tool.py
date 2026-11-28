"""
Image Sharpening Tool

Install dependencies:
    pip install opencv-python numpy pillow

Run:
    python image_sharpening_tool.py
"""

import os
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk


def canny_edge_detection(image):
    """Return a Canny edge image for a BGR input image."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 1.4)
    return cv2.Canny(blurred, 100, 200)


def marr_hildreth_edge_detection(image):
    """Return Marr-Hildreth edges using LoG followed by zero crossings."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Marr-Hildreth: Gaussian smoothing followed by the Laplacian.
    blurred = cv2.GaussianBlur(gray, (0, 0), sigmaX=1.4, sigmaY=1.4)
    laplacian = cv2.Laplacian(blurred, cv2.CV_64F, ksize=3)

    # A zero crossing exists when a pixel neighborhood contains both
    # negative and positive Laplacian values.
    kernel = np.ones((3, 3), dtype=np.uint8)
    local_max = cv2.dilate(laplacian, kernel)
    local_min = cv2.erode(laplacian, kernel)
    response = local_max - local_min

    nonzero_response = response[response > 0]
    if nonzero_response.size == 0:
        return np.zeros_like(gray)

    # Reject weak zero crossings so that noise is not treated as an edge.
    threshold = max(5.0, float(np.percentile(nonzero_response, 70)) * 0.35)
    zero_crossings = (
        (local_min < 0)
        & (local_max > 0)
        & (response >= threshold)
    )

    return (zero_crossings.astype(np.uint8) * 255)


def sharpen_image(image, edge_image, scaling_constant):
    """Compute g(x, y) = f(x, y) + c * e(x, y)."""
    edge_bgr = cv2.cvtColor(edge_image, cv2.COLOR_GRAY2BGR)
    sharpened = (
        image.astype(np.float32)
        + float(scaling_constant) * edge_bgr.astype(np.float32)
    )
    return np.clip(sharpened, 0, 255).astype(np.uint8)


class ImageSharpeningTool:
    def __init__(self, root):
        self.root = root
        self.root.title("Image Sharpening Tool")
        self.root.geometry("1180x720")
        self.root.minsize(940, 620)
        self.root.configure(bg="#eef2f7")

        self.original_image = None
        self.edge_image = None
        self.sharpened_image = None
        self.image_path = None
        self.preview_job = None
        self.photo_references = {}

        self.method = tk.StringVar(value="Canny Edge Detection")
        self.scaling_constant = tk.DoubleVar(value=0.5)
        self.scaling_text = tk.StringVar(value="0.50")
        self.status_text = tk.StringVar(value="Upload an image to begin.")

        self._configure_style()
        self._build_interface()
        self.root.bind("<Configure>", self._schedule_preview_refresh)

    def _configure_style(self):
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        style.configure("Title.TLabel", font=("Segoe UI", 22, "bold"),
                        foreground="#152238", background="#eef2f7")
        style.configure("Subtitle.TLabel", font=("Segoe UI", 10),
                        foreground="#526176", background="#eef2f7")
        style.configure("PanelTitle.TLabel", font=("Segoe UI", 11, "bold"),
                        foreground="#1e2d44", background="#ffffff")
        style.configure("Control.TLabelframe", background="#ffffff",
                        bordercolor="#d9e0ea", relief="solid")
        style.configure("Control.TLabelframe.Label", font=("Segoe UI", 10, "bold"),
                        foreground="#26364d", background="#ffffff")
        style.configure("App.TButton", font=("Segoe UI", 10, "bold"), padding=(14, 8))
        style.configure("App.TRadiobutton", font=("Segoe UI", 10), background="#ffffff")

    def _build_interface(self):
        main = tk.Frame(self.root, bg="#eef2f7", padx=22, pady=16)
        main.pack(fill="both", expand=True)

        ttk.Label(main, text="Image Sharpening Tool", style="Title.TLabel").pack(anchor="w")
        ttk.Label(
            main,
            text="Detect image edges and add them back to the input image using "
                 "g(x, y) = f(x, y) + c x e(x, y).",
            style="Subtitle.TLabel",
        ).pack(anchor="w", pady=(2, 13))

        controls = ttk.LabelFrame(main, text=" Controls ", style="Control.TLabelframe")
        controls.pack(fill="x", pady=(0, 14))

        control_row = tk.Frame(controls, bg="#ffffff", padx=12, pady=11)
        control_row.pack(fill="x")

        ttk.Button(
            control_row, text="Upload Image", style="App.TButton", command=self.upload_image
        ).pack(side="left", padx=(0, 18))

        tk.Label(
            control_row, text="Edge method:", bg="#ffffff", fg="#26364d",
            font=("Segoe UI", 10, "bold")
        ).pack(side="left", padx=(0, 7))

        ttk.Radiobutton(
            control_row,
            text="Canny",
            variable=self.method,
            value="Canny Edge Detection",
            command=self.generate_sharpened_image,
            style="App.TRadiobutton",
        ).pack(side="left", padx=(0, 8))

        ttk.Radiobutton(
            control_row,
            text="Marr-Hildreth",
            variable=self.method,
            value="Marr-Hildreth Edge Detection",
            command=self.generate_sharpened_image,
            style="App.TRadiobutton",
        ).pack(side="left", padx=(0, 22))

        tk.Label(
            control_row, text="Sharpening c:", bg="#ffffff", fg="#26364d",
            font=("Segoe UI", 10, "bold")
        ).pack(side="left")

        scale = ttk.Scale(
            control_row,
            from_=0.0,
            to=2.0,
            length=175,
            variable=self.scaling_constant,
            command=self._on_scale_change,
        )
        scale.pack(side="left", padx=(8, 5))
        scale.bind("<ButtonRelease-1>", lambda _event: self.generate_sharpened_image())

        tk.Label(
            control_row,
            textvariable=self.scaling_text,
            width=5,
            bg="#ffffff",
            fg="#165dcc",
            font=("Consolas", 10, "bold"),
        ).pack(side="left", padx=(0, 16))

        ttk.Button(
            control_row,
            text="Generate",
            style="App.TButton",
            command=self.generate_sharpened_image,
        ).pack(side="left", padx=(0, 8))

        self.save_button = ttk.Button(
            control_row,
            text="Save Result",
            style="App.TButton",
            command=self.save_result,
            state="disabled",
        )
        self.save_button.pack(side="left")

        previews = tk.Frame(main, bg="#eef2f7")
        previews.pack(fill="both", expand=True)
        for column in range(3):
            previews.grid_columnconfigure(column, weight=1, uniform="preview")
        previews.grid_rowconfigure(0, weight=1)

        self.original_label = self._create_preview_panel(
            previews, 0, "Original Image", "No image uploaded"
        )
        self.edge_label = self._create_preview_panel(
            previews, 1, "Detected Edges", "Edges will appear here"
        )
        self.sharpened_label = self._create_preview_panel(
            previews, 2, "Sharpened Image", "Result will appear here"
        )

        status_bar = tk.Label(
            main,
            textvariable=self.status_text,
            anchor="w",
            bg="#dfe7f2",
            fg="#34445b",
            padx=10,
            pady=7,
            font=("Segoe UI", 9),
        )
        status_bar.pack(fill="x", pady=(12, 0))

    def _create_preview_panel(self, parent, column, title, placeholder):
        card = tk.Frame(parent, bg="#ffffff", highlightbackground="#d9e0ea",
                        highlightthickness=1)
        card.grid(row=0, column=column, sticky="nsew",
                  padx=(0 if column == 0 else 6, 0 if column == 2 else 6))

        ttk.Label(card, text=title, style="PanelTitle.TLabel").pack(
            anchor="w", padx=12, pady=(10, 7)
        )
        label = tk.Label(
            card,
            text=placeholder,
            bg="#f8fafc",
            fg="#8793a5",
            font=("Segoe UI", 10),
            relief="flat",
        )
        label.pack(fill="both", expand=True, padx=10, pady=(0, 10))
        return label

    def _on_scale_change(self, value):
        self.scaling_text.set(f"{float(value):.2f}")

    def upload_image(self):
        path = filedialog.askopenfilename(
            title="Select an image",
            filetypes=[
                ("Image files", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff"),
                ("All files", "*.*"),
            ],
        )
        if not path:
            return

        try:
            data = np.fromfile(path, dtype=np.uint8)
            image = cv2.imdecode(data, cv2.IMREAD_COLOR)
        except (OSError, ValueError, cv2.error):
            image = None

        if image is None:
            messagebox.showerror("Invalid Image", "The selected file could not be read as an image.")
            return

        self.image_path = path
        self.original_image = image
        self.status_text.set(f"Loaded: {os.path.basename(path)}")
        self.generate_sharpened_image()

    def generate_sharpened_image(self):
        if self.original_image is None:
            return

        try:
            if self.method.get() == "Canny Edge Detection":
                self.edge_image = canny_edge_detection(self.original_image)
            else:
                self.edge_image = marr_hildreth_edge_detection(self.original_image)

            c = self.scaling_constant.get()
            self.sharpened_image = sharpen_image(self.original_image, self.edge_image, c)
            self.save_button.configure(state="normal")
            self.status_text.set(
                f"Generated with {self.method.get()} and c = {c:.2f}."
            )
            self._show_all_images()
        except cv2.error as error:
            messagebox.showerror("Processing Error", f"OpenCV could not process the image.\n\n{error}")

    def _show_all_images(self):
        self._show_image(self.original_label, self.original_image, "original", is_gray=False)
        self._show_image(self.edge_label, self.edge_image, "edge", is_gray=True)
        self._show_image(self.sharpened_label, self.sharpened_image, "sharpened", is_gray=False)

    def _show_image(self, label, image, key, is_gray):
        if image is None:
            return

        if is_gray:
            display = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        else:
            display = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        pil_image = Image.fromarray(display)
        width = max(label.winfo_width() - 18, 250)
        height = max(label.winfo_height() - 18, 300)
        resampling = getattr(Image, "Resampling", Image).LANCZOS
        pil_image.thumbnail((width, height), resampling)

        photo = ImageTk.PhotoImage(pil_image)
        label.configure(image=photo, text="")
        self.photo_references[key] = photo

    def _schedule_preview_refresh(self, _event):
        if self.original_image is None:
            return
        if self.preview_job is not None:
            self.root.after_cancel(self.preview_job)
        self.preview_job = self.root.after(180, self._refresh_preview)

    def _refresh_preview(self):
        self.preview_job = None
        self._show_all_images()

    def save_result(self):
        if self.sharpened_image is None:
            messagebox.showwarning("No Result", "Generate a sharpened image first.")
            return

        original_name = "sharpened_image.png"
        if self.image_path:
            base = os.path.splitext(os.path.basename(self.image_path))[0]
            original_name = f"{base}_sharpened.png"

        path = filedialog.asksaveasfilename(
            title="Save sharpened image",
            defaultextension=".png",
            initialfile=original_name,
            filetypes=[
                ("PNG image", "*.png"),
                ("JPEG image", "*.jpg *.jpeg"),
                ("Bitmap image", "*.bmp"),
                ("TIFF image", "*.tif *.tiff"),
            ],
        )
        if not path:
            return

        extension = os.path.splitext(path)[1].lower() or ".png"
        try:
            success, encoded = cv2.imencode(extension, self.sharpened_image)
            if not success:
                raise ValueError("Unsupported output format")
            encoded.tofile(path)
        except (OSError, ValueError, cv2.error) as error:
            messagebox.showerror("Save Error", f"The image could not be saved.\n\n{error}")
            return

        self.status_text.set(f"Saved sharpened image: {path}")
        messagebox.showinfo("Saved", "The sharpened image was saved successfully.")


def main():
    root = tk.Tk()
    ImageSharpeningTool(root)
    root.mainloop()


if __name__ == "__main__":
    main()
