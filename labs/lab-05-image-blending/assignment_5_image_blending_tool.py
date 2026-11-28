"""
Assignment 5 - Image Blending Tool

This desktop application:
1. Accepts a user's image and a historical-place image.
2. Uses GrabCut (a graph-cut segmentation method) to separate the user.
3. Places the extracted foreground over the historical background.
4. Applies the convex blending equation:

       I(x, y) = alpha * F(x, y) + (1 - alpha) * B(x, y)

Install dependencies:
    pip install opencv-python numpy pillow

Run:
    python assignment_5_image_blending_tool.py
"""

import os
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk


# Large images are reduced temporarily during GrabCut segmentation. The final
# foreground mask is resized back to the original resolution, so the saved
# composite still uses the full resolution of the historical background.
MAX_SEGMENTATION_DIMENSION = 1000


def read_image(path):
    """Read an image from a path, including paths with non-ASCII characters."""
    try:
        image_bytes = np.fromfile(path, dtype=np.uint8)
        return cv2.imdecode(image_bytes, cv2.IMREAD_COLOR)
    except (OSError, ValueError, cv2.error):
        return None


def largest_connected_component(binary_mask):
    """Keep the largest connected foreground region and remove small blobs."""
    number_of_labels, labels, statistics, _ = cv2.connectedComponentsWithStats(
        binary_mask, connectivity=8
    )

    # Label 0 is the background. If no foreground label exists, return the
    # original mask and let the caller report the segmentation failure.
    if number_of_labels <= 1:
        return binary_mask

    largest_label = 1 + np.argmax(statistics[1:, cv2.CC_STAT_AREA])
    return np.where(labels == largest_label, 255, 0).astype(np.uint8)


def graph_cut_segmentation(image, iterations=5):
    """Extract the main foreground object using OpenCV's GrabCut algorithm."""
    if image is None or image.size == 0:
        raise ValueError("A valid user image is required for segmentation.")

    original_height, original_width = image.shape[:2]
    if original_height < 20 or original_width < 20:
        raise ValueError("The user image is too small for GrabCut segmentation.")

    # Work on a smaller copy when necessary to keep GrabCut responsive.
    scale = min(
        1.0,
        MAX_SEGMENTATION_DIMENSION / max(original_height, original_width),
    )
    if scale < 1.0:
        work_width = max(20, int(round(original_width * scale)))
        work_height = max(20, int(round(original_height * scale)))
        work_image = cv2.resize(
            image, (work_width, work_height), interpolation=cv2.INTER_AREA
        )
    else:
        work_image = image.copy()

    height, width = work_image.shape[:2]

    # GrabCut needs a rectangle that contains the probable foreground. A thin
    # border is treated as definite background, while the interior is analyzed
    # iteratively as probable foreground/background.
    margin_x = max(2, int(round(width * 0.04)))
    margin_y = max(2, int(round(height * 0.04)))
    rectangle = (
        margin_x,
        margin_y,
        max(1, width - 2 * margin_x),
        max(1, height - 2 * margin_y),
    )

    # GrabCut assigns each pixel one of four labels:
    # definite background, definite foreground, probable background, or
    # probable foreground.
    grabcut_mask = np.zeros((height, width), dtype=np.uint8)
    background_model = np.zeros((1, 65), dtype=np.float64)
    foreground_model = np.zeros((1, 65), dtype=np.float64)

    cv2.grabCut(
        work_image,
        grabcut_mask,
        rectangle,
        background_model,
        foreground_model,
        iterations,
        cv2.GC_INIT_WITH_RECT,
    )

    # Combine definite and probable foreground into one binary mask.
    binary_mask = np.where(
        (grabcut_mask == cv2.GC_FGD) | (grabcut_mask == cv2.GC_PR_FGD),
        255,
        0,
    ).astype(np.uint8)

    # Closing fills small holes and opening removes isolated foreground noise.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel)
    binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel)
    binary_mask = largest_connected_component(binary_mask)

    # Restore the mask to the exact size of the original user image.
    if binary_mask.shape != (original_height, original_width):
        binary_mask = cv2.resize(
            binary_mask,
            (original_width, original_height),
            interpolation=cv2.INTER_NEAREST,
        )

    foreground_pixels = int(cv2.countNonZero(binary_mask))
    if foreground_pixels == 0:
        raise ValueError(
            "GrabCut could not find a foreground object. Use an image with a "
            "clear person and a visible background border."
        )

    return binary_mask


def foreground_bounds(mask):
    """Return the smallest rectangle containing all foreground mask pixels."""
    points = cv2.findNonZero(mask)
    if points is None:
        raise ValueError("The foreground mask is empty.")
    return cv2.boundingRect(points)


def create_foreground_preview(image, mask):
    """Show the extracted user on a neutral background for visual inspection."""
    if image is None or mask is None:
        return None

    # A checkerboard-like neutral color makes the extracted silhouette visible
    # without changing the actual foreground used by the blending function.
    neutral_background = np.full_like(image, 235)
    normalized_mask = mask.astype(np.float32)[:, :, None] / 255.0
    preview = (
        normalized_mask * image.astype(np.float32)
        + (1.0 - normalized_mask) * neutral_background.astype(np.float32)
    )
    return np.clip(preview, 0, 255).astype(np.uint8)


def blend_foreground_with_background(
    user_image,
    foreground_mask,
    background_image,
    alpha=0.95,
    subject_size=0.72,
    horizontal_position=0.50,
    vertical_position=1.00,
    feather_radius=7,
):
    """Place and alpha-blend the segmented user over the background image."""
    if user_image is None or foreground_mask is None or background_image is None:
        raise ValueError("User image, foreground mask, and background are required.")

    # Limit all external values to their mathematically valid ranges.
    alpha = float(np.clip(alpha, 0.0, 1.0))
    subject_size = float(np.clip(subject_size, 0.05, 1.50))
    horizontal_position = float(np.clip(horizontal_position, 0.0, 1.0))
    vertical_position = float(np.clip(vertical_position, 0.0, 1.0))
    feather_radius = max(0, int(feather_radius))

    # Crop away unused regions around the segmented person before resizing.
    # Keep a small border of background-valued mask pixels so Gaussian
    # feathering can fade naturally at the top, bottom, and side boundaries.
    x, y, width, height = foreground_bounds(foreground_mask)
    crop_padding = max(2, int(round(max(width, height) * 0.02)))
    image_height, image_width = user_image.shape[:2]
    crop_x1 = max(0, x - crop_padding)
    crop_y1 = max(0, y - crop_padding)
    crop_x2 = min(image_width, x + width + crop_padding)
    crop_y2 = min(image_height, y + height + crop_padding)

    x, y = crop_x1, crop_y1
    width, height = crop_x2 - crop_x1, crop_y2 - crop_y1
    cropped_user = user_image[y:y + height, x:x + width]
    cropped_mask = foreground_mask[y:y + height, x:x + width]

    background_height, background_width = background_image.shape[:2]

    # subject_size is expressed as a fraction of the background height.
    target_height = max(1, int(round(background_height * subject_size)))
    target_width = max(1, int(round(width * target_height / height)))

    # Keep the subject fully inside the scene if its aspect ratio makes it wider
    # than the background.
    if target_width > background_width:
        resize_factor = background_width / target_width
        target_width = background_width
        target_height = max(1, int(round(target_height * resize_factor)))

    interpolation = cv2.INTER_AREA if target_height < height else cv2.INTER_CUBIC
    resized_user = cv2.resize(
        cropped_user, (target_width, target_height), interpolation=interpolation
    )
    resized_mask = cv2.resize(
        cropped_mask,
        (target_width, target_height),
        interpolation=cv2.INTER_LINEAR,
    )

    # Feathering converts the hard segmentation boundary into a soft transition,
    # which reduces cut-out artifacts around hair and clothing.
    if feather_radius > 0:
        kernel_size = 2 * feather_radius + 1
        resized_mask = cv2.GaussianBlur(
            resized_mask, (kernel_size, kernel_size), sigmaX=0
        )

    # Map the normalized position controls to valid top-left coordinates. A
    # vertical position of 1.0 bottom-aligns the subject with the scene.
    available_x = max(0, background_width - target_width)
    available_y = max(0, background_height - target_height)
    placement_x = int(round(available_x * horizontal_position))
    placement_y = int(round(available_y * vertical_position))

    result = background_image.copy()
    background_region = result[
        placement_y:placement_y + target_height,
        placement_x:placement_x + target_width,
    ].astype(np.float32)

    # The binary GrabCut mask identifies where foreground exists. Multiplying it
    # by alpha gives a per-pixel blending coefficient. Outside the foreground,
    # the effective coefficient is zero and the background remains unchanged.
    mask_alpha = resized_mask.astype(np.float32) / 255.0
    effective_alpha = (alpha * mask_alpha)[:, :, None]

    # Required convex linear combination:
    # I(x, y) = alpha * F(x, y) + (1 - alpha) * B(x, y)
    blended_region = (
        effective_alpha * resized_user.astype(np.float32)
        + (1.0 - effective_alpha) * background_region
    )

    result[
        placement_y:placement_y + target_height,
        placement_x:placement_x + target_width,
    ] = np.clip(blended_region, 0, 255).astype(np.uint8)

    return result


class ImageBlendingTool:
    """Tkinter interface for Graph-cut segmentation and image blending."""

    def __init__(self, root):
        self.root = root
        self.root.title("Assignment 5 - Image Blending Tool")
        self.root.geometry("1380x870")
        self.root.minsize(1040, 740)
        self.root.configure(bg="#edf2f7")

        # Full-resolution OpenCV images used by the processing pipeline.
        self.user_image = None
        self.background_image = None
        self.foreground_mask = None
        self.foreground_preview = None
        self.blended_image = None
        self.user_image_path = None
        self.background_image_path = None

        # Display state retained by Tkinter.
        self.photo_references = {}
        self.preview_job = None
        self.blend_job = None

        # Values controlled by sliders in the interface.
        self.alpha_value = tk.DoubleVar(value=0.95)
        self.size_value = tk.DoubleVar(value=72.0)
        self.horizontal_value = tk.DoubleVar(value=50.0)
        self.vertical_value = tk.DoubleVar(value=100.0)
        self.feather_value = tk.DoubleVar(value=7.0)

        # Text values displayed beside the sliders and in the status bar.
        self.alpha_text = tk.StringVar(value="0.95")
        self.size_text = tk.StringVar(value="72%")
        self.horizontal_text = tk.StringVar(value="50%")
        self.vertical_text = tk.StringVar(value="100%")
        self.feather_text = tk.StringVar(value="7 px")
        self.status_text = tk.StringVar(
            value="Upload a user image and a historical-place image to begin."
        )

        self._configure_styles()
        self._build_interface()
        self.root.bind("<Configure>", self._schedule_preview_refresh)

    def _configure_styles(self):
        """Configure a consistent appearance for themed Tkinter widgets."""
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        style.configure(
            "Title.TLabel",
            font=("Segoe UI", 22, "bold"),
            foreground="#152238",
            background="#edf2f7",
        )
        style.configure(
            "Subtitle.TLabel",
            font=("Segoe UI", 10),
            foreground="#526176",
            background="#edf2f7",
        )
        style.configure(
            "PanelTitle.TLabel",
            font=("Segoe UI", 11, "bold"),
            foreground="#1e2d44",
            background="#ffffff",
        )
        style.configure(
            "Controls.TLabelframe",
            background="#ffffff",
            bordercolor="#d8e0eb",
            relief="solid",
        )
        style.configure(
            "Controls.TLabelframe.Label",
            font=("Segoe UI", 10, "bold"),
            foreground="#26364d",
            background="#ffffff",
        )
        style.configure(
            "App.TButton", font=("Segoe UI", 10, "bold"), padding=(12, 8)
        )

    def _build_interface(self):
        """Create the complete desktop application layout."""
        main = tk.Frame(self.root, bg="#edf2f7", padx=20, pady=14)
        main.pack(fill="both", expand=True)

        ttk.Label(main, text="Image Blending Tool", style="Title.TLabel").pack(
            anchor="w"
        )
        ttk.Label(
            main,
            text=(
                "Graph-cut foreground extraction and convex blending: "
                "I(x, y) = alpha F(x, y) + (1 - alpha) B(x, y)"
            ),
            style="Subtitle.TLabel",
        ).pack(anchor="w", pady=(2, 12))

        controls = ttk.LabelFrame(
            main, text=" Controls ", style="Controls.TLabelframe"
        )
        controls.pack(fill="x", pady=(0, 12))

        # First row contains the main application actions.
        button_row = tk.Frame(controls, bg="#ffffff", padx=11, pady=9)
        button_row.pack(fill="x")

        ttk.Button(
            button_row,
            text="1. Upload User Image",
            style="App.TButton",
            command=self.upload_user_image,
        ).pack(side="left", padx=(0, 8))
        ttk.Button(
            button_row,
            text="2. Upload Historical Place",
            style="App.TButton",
            command=self.upload_background_image,
        ).pack(side="left", padx=(0, 8))
        ttk.Button(
            button_row,
            text="3. Segment with Graph-cut",
            style="App.TButton",
            command=self.segment_user,
        ).pack(side="left", padx=(0, 8))
        ttk.Button(
            button_row,
            text="4. Blend Images",
            style="App.TButton",
            command=self.generate_blend,
        ).pack(side="left", padx=(0, 8))

        self.save_button = ttk.Button(
            button_row,
            text="Save Result",
            style="App.TButton",
            command=self.save_result,
            state="disabled",
        )
        self.save_button.pack(side="left")

        # Second row contains parameters that improve the visual integration.
        slider_row = tk.Frame(controls, bg="#ffffff", padx=11, pady=3)
        slider_row.pack(fill="x")

        self._create_slider(
            slider_row,
            "Blend alpha",
            self.alpha_value,
            self.alpha_text,
            0.0,
            1.0,
            155,
        )
        self._create_slider(
            slider_row,
            "Subject size",
            self.size_value,
            self.size_text,
            20.0,
            120.0,
            155,
        )
        self._create_slider(
            slider_row,
            "Horizontal",
            self.horizontal_value,
            self.horizontal_text,
            0.0,
            100.0,
            135,
        )
        self._create_slider(
            slider_row,
            "Vertical",
            self.vertical_value,
            self.vertical_text,
            0.0,
            100.0,
            135,
        )
        self._create_slider(
            slider_row,
            "Edge feather",
            self.feather_value,
            self.feather_text,
            0.0,
            20.0,
            125,
        )

        # Four panels make every important processing stage visible.
        preview_grid = tk.Frame(main, bg="#edf2f7")
        preview_grid.pack(fill="both", expand=True)
        for column in range(2):
            preview_grid.grid_columnconfigure(column, weight=1, uniform="preview")
        for row in range(2):
            preview_grid.grid_rowconfigure(row, weight=1, uniform="preview")

        self.user_label = self._create_preview_panel(
            preview_grid, 0, 0, "User Image", "Upload the user's image"
        )
        self.foreground_label = self._create_preview_panel(
            preview_grid,
            0,
            1,
            "Graph-cut Foreground",
            "Segmented user will appear here",
        )
        self.background_label = self._create_preview_panel(
            preview_grid,
            1,
            0,
            "Historical-place Background",
            "Upload a historical-place image",
        )
        self.blended_label = self._create_preview_panel(
            preview_grid,
            1,
            1,
            "Final Blended Image",
            "Composite result will appear here",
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
        status_bar.pack(fill="x", pady=(10, 0))

    def _create_slider(
        self, parent, title, variable, text_variable, minimum, maximum, length
    ):
        """Create one labeled slider and its current-value display."""
        group = tk.Frame(parent, bg="#ffffff")
        group.pack(side="left", padx=(0, 15))

        tk.Label(
            group,
            text=title,
            bg="#ffffff",
            fg="#26364d",
            font=("Segoe UI", 9, "bold"),
        ).pack(anchor="w")

        value_row = tk.Frame(group, bg="#ffffff")
        value_row.pack()
        scale = ttk.Scale(
            value_row,
            from_=minimum,
            to=maximum,
            length=length,
            variable=variable,
            command=self._on_control_change,
        )
        scale.pack(side="left")
        scale.bind("<ButtonRelease-1>", lambda _event: self.generate_blend(False))

        tk.Label(
            value_row,
            textvariable=text_variable,
            width=6,
            anchor="e",
            bg="#ffffff",
            fg="#165dcc",
            font=("Consolas", 9, "bold"),
        ).pack(side="left", padx=(4, 0))

    def _create_preview_panel(self, parent, row, column, title, placeholder):
        """Create an expandable preview card in the requested grid cell."""
        card = tk.Frame(
            parent,
            bg="#ffffff",
            highlightbackground="#d8e0eb",
            highlightthickness=1,
        )
        card.grid(row=row, column=column, sticky="nsew", padx=6, pady=6)

        ttk.Label(card, text=title, style="PanelTitle.TLabel").pack(
            anchor="w", padx=11, pady=(8, 5)
        )
        label = tk.Label(
            card,
            text=placeholder,
            bg="#f8fafc",
            fg="#8793a5",
            font=("Segoe UI", 10),
            relief="flat",
        )
        label.pack(fill="both", expand=True, padx=9, pady=(0, 9))
        return label

    def _on_control_change(self, _value=None):
        """Update slider labels and schedule a lightweight recomposition."""
        self.alpha_text.set(f"{self.alpha_value.get():.2f}")
        self.size_text.set(f"{self.size_value.get():.0f}%")
        self.horizontal_text.set(f"{self.horizontal_value.get():.0f}%")
        self.vertical_text.set(f"{self.vertical_value.get():.0f}%")
        self.feather_text.set(f"{self.feather_value.get():.0f} px")

        # Debouncing avoids recomputing the image for every tiny mouse movement.
        if self.foreground_mask is not None and self.background_image is not None:
            if self.blend_job is not None:
                self.root.after_cancel(self.blend_job)
            self.blend_job = self.root.after(90, lambda: self.generate_blend(False))

    def _choose_image(self, title):
        """Open an image-selection dialog and validate the chosen file."""
        path = filedialog.askopenfilename(
            title=title,
            filetypes=[
                ("Image files", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff"),
                ("All files", "*.*"),
            ],
        )
        if not path:
            return None, None

        image = read_image(path)
        if image is None:
            messagebox.showerror(
                "Invalid Image", "The selected file could not be read as an image."
            )
            return None, None
        return path, image

    def upload_user_image(self):
        """Load the user's photograph and reset the previous segmentation."""
        path, image = self._choose_image("Select the user's image")
        if image is None:
            return

        self.user_image_path = path
        self.user_image = image
        self.foreground_mask = None
        self.foreground_preview = None
        self.blended_image = None
        self.save_button.configure(state="disabled")
        self._clear_panel(
            self.foreground_label, "Segmented user will appear here", "foreground"
        )
        self._clear_panel(
            self.blended_label, "Composite result will appear here", "blended"
        )
        self._show_image(self.user_label, self.user_image, "user")
        self.status_text.set(
            f"Loaded user image: {os.path.basename(self.user_image_path)}"
        )

    def upload_background_image(self):
        """Load the historical-place image used as the output background."""
        path, image = self._choose_image("Select a historical-place image")
        if image is None:
            return

        self.background_image_path = path
        self.background_image = image
        self.blended_image = None
        self.save_button.configure(state="disabled")
        self._clear_panel(
            self.blended_label, "Composite result will appear here", "blended"
        )
        self._show_image(self.background_label, self.background_image, "background")
        self.status_text.set(
            "Loaded historical-place image: "
            f"{os.path.basename(self.background_image_path)}"
        )

    def segment_user(self):
        """Run Graph-cut segmentation and display the extracted foreground."""
        if self.user_image is None:
            messagebox.showwarning(
                "User Image Required", "Upload the user's image first."
            )
            return

        try:
            self.root.configure(cursor="watch")
            self.status_text.set("Running Graph-cut foreground segmentation...")
            self.root.update_idletasks()

            self.foreground_mask = graph_cut_segmentation(self.user_image)
            self.foreground_preview = create_foreground_preview(
                self.user_image, self.foreground_mask
            )
            self._show_image(
                self.foreground_label, self.foreground_preview, "foreground"
            )
            self.status_text.set(
                "Graph-cut segmentation complete. Adjust the controls or blend."
            )

            # If both inputs are already available, immediately show the result.
            if self.background_image is not None:
                self.generate_blend(False)
        except (ValueError, cv2.error) as error:
            self.foreground_mask = None
            self.foreground_preview = None
            messagebox.showerror("Segmentation Error", str(error))
            self.status_text.set("Graph-cut segmentation failed.")
        finally:
            self.root.configure(cursor="")

    def generate_blend(self, show_warnings=True):
        """Apply the assignment blending equation and display the result."""
        self.blend_job = None

        if self.user_image is None:
            if show_warnings:
                messagebox.showwarning(
                    "User Image Required", "Upload the user's image first."
                )
            return

        if self.background_image is None:
            if show_warnings:
                messagebox.showwarning(
                    "Background Required",
                    "Upload a historical-place image first.",
                )
            return

        # Run Graph-cut automatically if the user presses Blend before Segment.
        if self.foreground_mask is None:
            self.segment_user()
            return

        try:
            alpha = self.alpha_value.get()
            self.blended_image = blend_foreground_with_background(
                self.user_image,
                self.foreground_mask,
                self.background_image,
                alpha=alpha,
                subject_size=self.size_value.get() / 100.0,
                horizontal_position=self.horizontal_value.get() / 100.0,
                vertical_position=self.vertical_value.get() / 100.0,
                feather_radius=int(round(self.feather_value.get())),
            )
            self._show_image(
                self.blended_label, self.blended_image, "blended"
            )
            self.save_button.configure(state="normal")
            self.status_text.set(
                f"Blended successfully with alpha = {alpha:.2f}."
            )
        except (ValueError, cv2.error) as error:
            if show_warnings:
                messagebox.showerror("Blending Error", str(error))
            self.status_text.set("Image blending failed.")

    def _clear_panel(self, label, placeholder, key):
        """Reset a preview panel to its placeholder text."""
        label.configure(image="", text=placeholder)
        self.photo_references.pop(key, None)

    def _show_image(self, label, image, key):
        """Fit a BGR OpenCV image into a preview panel without stretching it."""
        if image is None:
            return

        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(rgb_image)

        preview_width = max(label.winfo_width() - 16, 300)
        preview_height = max(label.winfo_height() - 16, 205)
        resampling = getattr(Image, "Resampling", Image).LANCZOS
        pil_image.thumbnail((preview_width, preview_height), resampling)

        photo = ImageTk.PhotoImage(pil_image)
        label.configure(image=photo, text="")
        self.photo_references[key] = photo

    def _schedule_preview_refresh(self, _event):
        """Debounce window resize events before redrawing image previews."""
        if self.preview_job is not None:
            self.root.after_cancel(self.preview_job)
        self.preview_job = self.root.after(180, self._refresh_previews)

    def _refresh_previews(self):
        """Redraw every available image at the latest panel dimensions."""
        self.preview_job = None
        self._show_image(self.user_label, self.user_image, "user")
        self._show_image(
            self.foreground_label, self.foreground_preview, "foreground"
        )
        self._show_image(
            self.background_label, self.background_image, "background"
        )
        self._show_image(self.blended_label, self.blended_image, "blended")

    def save_result(self):
        """Save the full-resolution blended image selected by the user."""
        if self.blended_image is None:
            messagebox.showwarning(
                "No Result", "Generate a blended image before saving."
            )
            return

        default_name = "assignment_5_blended_image.png"
        if self.background_image_path:
            base_name = os.path.splitext(
                os.path.basename(self.background_image_path)
            )[0]
            default_name = f"{base_name}_with_user.png"

        output_path = filedialog.asksaveasfilename(
            title="Save blended image",
            defaultextension=".png",
            initialfile=default_name,
            filetypes=[
                ("PNG image", "*.png"),
                ("JPEG image", "*.jpg *.jpeg"),
                ("Bitmap image", "*.bmp"),
                ("TIFF image", "*.tif *.tiff"),
            ],
        )
        if not output_path:
            return

        extension = os.path.splitext(output_path)[1].lower() or ".png"
        try:
            success, encoded_image = cv2.imencode(extension, self.blended_image)
            if not success:
                raise ValueError("The selected output format is unsupported.")
            encoded_image.tofile(output_path)
        except (OSError, ValueError, cv2.error) as error:
            messagebox.showerror(
                "Save Error", f"The blended image could not be saved.\n\n{error}"
            )
            return

        self.status_text.set(f"Saved blended image: {output_path}")
        messagebox.showinfo(
            "Saved", "The final blended image was saved successfully."
        )


def main():
    """Create the application window and start Tkinter's event loop."""
    root = tk.Tk()
    ImageBlendingTool(root)
    root.mainloop()


if __name__ == "__main__":
    main()
