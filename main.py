import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import numpy as np
import tf_keras
from PIL import Image, ImageTk


APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "model" / "keras_model.h5"
LABELS_PATH = APP_DIR / "model" / "labels.txt"
DEFAULT_IMAGE = APP_DIR / "test_images" / "hands_down_test_2.jfif"


class ImageClassifierApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Hand Gesture Classifier")
        self.root.geometry("620x595")
        self.root.minsize(480, 595)

        self.model = None
        self.class_names = None
        self.image_path = None
        self.preview_image = None

        self._build_ui()
        if DEFAULT_IMAGE.is_file():
            self._display_image(DEFAULT_IMAGE)

    def _build_ui(self):
        container = ttk.Frame(self.root, padding=24)
        container.pack(fill="both", expand=True)

        ttk.Label(
            container,
            text="Hand Gesture Classifier",
            font=("TkDefaultFont", 20, "bold"),
        ).pack(pady=(0, 6))
        ttk.Label(
            container,
            text="Choose an image and let the model identify the gesture.",
        ).pack(pady=(0, 18))

        self.preview = ttk.Label(
            container,
            text="Choose an image to get started",
            anchor="center",
            relief="groove",
        )
        self.preview.pack(fill="both", expand=True, pady=(0, 16))

        self.file_label = ttk.Label(container, text="No image selected", anchor="center")
        self.file_label.pack(fill="x", pady=(0, 12))

        buttons = ttk.Frame(container)
        buttons.pack()
        self.choose_button = ttk.Button(
            buttons, text="Choose image", command=self._choose_image
        )
        self.choose_button.pack(side="left", padx=6)
        self.classify_button = ttk.Button(
            buttons, text="Classify image", command=self._classify_image
        )
        self.classify_button.pack(side="left", padx=6)

        self.result_label = ttk.Label(
            container, text="Select an image to begin.", font=("TkDefaultFont", 13)
        )
        self.result_label.pack(pady=(18, 0))
        self.status_label = ttk.Label(container, text="", foreground="#555555")
        self.status_label.pack(pady=(4, 0))

    def _choose_image(self):
        selected = filedialog.askopenfilename(
            title="Choose an image",
            filetypes=[
                ("Image files", "*.png *.jpg *.jpeg *.jfif *.bmp *.gif"),
                ("All files", "*.*"),
            ],
        )
        if selected:
            self._display_image(Path(selected))

    def _display_image(self, path):
        try:
            with Image.open(path) as image:
                image = image.convert("RGB")
                image.thumbnail((520, 330), Image.Resampling.LANCZOS)
                self.preview_image = ImageTk.PhotoImage(image)
        except (OSError, ValueError) as error:
            messagebox.showerror("Could not open image", str(error), parent=self.root)
            return

        self.image_path = path
        self.preview.configure(image=self.preview_image, text="")
        self.file_label.configure(text=path.name)
        self.result_label.configure(text="Ready to classify")
        self.status_label.configure(text="")

    def _classify_image(self):
        if self.image_path is None:
            messagebox.showinfo(
                "Choose an image", "Choose an image before classifying it.", parent=self.root
            )
            return

        image_path = self.image_path
        self.choose_button.configure(state="disabled")
        self.classify_button.configure(state="disabled")
        self.result_label.configure(text="Classifying...")
        self.status_label.configure(text="Loading model and analyzing image")
        threading.Thread(
            target=self._predict_in_background,
            args=(image_path,),
            daemon=True,
        ).start()

    def _predict_in_background(self, image_path):
        try:
            if self.model is None:
                self.model = tf_keras.models.load_model(MODEL_PATH, compile=False)
            if self.class_names is None:
                with LABELS_PATH.open(encoding="utf-8") as file:
                    self.class_names = [
                        line.strip().split(" ", 1)[-1]
                        for line in file
                        if line.strip()
                    ]

            with Image.open(image_path) as image:
                image = image.convert("RGB").resize((224, 224))
                image_array = np.asarray(image, dtype=np.float32)
            image_array = (image_array / 127.5) - 1
            image_array = np.expand_dims(image_array, axis=0)

            predictions = self.model.predict(image_array, verbose=0)[0]
            index = int(np.argmax(predictions))
            if index >= len(self.class_names):
                raise ValueError("The model output does not match the labels file.")

            class_name = self.class_names[index]
            confidence = float(predictions[index]) * 100
            self.root.after(
                0, self._show_result, class_name, confidence
            )
        except Exception as error:
            self.root.after(0, self._show_error, str(error))

    def _show_result(self, class_name, confidence):
        self.result_label.configure(text=f"Prediction: {class_name}")
        self.status_label.configure(text=f"Confidence: {confidence:.1f}%")
        self._set_buttons_enabled()

    def _show_error(self, error):
        self.result_label.configure(text="Could not classify this image.")
        self.status_label.configure(text="")
        self._set_buttons_enabled()
        messagebox.showerror("Classification failed", error, parent=self.root)

    def _set_buttons_enabled(self):
        self.choose_button.configure(state="normal")
        self.classify_button.configure(state="normal")


if __name__ == "__main__":
    root = tk.Tk()
    ImageClassifierApp(root)
    root.mainloop()
