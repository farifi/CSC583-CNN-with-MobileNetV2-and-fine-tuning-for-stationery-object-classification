import tkinter as tk
from tkinter import filedialog, messagebox
from tkinterdnd2 import DND_FILES, TkinterDnD
from PIL import Image, ImageTk
import tensorflow as tf
import numpy as np
import cv2
import os
import json
from collections import deque

# ================== CONSTANTS ==================
CONFIG_FILE = "config.json"
CLASS_NAMES = ["Calculator", "Eraser", "Pen", "Ruler", "Scissors"]
CONFIDENCE_THRESHOLD = 0.60


class StationeryApp(TkinterDnD.Tk):
    def __init__(self):
        super().__init__()
        self.title("Stationery Classifier - Wide View")
        self.geometry("1000x950")
        self.configure(bg="#121212")

        self.model = None
        self.img_size = 224
        self.webcam_active = False
        self.pred_buffer = deque(maxlen=10)

        self._build_ui()
        self._setup_drag_drop()
        self._try_load_last_model()

    def _build_ui(self):
        # Header
        tk.Label(self, text="Stationery Image Classifier", font=("Arial", 26, "bold"),
                 fg="#00ffc8", bg="#121212").pack(pady=20)

        # Buttons with Black Text
        btn_frame = tk.Frame(self, bg="#121212")
        btn_frame.pack(pady=10)

        def btn_style(btn):
            btn.config(font=("Arial", 11, "bold"), bg="#00ffc8", fg="black",
                       activebackground="#00cc99", activeforeground="black",
                       bd=0, padx=20, pady=10, cursor="hand2")

        self.btn_load_model = tk.Button(btn_frame, text="📂 Load Model", command=self.load_model);
        btn_style(self.btn_load_model);
        self.btn_load_model.pack(side=tk.LEFT, padx=10)
        self.btn_upload = tk.Button(btn_frame, text="📷 Upload Image", command=self.upload_image, state=tk.DISABLED);
        btn_style(self.btn_upload);
        self.btn_upload.pack(side=tk.LEFT, padx=10)
        self.btn_webcam = tk.Button(btn_frame, text="📹 Start Webcam", command=self.toggle_webcam, state=tk.DISABLED);
        btn_style(self.btn_webcam);
        self.btn_webcam.pack(side=tk.LEFT, padx=10)

        # Video Canvas
        self.canvas_frame = tk.Frame(self, bg="#333333", padx=2, pady=2);
        self.canvas_frame.pack(pady=15)
        self.canvas = tk.Canvas(self.canvas_frame, width=640, height=480, bg="#1a1a1a", highlightthickness=0);
        self.canvas.pack()

        # Ready Indicator
        self.status_label = tk.Label(self, text="● MODEL NOT LOADED", font=("Arial", 10, "bold"), fg="#ff4b4b",
                                     bg="#121212");
        self.status_label.pack()

        # Predictions
        self.res_frame = tk.Frame(self, bg="#1e1e1e", padx=30, pady=20);
        self.res_frame.pack(fill=tk.X, padx=100, pady=20)
        self.labels = [tk.Label(self.res_frame, text="", font=("Arial", 16, "bold"), fg="#ffffff", bg="#1e1e1e") for _
                       in range(3)]
        for lbl in self.labels: lbl.pack(pady=5)

    def _do_load(self, path):
        try:
            self.model = tf.keras.models.load_model(os.path.normpath(path))
            self.img_size = self.model.input_shape[1]
            self.status_label.config(text=f"● READY: {os.path.basename(path)}", fg="#00ffc8")
            self.canvas_frame.config(bg="#00ffc8")
            self.btn_upload.config(state=tk.NORMAL);
            self.btn_webcam.config(state=tk.NORMAL)
            with open(CONFIG_FILE, "w") as f:
                json.dump({"last_model": path}, f)
        except Exception as e:
            messagebox.showerror("Error", f"Load failed: {e}")

    def load_model(self):
        path = filedialog.askopenfilename(filetypes=[("Keras Model", "*.keras")])
        if path: self._do_load(path)

    def _try_load_last_model(self):
        if os.path.exists(CONFIG_FILE):
            try:
                with open(CONFIG_FILE, "r") as f:
                    path = json.load(f)["last_model"]
                if os.path.exists(path): self._do_load(path)
            except:
                pass

    def toggle_webcam(self):
        if not self.webcam_active:
            self.webcam = cv2.VideoCapture(0)
            self.webcam_active = True
            self.btn_webcam.config(text="🛑 Stop Webcam", bg="#ff4b4b")
            self.update_webcam()
        else:
            self.webcam_active = False
            if self.webcam: self.webcam.release()
            self.btn_webcam.config(text="📹 Start Webcam", bg="#00ffc8")
            self.canvas.delete("all")

    def update_webcam(self):
        if not self.webcam_active: return
        ret, frame = self.webcam.read()
        if not ret: return

        # Keep frame normal (Wide View)
        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape

        # 1. Computer Vision: Find Object Boundary (Hidden scanning)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (7, 7), 0)
        thresh = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 2)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        # Default scan box (stays still if nothing found)
        bx, by, bw, bh = w // 4, h // 4, w // 2, h // 2
        is_locked = False

        if contours:
            for cnt in sorted(contours, key=cv2.contourArea, reverse=True):
                area = cv2.contourArea(cnt)
                # Ignore tiny specks and the human (Human Filter)
                if 2500 < area < (w * h * 0.40):
                    bx, by, bw, bh = cv2.boundingRect(cnt)
                    # Add a little padding to the box
                    bx, by = max(0, bx - 20), max(0, by - 20)
                    bw, bh = min(w - bx, bw + 40), min(h - by, bh + 40)
                    break

        # 2. CNN Prediction (The invisible "Brain")
        crop = frame[by:by + bh, bx:bx + bw]
        if crop.size != 0:
            # Resize crop ONLY for the AI, not for the display
            prep = cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB), (self.img_size, self.img_size))
            preds = self.model.predict(np.expand_dims(prep.astype(np.float32), axis=0), verbose=0)[0]

            if np.max(preds) > CONFIDENCE_THRESHOLD:
                is_locked = True
                self.pred_buffer.append(preds)
                # Update Labels
                avg_preds = np.mean(self.pred_buffer, axis=0)
                top3 = np.argsort(avg_preds)[-3:][::-1]
                for i, idx in enumerate(top3):
                    self.labels[i].config(text=f"{CLASS_NAMES[idx]}: {avg_preds[idx] * 100:.1f}%",
                                          fg="#00ffc8" if i == 0 else "white")
            else:
                for lbl in self.labels: lbl.config(text="Searching...", fg="#555555")

        # 3. Final Render (STILL CAMERA + MOVING BOX)
        display_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        box_color = (0, 255, 200) if is_locked else (80, 80, 80)

        # Draw the box on the original wide-angle frame
        cv2.rectangle(display_frame, (bx, by), (bx + bw, by + bh), box_color, 2)
        cv2.putText(display_frame, "LOCKED" if is_locked else "SCANNING",
                    (bx, by - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, box_color, 2)

        # Scale to canvas size (640x480)
        img_pil = Image.fromarray(display_frame).resize((640, 480))
        self.img_tk = ImageTk.PhotoImage(img_pil)
        self.canvas.create_image(320, 240, image=self.img_tk)
        self.after(20, self.update_webcam)

    def _setup_drag_drop(self):
        self.drop_target_register(DND_FILES);
        self.dnd_bind("<<Drop>>", lambda e: self.process_static_image(e.data.strip("{}")))

    def upload_image(self):
        path = filedialog.askopenfilename(filetypes=[("Images", "*.jpg *.jpeg *.png")])
        if path: self.process_static_image(path)

    def process_static_image(self, path):
        if self.webcam_active: self.toggle_webcam()
        img = Image.open(path).convert("RGB")
        disp = img.copy();
        disp.thumbnail((640, 480));
        self.img_tk = ImageTk.PhotoImage(disp)
        self.canvas.create_image(320, 240, image=self.img_tk)
        prep = img.resize((self.img_size, self.img_size))
        preds = self.model.predict(np.expand_dims(np.array(prep, dtype=np.float32), axis=0), verbose=0)[0]
        top3 = np.argsort(preds)[-3:][::-1]
        for i, idx in enumerate(top3): self.labels[i].config(text=f"{CLASS_NAMES[idx]}: {preds[idx] * 100:.1f}%",
                                                             fg="#00ffc8" if i == 0 else "white")


if __name__ == "__main__":
    StationeryApp().mainloop()