import tkinter as tk
from tkinter import filedialog
from tkinter import ttk
from PIL import Image, ImageTk
import cv2
import numpy as np
from keras_facenet import FaceNet
from sklearn.metrics.pairwise import cosine_similarity
import threading

embedder = FaceNet()

class FaceCompareApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Face Comparison")
        self.root.geometry("800x600")
        self.root.configure(bg='#11233c')

        # Header
        header = tk.Label(root, text="Face Comparison", font=("Helvetica", 20, "bold"),
                          bg="#274e88", fg="white")
        header.pack(fill=tk.X, pady=(0, 10))

        # Upload Buttons and Image Previews
        button_frame = tk.Frame(root, bg="#11233c")
        button_frame.pack(pady=10)

        left_frame = tk.Frame(button_frame, bg="#11233c")
        left_frame.grid(row=0, column=0, padx=20)

        self.img1_btn = tk.Button(left_frame, text="UPLOAD FOTO 1", command=self.upload_photo1,
                                  bg="#274e88", fg="white", font=("Helvetica", 12), width=20, height=2)
        self.img1_btn.pack()
        self.img1_canvas = tk.Canvas(left_frame, width=200, height=200, bg="#11233c", highlightthickness=0)
        self.img1_canvas.pack(pady=5)

        right_frame = tk.Frame(button_frame, bg="#11233c")
        right_frame.grid(row=0, column=1, padx=20)

        self.img2_btn = tk.Button(right_frame, text="UPLOAD FOTO 2", command=self.upload_photo2,
                                  bg="#274e88", fg="white", font=("Helvetica", 12), width=20, height=2)
        self.img2_btn.pack()
        self.img2_canvas = tk.Canvas(right_frame, width=200, height=200, bg="#11233c", highlightthickness=0)
        self.img2_canvas.pack(pady=5)

        self.compare_btn = tk.Button(root, text="START", command=self.start_comparison,
                                     font=("Helvetica", 14, "bold"), bg="#274e88", fg="white", width=15, height=2)
        self.compare_btn.pack(pady=20)

        self.progress = ttk.Progressbar(root, orient="horizontal", length=400, mode="determinate")
        self.progress.pack(pady=(0, 10))

        self.result_label = tk.Label(root, text="", font=("Helvetica", 14), bg="#11233c", fg="white")
        self.result_label.pack()

        self.img1_path = None
        self.img2_path = None

    def upload_photo1(self):
        path = filedialog.askopenfilename(filetypes=[("Image Files", "*.jpg *.jpeg *.png")])
        if path:
            self.img1_path = path
            img = Image.open(path).resize((180, 180))
            img_tk = ImageTk.PhotoImage(img)
            self.img1_canvas.delete("all")
            self.img1_canvas.create_rectangle(10, 10, 190, 190, outline="white", width=5)
            self.img1_canvas.create_image(100, 100, image=img_tk)
            self.img1_canvas.image = img_tk

    def upload_photo2(self):
        path = filedialog.askopenfilename(filetypes=[("Image Files", "*.jpg *.jpeg *.png")])
        if path:
            self.img2_path = path
            img = Image.open(path).resize((180, 180))
            img_tk = ImageTk.PhotoImage(img)
            self.img2_canvas.delete("all")
            self.img2_canvas.create_rectangle(10, 10, 190, 190, outline="white", width=5)
            self.img2_canvas.create_image(100, 100, image=img_tk)
            self.img2_canvas.image = img_tk

    def preprocess(self, image_path):
        img = cv2.imread(image_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (160, 160))
        return img

    def start_comparison(self):
        self.result_label.config(text="Loading...", fg="#88c0ff")
        self.progress["value"] = 0
        thread = threading.Thread(target=self.compare_faces)
        thread.start()

    def compare_faces(self):
        if not self.img1_path or not self.img2_path:
            self.root.after(0, lambda: self.result_label.config(
                text="Mohon upload dua foto terlebih dahulu.", fg="red"))
            return

        img1 = self.preprocess(self.img1_path)
        img2 = self.preprocess(self.img2_path)

        emb1 = embedder.embeddings([img1])[0]
        emb2 = embedder.embeddings([img2])[0]

        sim = cosine_similarity([emb1], [emb2])[0][0]
        percent = sim * 100

        self.root.after(0, lambda: self.animate_result(percent))

    def animate_result(self, target_percent):
        current = 0
        delay = 10

        def update():
            nonlocal current
            if current < target_percent:
                current += 1
                self.progress["value"] = current
                self.result_label.config(text=f"Menghitung... {current:.0f}%", fg="#88c0ff")
                self.root.after(delay, update)
            else:
                color = "green" if target_percent > 70 else "orange"
                self.progress["value"] = target_percent
                self.result_label.config(text=f"Kemiripan wajah: {target_percent:.2f}%", fg=color)

        update()

if __name__ == "__main__":
    root = tk.Tk()
    app = FaceCompareApp(root)
    root.mainloop()
