import tkinter as tk
from PIL import Image, ImageDraw
import numpy as np
import cv2
import tensorflow as tf
import os

model_path = os.path.join(os.path.dirname(__file__), '..', 'models', 'modelo_cnn_digitos.h5')
model = tf.keras.models.load_model(model_path)

class App:
    def __init__(self, root):
        self.root = root
        self.root.title("Clasificador Dígitos")
        
        self.canvas = tk.Canvas(root, width=280, height=280, bg='white')
        self.canvas.pack()
        
        self.image = Image.new('L', (280, 280), 'white')
        self.draw = ImageDraw.Draw(self.image)
        
        self.canvas.bind("<B1-Motion>", self.paint)
        
        btn_frame = tk.Frame(root)
        btn_frame.pack()
        
        tk.Button(btn_frame, text="Clasificar", command=self.classify).pack(side=tk.LEFT)
        tk.Button(btn_frame, text="Limpiar", command=self.clear).pack(side=tk.LEFT)
        
        self.label = tk.Label(root, text="Dibuja un dígito", font=('Arial', 16))
        self.label.pack()
        
    def paint(self, event):
        x, y = event.x, event.y
        r = 8
        self.canvas.create_oval(x-r, y-r, x+r, y+r, fill='black', outline='black')
        self.draw.ellipse([x-r, y-r, x+r, y+r], fill='black')
        
    def classify(self):
        img = np.array(self.image)
        img = cv2.resize(img, (28, 28))
        img = 255 - img
        img = img.astype('float32') / 255.0
        img = img.reshape(1, 28, 28, 1)
        
        pred = model.predict(img, verbose=0)
        digito = np.argmax(pred)
        conf = pred[0][digito]
        
        self.label.config(text=f"Dígito: {digito} - Confianza: {conf:.2%}")
        
    def clear(self):
        self.canvas.delete("all")
        self.image = Image.new('L', (280, 280), 'white')
        self.draw = ImageDraw.Draw(self.image)
        self.label.config(text="Dibuja un dígito")

root = tk.Tk()
app = App(root)
root.mainloop()