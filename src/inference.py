import tensorflow as tf
import numpy as np
import cv2
import os

model_path = os.path.join(os.path.dirname(__file__), '..', 'models', 'modelo_cnn_digitos.h5')
model = tf.keras.models.load_model(model_path)

def clasificar(imagen_path, debug=False):
    img = cv2.imread(imagen_path, cv2.IMREAD_GRAYSCALE)

    if np.mean(img) > 127:
        img = 255 - img

    img = cv2.GaussianBlur(img, (5, 5), 0)
    _, img = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    contours, _ = cv2.findContours(img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if contours:
        cnt = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(cnt)
        margin = 10
        x = max(0, x - margin)
        y = max(0, y - margin)
        w = min(img.shape[1] - x, w + 2 * margin)
        h = min(img.shape[0] - y, h + 2 * margin)
        
        img_crop = img[y:y+h, x:x+w]
    else:
        img_crop = img

    h, w = img_crop.shape
    size = max(h, w)

    img_square = np.zeros((size, size), dtype=np.uint8)
    y_offset = (size - h) // 2
    x_offset = (size - w) // 2
    img_square[y_offset:y_offset+h, x_offset:x_offset+w] = img_crop

    img_resized = cv2.resize(img_square, (28, 28), interpolation=cv2.INTER_AREA)

    img_norm = img_resized.astype('float32') / 255.0
    img_input = img_norm.reshape(1, 28, 28, 1)

    if debug:
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 4, figsize=(12, 3))
        axes[0].imshow(cv2.imread(imagen_path, cv2.IMREAD_GRAYSCALE), cmap='gray')
        axes[0].set_title('Original')
        axes[1].imshow(img, cmap='gray')
        axes[1].set_title('Binarizada')
        axes[2].imshow(img_square, cmap='gray')
        axes[2].set_title('Cuadrada')
        axes[3].imshow(img_resized, cmap='gray')
        axes[3].set_title('28x28')
        for ax in axes:
            ax.axis('off')
        plt.tight_layout()
        plt.show()

    prediccion = model.predict(img_input, verbose=0)
    digito = np.argmax(prediccion)
    confianza = prediccion[0][digito]
    
    return digito, confianza

if __name__ == '__main__':
    resultado, conf = clasificar('../test_images/image_test.png', debug=False)
    print(f'Dígito: {resultado}, Confianza: {conf:.4f}')