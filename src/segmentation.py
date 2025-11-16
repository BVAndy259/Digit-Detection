import cv2
import numpy as np
import tensorflow as tf
import os

model_path = os.path.join(os.path.dirname(__file__), '..', 'models', 'modelo_cnn_digitos.h5')
model = tf.keras.models.load_model(model_path)

def preprocesar_digito(roi):
    roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if len(roi.shape) == 3 else roi
    _, roi_thresh = cv2.threshold(roi_gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    
    contornos_roi, _ = cv2.findContours(roi_thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contornos_roi:
        return None
    
    x_min, y_min = roi_thresh.shape[1], roi_thresh.shape[0]
    x_max, y_max = 0, 0
    for cnt in contornos_roi:
        x, y, w, h = cv2.boundingRect(cnt)
        x_min = min(x_min, x)
        y_min = min(y_min, y)
        x_max = max(x_max, x + w)
        y_max = max(y_max, y + h)
    
    if x_max <= x_min or y_max <= y_min:
        return None
    
    roi_crop = roi_thresh[y_min:y_max, x_min:x_max]
    h, w = roi_crop.shape
    
    if h > w:
        pad = (h - w) // 2
        roi_crop = cv2.copyMakeBorder(roi_crop, 0, 0, pad, pad, cv2.BORDER_CONSTANT, value=0)
    else:
        pad = (w - h) // 2
        roi_crop = cv2.copyMakeBorder(roi_crop, pad, pad, 0, 0, cv2.BORDER_CONSTANT, value=0)
    
    roi_resize = cv2.resize(roi_crop, (28, 28), interpolation=cv2.INTER_AREA)
    roi_norm = roi_resize.astype('float32') / 255.0
    roi_input = roi_norm.reshape(1, 28, 28, 1)
    
    return roi_input

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    
    contornos, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    for contorno in contornos:
        x, y, w, h = cv2.boundingRect(contorno)
        area = cv2.contourArea(contorno)
        
        if area < 500 or w < 20 or h < 20:
            continue
        
        aspect_ratio = h / float(w)
        if aspect_ratio < 0.5 or aspect_ratio > 3.5:
            continue
        
        roi = frame[y:y+h, x:x+w]
        roi_proc = preprocesar_digito(roi)
        
        if roi_proc is not None:
            pred = model.predict(roi_proc, verbose=0)
            digito = np.argmax(pred)
            confianza = pred[0][digito]
            
            if confianza > 0.7:
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
                cv2.putText(frame, f'{digito} ({confianza:.2f})', (x, y-10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
    
    cv2.imshow('Deteccion Digitos', frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()