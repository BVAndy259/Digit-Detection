from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
import tensorflow as tf
import numpy as np
import cv2
import base64
from PIL import Image
import io

app = Flask(__name__)
CORS(app)

model = tf.keras.models.load_model('models/modelo_cnn_digitos.h5')


def preprocesar_digito(roi):
    """Preprocesa un ROI para clasificación"""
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

def process_frame_segmentation(frame):
    """Procesa un frame para detección de dígitos"""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    
    contornos, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    detections = []
    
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
            digito = int(np.argmax(pred))
            confianza = float(pred[0][digito])
            
            if confianza > 0.7:
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
                cv2.putText(frame, f'{digito} ({confianza:.2f})', (x, y-10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                
                detections.append({
                    'digito': digito,
                    'confianza': confianza,
                    'bbox': [x, y, w, h]
                })
    
    return frame, detections


@app.route('/')
def index():
    """Página principal"""
    return render_template('index.html')


@app.route('/api/inference', methods=['POST'])
def inference():
    """Endpoint para clasificar una imagen subida"""
    try:
        data = request.get_json()
        image_data = data['image'].split(',')[1]
        image_bytes = base64.b64decode(image_data)
        
        img = Image.open(io.BytesIO(image_bytes)).convert('L')
        img_array = np.array(img)
        
        if np.mean(img_array) > 127:
            img_array = 255 - img_array
        
        img_array = cv2.GaussianBlur(img_array, (5, 5), 0)
        _, img_array = cv2.threshold(img_array, 0, 255, 
                                     cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        contours, _ = cv2.findContours(img_array, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            cnt = max(contours, key=cv2.contourArea)
            x, y, w, h = cv2.boundingRect(cnt)
            margin = 10
            x = max(0, x - margin)
            y = max(0, y - margin)
            w = min(img_array.shape[1] - x, w + 2 * margin)
            h = min(img_array.shape[0] - y, h + 2 * margin)
            img_crop = img_array[y:y+h, x:x+w]
        else:
            img_crop = img_array

        h, w = img_crop.shape
        size = max(h, w)
        img_square = np.zeros((size, size), dtype=np.uint8)
        y_offset = (size - h) // 2
        x_offset = (size - w) // 2
        img_square[y_offset:y_offset+h, x_offset:x_offset+w] = img_crop

        img_resized = cv2.resize(img_square, (28, 28),
                                interpolation=cv2.INTER_AREA)
        img_norm = img_resized.astype('float32') / 255.0
        img_input = img_norm.reshape(1, 28, 28, 1)
        
        prediccion = model.predict(img_input, verbose=0)
        digito = int(np.argmax(prediccion))
        confianza = float(prediccion[0][digito])
        
        return jsonify({
            'success': True,
            'digito': digito,
            'confianza': confianza,
            'probabilidades': prediccion[0].tolist()
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 400

@app.route('/api/manuscript', methods=['POST'])
def manuscript():
    """Endpoint para clasificar un dígito dibujado"""
    try:
        data = request.get_json()
        image_data = data['image'].split(',')[1]
        image_bytes = base64.b64decode(image_data)
        
        img = Image.open(io.BytesIO(image_bytes)).convert('L')
        img_array = np.array(img)

        img_array = cv2.resize(img_array, (28, 28))
        img_array = 255 - img_array
        img_array = img_array.astype('float32') / 255.0
        img_array = img_array.reshape(1, 28, 28, 1)
        
        pred = model.predict(img_array, verbose=0)
        digito = int(np.argmax(pred))
        conf = float(pred[0][digito])
        
        return jsonify({
            'success': True,
            'digito': digito,
            'confianza': conf,
            'probabilidades': pred[0].tolist()
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 400

@app.route('/api/segmentation/process', methods=['POST'])
def process_segmentation():
    """Procesar frame del cliente para detección de dígitos"""
    try:
        data = request.get_json()
        image_data = data['image'].split(',')[1]
        image_bytes = base64.b64decode(image_data)
        
        # Convertir a array numpy
        img = Image.open(io.BytesIO(image_bytes))
        frame = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
        
        # Procesar frame
        processed_frame, detections = process_frame_segmentation(frame)
        
        # Codificar frame procesado
        _, buffer = cv2.imencode('.jpg', processed_frame)
        frame_base64 = base64.b64encode(buffer).decode('utf-8')
        
        return jsonify({
            'success': True,
            'frame': f'data:image/jpeg;base64,{frame_base64}',
            'detections': detections
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 400


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000, threaded=True)
