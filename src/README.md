# Código Fuente

Esta carpeta contiene los scripts Python de línea de comandos del proyecto.

## Archivos

### inference.py
**Clasificación de Imágenes por CLI**

Script para clasificar dígitos desde archivos de imagen.

**Características:**
- Preprocesamiento avanzado
- Inversión automática de colores
- Binarización y centrado
- Detección de contornos

**Ejecutar:**
```bash
cd src
python inference.py
```
Nota: Modificar ruta de imagen en el código (línea 86)

---

### manuscript.py
**Aplicación de Dibujo con Tkinter**

Interfaz gráfica para dibujar y clasificar dígitos.

**Características:**
- Canvas 280x280 píxeles
- Dibujo con mouse
- Clasificación en tiempo real
- Mostrar confianza de predicción

**Ejecutar:**
```bash
cd src
python manuscript.py
```

---

### segmentation.py
**Detección en Tiempo Real con Webcam**

Captura video y detecta múltiples dígitos simultáneamente.

**Características:**
- Captura desde webcam
- Detección de contornos
- Filtrado por área y aspect ratio
- Bounding boxes con predicciones
- Umbral de confianza: 0.7

**Ejecutar:**
```bash
cd src
python segmentation.py
```
Presionar 'q' para salir

---

## Dependencias

Todos los scripts requieren:
- TensorFlow 2.20.0
- OpenCV
- NumPy
- Pillow

Instalar desde el directorio raíz:
```bash
pip install -r requirements.txt
```

## Rutas de Modelos

Todos los scripts están configurados para cargar modelos desde:
```
../models/modelo_cnn_digitos.h5
```

Asegúrate de que el modelo exista en la carpeta `models/` antes de ejecutar.

## Nota

La aplicación web principal (`app.py`) se encuentra en el directorio raíz del proyecto, no en esta carpeta.
