# Sistema de Reconocimiento de Dígitos Manuscritos

Proyecto integral de Machine Learning para reconocimiento de dígitos manuscritos utilizando redes neuronales convolucionales (CNN) entrenadas con el dataset MNIST. El sistema incluye entrenamiento de modelos, scripts de línea de comandos y una aplicación web interactiva.

## Descripción General

Este proyecto implementa un sistema completo de clasificación de dígitos manuscritos que incluye:

- Entrenamiento y comparación de tres modelos: CNN, SVM y KNN
- Aplicaciones de escritorio con Tkinter
- Scripts de inferencia por línea de comandos
- Detección en tiempo real usando webcam
- Interfaz web profesional con Flask

## Características Principales

### 1. Entrenamiento de Modelos

**Red Neuronal Convolucional (CNN)**
- Arquitectura de 3 bloques convolucionales con BatchNormalization
- Data augmentation para mejorar generalización
- Early stopping y learning rate scheduling
- Precisión superior al 99% en el conjunto de prueba

**Modelos Tradicionales**
- Support Vector Machine (SVM) con kernel RBF
- K-Nearest Neighbors (KNN) con k=3
- Comparación de rendimiento entre modelos

### 2. Aplicaciones de Línea de Comandos

**Manuscript (Escritura Manual)**
- Interfaz gráfica con Tkinter para dibujar dígitos
- Clasificación en tiempo real
- Muestra confianza de la predicción

**Inference (Clasificación de Imágenes)**
- Procesa imágenes desde archivos
- Preprocesamiento avanzado: inversión de colores, binarización y centrado
- Muestra dígito predicho y nivel de confianza

**Segmentation (Detección en Tiempo Real)**
- Captura de video desde webcam
- Detección automática de múltiples dígitos
- Muestra bounding boxes y predicciones en tiempo real

### 3. Aplicación Web Interactiva

**Dibujar Dígito**
- Canvas HTML5 para dibujar con el mouse
- Clasificación instantánea al presionar un botón
- Visualización de probabilidades por cada clase (0-9)

**Subir Imagen**
- Carga de imágenes desde el sistema de archivos
- Vista previa antes de clasificar
- Procesamiento automático de diferentes formatos

**Detección en Tiempo Real**
- Streaming de video procesado
- Detección de múltiples dígitos simultáneos
- Actualización a aproximadamente 10 FPS


## Requisitos del Sistema

### Para Entrenamiento de Modelos

El notebook `Andy_Barreda.ipynb` requiere las siguientes dependencias:

```bash
pip install scikit-learn opencv-python-headless matplotlib seaborn tensorflow numpy pandas
```

**Especificaciones mínimas recomendadas:**
- Python 3.8 o superior
- 8 GB de RAM
- GPU compatible con CUDA (opcional, mejora velocidad de entrenamiento)

### Para Aplicación Web y Scripts

```bash
pip install -r requirements.txt
```

**Contenido de requirements.txt:**
- flask==3.1.0
- flask-cors==5.0.0
- tensorflow==2.20.0
- numpy>=1.26.0,<2.0.0
- opencv-python==4.10.0.84
- Pillow==11.0.0

## Instalación y Configuración

### 1. Clonar o Descargar el Proyecto

```bash
cd "Final Proyect"
```

### 2. Crear Entorno Virtual (Recomendado)

```bash
python -m venv venv
```

**Activar entorno:**
- Windows: `venv\Scripts\activate`
- Linux/Mac: `source venv/bin/activate`

### 3. Instalar Dependencias

```bash
pip install -r requirements.txt
```

### 4. Entrenar el Modelo (si no existe)

Si la carpeta `models/` está vacía o no tiene `modelo_cnn_digitos.h5`:

```bash
cd notebooks
# Abrir y ejecutar Andy_Barreda.ipynb con Jupyter o VS Code
```

El modelo se guardará automáticamente en `models/modelo_cnn_digitos.h5`

## Entrenamiento del Modelo

### Ejecutar Notebook de Entrenamiento

1. Navegar a la carpeta de notebooks:
```bash
cd notebooks
```

2. Abrir el notebook:
   - Con Jupyter: `jupyter notebook Andy_Barreda.ipynb`
   - Con VS Code: Abrir el archivo .ipynb y ejecutar todas las celdas

### Proceso de Entrenamiento

**Carga y Preprocesamiento de Datos:**
- Descarga automática del dataset MNIST (70,000 imágenes)
- Normalización de píxeles a rango [0, 1]
- División en conjuntos de entrenamiento (90%) y validación (10%)
- Conversión de etiquetas a formato one-hot

**Arquitectura del Modelo CNN:**
```
Capa                    Salida              Parámetros
Conv2D (32 filtros)     (26, 26, 32)        320
BatchNormalization      (26, 26, 32)        128
MaxPooling2D            (13, 13, 32)        0
Conv2D (64 filtros)     (11, 11, 64)        18,496
BatchNormalization      (11, 11, 64)        256
MaxPooling2D            (5, 5, 64)          0
Conv2D (128 filtros)    (3, 3, 128)         73,856
BatchNormalization      (3, 3, 128)         512
Flatten                 1152                0
Dense (128 unidades)    128                 147,584
Dropout (0.5)           128                 0
Dense (64 unidades)     64                  8,256
Dropout (0.3)           64                  0
Dense (10 unidades)     10                  650
```

**Data Augmentation:**
- Rotación aleatoria (±10 grados)
- Desplazamiento horizontal y vertical (±10%)
- Zoom aleatorio (±10%)

**Configuración de Entrenamiento:**
- Optimizador: Adam (learning rate inicial: 0.001)
- Función de pérdida: Categorical Crossentropy
- Épocas: 50 (con early stopping)
- Batch size: 128
- Callbacks: Early Stopping, ReduceLROnPlateau, ModelCheckpoint

**Modelos Comparativos:**
- SVM: kernel RBF, C=10, entrenado con 10,000 muestras
- KNN: k=3, entrenado con 10,000 muestras

### Resultados Esperados

- CNN Accuracy: >99%
- SVM Accuracy: ~97%
- KNN Accuracy: ~96%

El modelo CNN entrenado se guarda como `modelo_cnn_digitos.h5` en el directorio raíz.

## Uso del Sistema

### Aplicación Web (Recomendado)

1. Iniciar el servidor Flask:
```bash
python app.py
```

2. Abrir navegador en: `http://localhost:5000`

3. Utilizar las tres pestañas disponibles:
   - **Dibujar Dígito**: Canvas para dibujar con el mouse
   - **Subir Imagen**: Cargar imagen desde archivo
   - **Detección en Tiempo Real**: Usar webcam para detección

### Scripts de Línea de Comandos

**Clasificar Imagen Individual:**
```bash
python inference.py
```
Nota: Modificar la ruta de la imagen en el código (línea 83)

**Aplicación de Dibujo con Tkinter:**
```bash
python manuscript.py
```

**Detección en Tiempo Real con OpenCV:**
```bash
python segmentation.py
```
Presionar 'q' para salir


## Estructura del Proyecto

```
Final Proyect/
├── src/                        # Código fuente Python
│   ├── inference.py           # Script de clasificación de imágenes
│   ├── manuscript.py          # Aplicación Tkinter para dibujar
│   ├── segmentation.py        # Detección en tiempo real con webcam
│   └── README.md              # Documentación de scripts
│
├── models/                     # Modelos entrenados
│   ├── modelo_cnn_digitos.h5  # Modelo CNN principal
│   ├── best_cnn_model.h5      # Checkpoint del mejor modelo
│   ├── modelo_svm.pkl         # Modelo SVM (comparación)
│   ├── modelo_knn.pkl         # Modelo KNN (comparación)
│   └── README.md              # Documentación de modelos
│
├── notebooks/                  # Notebooks de entrenamiento
│   ├── Andy_Barreda.ipynb     # Notebook principal de entrenamiento
│   └── README.md              # Documentación de notebooks
│
├── templates/                  # Templates HTML del frontend
│   └── index.html             # Interfaz web principal
│
├── static/                     # Recursos estáticos del frontend
│   ├── style.css              # Estilos profesionales
│   └── script.js              # Lógica del frontend
│
├── app.py                      # Backend Flask con API REST
├── requirements.txt            # Dependencias Python
└── README.md                   # Este archivo
```

## Tecnologías Utilizadas


### Machine Learning y Deep Learning
- **TensorFlow/Keras 2.20.0**: Framework de deep learning
- **scikit-learn**: Implementación de SVM y KNN
- **NumPy**: Operaciones numéricas y matriciales

### Procesamiento de Imágenes
- **OpenCV**: Captura de video, preprocesamiento y detección de contornos
- **Pillow**: Manipulación de imágenes

### Visualización y Análisis
- **Matplotlib**: Gráficos de entrenamiento y resultados
- **Seaborn**: Matrices de confusión y visualizaciones estadísticas
- **Pandas**: Análisis de resultados

### Backend Web
- **Flask 3.1.0**: Framework web para Python
- **Flask-CORS 5.0.0**: Manejo de CORS para API REST

### Frontend Web
- **HTML5 Canvas**: Dibujo interactivo de dígitos
- **CSS3**: Diseño profesional y responsive
- **JavaScript (Vanilla)**: Lógica de interfaz y comunicación con API

## Arquitectura de la Aplicación Web

### Backend (Flask)

**API REST Endpoints:**

#### POST /api/manuscript
Clasifica un dígito dibujado en canvas.

**Request:**
```json
{
  "image": "data:image/png;base64,iVBORw0KGgoAAAANS..."
}
```

**Response:**
```json
{
  "success": true,
  "digito": 5,
  "confianza": 0.9876,
  "probabilidades": [0.001, 0.002, 0.003, 0.004, 0.005, 0.987, 0.001, 0.0005, 0.0003, 0.0002]
}
```

#### POST /api/inference
Clasifica una imagen subida desde archivo.

**Request:** Igual que /api/manuscript

**Response:** Igual que /api/manuscript

#### POST /api/segmentation/process
Procesa un frame de video capturado desde la cámara del cliente para detectar dígitos en tiempo real.

**Request:**
```json
{
  "image": "data:image/jpeg;base64,/9j/4AAQSkZJRgAB..."
}
```

**Response:**
```json
{
  "success": true,
  "frame": "data:image/jpeg;base64,/9j/4AAQSkZJRgAB...",
  "detections": [
    {
      "digito": 7,
      "confianza": 0.9234,
      "bbox": [120, 85, 45, 60]
    }
  ]
}
```

**Nota:** Este endpoint utiliza la cámara del **cliente** (navegador), no del servidor, garantizando privacidad. El navegador captura frames usando `navigator.mediaDevices.getUserMedia()` y los envía al servidor para procesamiento.

### Preprocesamiento de Imágenes

El sistema implementa preprocesamiento avanzado para mejorar la precisión:

**Para imágenes subidas (inference):**
1. Detección automática de fondo (claro/oscuro)
2. Inversión de colores si es necesario (MNIST usa fondo negro)
3. Binarización con threshold OTSU
4. Detección de contornos del dígito
5. Recorte y centrado del dígito
6. Padding para mantener aspecto cuadrado
7. Redimensionamiento a 28x28 píxeles
8. Normalización a rango [0, 1]

**Para canvas de dibujo (manuscript):**
1. Conversión a escala de grises
2. Redimensionamiento a 28x28 píxeles
3. Inversión de colores (canvas tiene fondo blanco)
4. Normalización a rango [0, 1]

**Para detección en tiempo real (segmentation):**
1. Conversión a escala de grises
2. Filtro Gaussiano para reducir ruido
3. Binarización con threshold OTSU
4. Detección de contornos
5. Filtrado por área y aspect ratio
6. Procesamiento individual de cada ROI detectado

### Frontend

**Características de la Interfaz:**
- Diseño profesional con paleta de colores corporativa
- Sistema de pestañas para navegación
- Canvas HTML5 con eventos de mouse y touch
- Visualización de probabilidades con barras animadas
- Captura de video desde la cámara del cliente (navegador)
- Diseño responsive para diferentes tamaños de pantalla

**Seguridad y Privacidad:**
- La webcam se accede directamente desde el navegador del usuario
- Los frames se capturan localmente con `navigator.mediaDevices.getUserMedia()`
- Solo los frames necesarios se envían al servidor para procesamiento
- El servidor **NO** accede a su cámara, garantizando privacidad

## Notas Técnicas

### Compatibilidad del Modelo

El modelo fue entrenado con el dataset MNIST que tiene las siguientes características:
- Imágenes en escala de grises de 28x28 píxeles
- Fondo negro (valor 0)
- Dígitos en blanco (valor 255)
- Dígitos centrados y normalizados

Para mejores resultados con imágenes propias:
- Usar fondo blanco con dígito negro (se invierte automáticamente)
- Escribir dígitos grandes y claros
- Evitar ruido excesivo en el fondo

### Optimizaciones Implementadas

1. **Binarización adaptativa**: Elimina ruido de fondo en imágenes reales
2. **Detección de contornos**: Centra el dígito automáticamente
3. **Inversión automática**: Detecta y corrige orientación de colores
4. **Captura client-side**: Acceso a cámara del navegador en lugar del servidor
5. **Procesamiento eficiente**: ~5 FPS para balance rendimiento/latencia

## Solución de Problemas Comunes


**Problema: Error al cargar el modelo**
- Solución: Asegúrate de que `modelo_cnn_digitos.h5` exista en el directorio raíz
- Si no existe, ejecuta el notebook de entrenamiento completo

**Problema: Predicciones incorrectas con imágenes propias**
- Solución: Las imágenes deben tener fondo claro y dígito oscuro (se invierten automáticamente)
- Asegúrate de que el dígito esté centrado y sin mucho ruido de fondo
- Usa imágenes claras con buen contraste

**Problema: Error de cámara en la aplicación web**
- Solución: Verifica que el navegador tenga permisos para acceder a la webcam
- Usa HTTPS o localhost (algunos navegadores bloquean acceso a cámara en HTTP)
- Comprueba que ninguna otra aplicación esté usando la cámara

**Problema: Puerto 5000 ocupado**
- Solución: Cambia el puerto en `app.py` línea final:
  ```python
  app.run(debug=True, host='0.0.0.0', port=5001, threaded=True)
  ```

**Problema: Error de instalación de TensorFlow**
- Solución: Verifica la versión de Python (requiere 3.8-3.13)
- En Windows, asegúrate de tener Visual C++ Redistributable instalado
- Prueba con: `pip install tensorflow --upgrade`

**Problema: Error de módulo no encontrado**
- Solución: Activa el entorno virtual y reinstala dependencias:
  ```bash
  pip install -r requirements.txt
  ```

**Problema: Canvas no dibuja en la aplicación web**
- Solución: Limpia el caché del navegador (Ctrl + F5)
- Verifica que JavaScript esté habilitado
- Usa un navegador moderno (Chrome, Firefox, Edge)

## Mejoras Futuras

- Implementación de modelo multi-clase para caracteres alfanuméricos
- Exportación del modelo a TensorFlow.js para inferencia en el navegador
- Implementación de WebSocket para streaming más eficiente
- API de reconocimiento de ecuaciones matemáticas
- Soporte para detección de múltiples líneas de texto
- Optimización del modelo para dispositivos móviles (TensorFlow Lite)
- Implementación de autenticación y almacenamiento de predicciones

## Contribuciones y Licencia

Este es un proyecto académico desarrollado como parte del curso de Machine Learning y Deep Learning.

**Autores:**
- Andy Barreda

**Fecha:** Noviembre 2025