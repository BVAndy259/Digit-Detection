# Notebooks de Entrenamiento

Esta carpeta contiene los notebooks de Jupyter para el entrenamiento y análisis de modelos.

## Contenido

### Andy_Barreda.ipynb
Notebook principal del proyecto que incluye:

**1. Carga de Datos**
- Dataset MNIST (70,000 imágenes)
- Visualización de ejemplos

**2. Preprocesamiento**
- Normalización de píxeles [0, 1]
- Reshape para CNN (28x28x1)
- Flatten para modelos tradicionales (784 features)
- One-hot encoding de etiquetas
- División train/validation (90/10)

**3. Data Augmentation**
- Rotación ±10°
- Desplazamiento horizontal/vertical ±10%
- Zoom ±10%

**4. Entrenamiento CNN**
- Arquitectura de 3 bloques convolucionales
- BatchNormalization y Dropout
- Callbacks: EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
- 50 épocas máximo

**5. Entrenamiento de Modelos Tradicionales**
- SVM con kernel RBF
- KNN con k=3
- Subset de 10,000 muestras por velocidad

**6. Evaluación y Comparación**
- Métricas de accuracy
- Matrices de confusión
- Reportes de clasificación
- Visualización de predicciones incorrectas
- Gráficos de entrenamiento (accuracy/loss)

**7. Guardado de Modelos**
- CNN: `../models/modelo_cnn_digitos.h5`
- SVM: `../models/modelo_svm.pkl`
- KNN: `../models/modelo_knn.pkl`

## Ejecución

### Con Jupyter Notebook
```bash
jupyter notebook train_digits.ipynb
```

### Con VS Code
1. Abrir el archivo .ipynb
2. Seleccionar kernel de Python
3. Ejecutar todas las celdas (Run All)

### Tiempo de Ejecución Estimado
- Con GPU: ~5-10 minutos
- Sin GPU: ~15-30 minutos

## Requisitos

Ver archivo `requirements.txt` en el directorio raíz, o instalar:

```bash
pip install scikit-learn opencv-python-headless matplotlib seaborn tensorflow numpy pandas
```
