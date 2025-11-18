# Directorio de Modelos

Esta carpeta contiene los modelos entrenados del proyecto.

## Modelos Incluidos

### modelo_cnn_digitos.h5
- **Tipo**: Red Neuronal Convolucional (CNN)
- **Framework**: TensorFlow/Keras
- **Precisión**: >99% en MNIST test set
- **Uso**: Modelo principal para reconocimiento de dígitos
- **Tamaño**: ~1.2 MB

### best_cnn_model.h5 (Generado durante entrenamiento)
- **Tipo**: Checkpoint del mejor modelo CNN
- **Guardado**: Automáticamente por ModelCheckpoint callback
- **Criterio**: Mayor accuracy en validación

### modelo_svm.pkl
- **Tipo**: Support Vector Machine
- **Framework**: scikit-learn
- **Kernel**: RBF
- **Uso**: Comparación con CNN

### modelo_knn.pkl
- **Tipo**: K-Nearest Neighbors
- **Framework**: scikit-learn
- **k**: 3
- **Uso**: Comparación con CNN

## Generación de Modelos

Para generar estos modelos, ejecuta el notebook:

```bash
cd notebooks
jupyter notebook train_digits.ipynb
```

O desde VS Code, abre y ejecuta todas las celdas del notebook.

Los modelos se guardarán automáticamente en esta carpeta al finalizar el entrenamiento.
