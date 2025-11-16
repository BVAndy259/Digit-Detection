// TABS
const tabButtons = document.querySelectorAll('.tab-button');
const tabContents = document.querySelectorAll('.tab-content');

tabButtons.forEach(button => {
    button.addEventListener('click', () => {
        const tabName = button.getAttribute('data-tab');
        
        // Remover active de todos
        tabButtons.forEach(btn => btn.classList.remove('active'));
        tabContents.forEach(content => content.classList.remove('active'));
        
        // Activar el seleccionado
        button.classList.add('active');
        document.getElementById(tabName).classList.add('active');
        
        // Detener cámara si se cambia de tab
        if (tabName !== 'segmentation' && cameraInterval) {
            stopCamera();
        }
    });
});

// MANUSCRIPT (Dibujar)
const canvas = document.getElementById('drawCanvas');
const ctx = canvas.getContext('2d');
let isDrawing = false;

// Configurar canvas
ctx.fillStyle = 'white';
ctx.fillRect(0, 0, canvas.width, canvas.height);
ctx.strokeStyle = 'black';
ctx.lineWidth = 15;
ctx.lineCap = 'round';
ctx.lineJoin = 'round';

canvas.addEventListener('mousedown', (e) => {
    isDrawing = true;
    ctx.beginPath();
    const rect = canvas.getBoundingClientRect();
    ctx.moveTo(e.clientX - rect.left, e.clientY - rect.top);
});

canvas.addEventListener('mousemove', (e) => {
    if (!isDrawing) return;
    const rect = canvas.getBoundingClientRect();
    ctx.lineTo(e.clientX - rect.left, e.clientY - rect.top);
    ctx.stroke();
});

canvas.addEventListener('mouseup', () => {
    isDrawing = false;
});

canvas.addEventListener('mouseleave', () => {
    isDrawing = false;
});

// Touch events para móviles
canvas.addEventListener('touchstart', (e) => {
    e.preventDefault();
    isDrawing = true;
    ctx.beginPath();
    const rect = canvas.getBoundingClientRect();
    const touch = e.touches[0];
    ctx.moveTo(touch.clientX - rect.left, touch.clientY - rect.top);
});

canvas.addEventListener('touchmove', (e) => {
    e.preventDefault();
    if (!isDrawing) return;
    const rect = canvas.getBoundingClientRect();
    const touch = e.touches[0];
    ctx.lineTo(touch.clientX - rect.left, touch.clientY - rect.top);
    ctx.stroke();
});

canvas.addEventListener('touchend', () => {
    isDrawing = false;
});

// Limpiar canvas
document.getElementById('clearBtn').addEventListener('click', () => {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    // Rellenar con blanco de nuevo
    ctx.fillStyle = 'white';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = 'black';  // Restaurar para dibujar
    document.getElementById('drawResult').classList.remove('show');
    document.getElementById('drawProbabilities').classList.remove('show');
});

// Clasificar dibujo
document.getElementById('classifyDrawBtn').addEventListener('click', async () => {
    const imageData = canvas.toDataURL('image/png');
    
    try {
        const response = await fetch('/api/manuscript', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({ image: imageData })
        });
        
        const data = await response.json();
        
        if (data.success) {
            showResult('drawResult', data.digito, data.confianza);
            showProbabilities('drawProbabilities', data.probabilidades);
        } else {
            alert('Error: ' + data.error);
        }
    } catch (error) {
        console.error('Error:', error);
        alert('Error al clasificar el dígito');
    }
});

// INFERENCE (Subir imagen)
const fileInput = document.getElementById('fileInput');
const uploadBtn = document.getElementById('uploadBtn');
const previewContainer = document.getElementById('previewContainer');
const imagePreview = document.getElementById('imagePreview');
const classifyImageBtn = document.getElementById('classifyImageBtn');

uploadBtn.addEventListener('click', () => {
    fileInput.click();
});

fileInput.addEventListener('change', (e) => {
    const file = e.target.files[0];
    if (file) {
        const reader = new FileReader();
        reader.onload = (e) => {
            imagePreview.src = e.target.result;
            previewContainer.style.display = 'block';
            classifyImageBtn.style.display = 'inline-block';
        };
        reader.readAsDataURL(file);
    }
});

classifyImageBtn.addEventListener('click', async () => {
    const imageData = imagePreview.src;
    
    try {
        const response = await fetch('/api/inference', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({ image: imageData })
        });
        
        const data = await response.json();
        
        if (data.success) {
            showResult('inferenceResult', data.digito, data.confianza);
            showProbabilities('inferenceProbabilities', data.probabilidades);
        } else {
            alert('Error: ' + data.error);
        }
    } catch (error) {
        console.error('Error:', error);
        alert('Error al clasificar la imagen');
    }
});

// SEGMENTATION (Tiempo real)
const videoFeed = document.getElementById('videoFeed');
const videoPlaceholder = document.getElementById('videoPlaceholder');
const startCameraBtn = document.getElementById('startCameraBtn');
const stopCameraBtn = document.getElementById('stopCameraBtn');
const segmentationResult = document.getElementById('segmentationResult');
const detectionsList = document.getElementById('detectionsList');

let stream = null;
let videoElement = null;
let canvasElement = null;
let detectionInterval = null;

startCameraBtn.addEventListener('click', async () => {
    try {
        // Solicitar acceso a la cámara del CLIENTE
        stream = await navigator.mediaDevices.getUserMedia({ 
            video: { 
                width: { ideal: 640 },
                height: { ideal: 480 }
            } 
        });
        
        // Crear elemento de video si no existe
        if (!videoElement) {
            videoElement = document.createElement('video');
            videoElement.autoplay = true;
            videoElement.playsInline = true;
            videoElement.style.display = 'none';
        }
        
        // Crear canvas para capturar frames
        if (!canvasElement) {
            canvasElement = document.createElement('canvas');
            canvasElement.style.display = 'none';
        }
        
        videoElement.srcObject = stream;
        
        // Esperar a que el video esté listo
        await new Promise((resolve) => {
            videoElement.onloadedmetadata = () => {
                videoElement.play();
                resolve();
            };
        });
        
        // Configurar canvas al tamaño del video
        canvasElement.width = videoElement.videoWidth;
        canvasElement.height = videoElement.videoHeight;
        
        // Cambiar UI
        startCameraBtn.style.display = 'none';
        stopCameraBtn.style.display = 'inline-block';
        videoPlaceholder.style.display = 'none';
        videoFeed.style.display = 'block';
        
        // Iniciar detección
        detectionInterval = setInterval(captureAndDetect, 200); // 5 FPS
        
    } catch (error) {
        console.error('Error:', error);
        alert('Error al acceder a la cámara. Verifica los permisos.');
    }
});

stopCameraBtn.addEventListener('click', () => {
    stopCamera();
});

function stopCamera() {
    // Detener stream de video
    if (stream) {
        stream.getTracks().forEach(track => track.stop());
        stream = null;
    }
    
    // Detener detección
    if (detectionInterval) {
        clearInterval(detectionInterval);
        detectionInterval = null;
    }
    
    // Restaurar UI
    startCameraBtn.style.display = 'inline-block';
    stopCameraBtn.style.display = 'none';
    videoFeed.style.display = 'none';
    videoPlaceholder.style.display = 'flex';
    detectionsList.classList.remove('show');
    detectionsList.innerHTML = '';
}

async function captureAndDetect() {
    if (!videoElement || !canvasElement) return;
    
    try {
        // Capturar frame del video
        const ctx = canvasElement.getContext('2d');
        ctx.drawImage(videoElement, 0, 0, canvasElement.width, canvasElement.height);
        
        // Convertir a base64
        const imageData = canvasElement.toDataURL('image/jpeg', 0.8);
        
        // Enviar al backend para procesamiento
        const response = await fetch('/api/segmentation/process', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({ image: imageData })
        });
        
        const data = await response.json();
        
        if (data.success) {
            // Mostrar frame procesado con detecciones
            videoFeed.src = data.frame;
            
            if (data.detections && data.detections.length > 0) {
                showDetections(data.detections);
            } else {
                detectionsList.classList.remove('show');
                detectionsList.innerHTML = '';
            }
        }
    } catch (error) {
        // Silenciar errores de polling
        console.error('Error en detección:', error);
    }
}

function showDetections(detections) {
    detectionsList.innerHTML = '<h4>Dígitos Detectados:</h4>';
    
    detections.forEach((det, index) => {
        const item = document.createElement('div');
        item.className = 'detection-item';
        item.innerHTML = `
            <div class="detection-digit">${det.digito}</div>
            <div class="detection-info">
                <div><strong>Dígito ${index + 1}</strong></div>
                <div class="detection-confidence">Confianza: ${(det.confianza * 100).toFixed(2)}%</div>
            </div>
        `;
        detectionsList.appendChild(item);
    });
    
    detectionsList.classList.add('show');
}

// FUNCIONES AUXILIARES
function showResult(elementId, digito, confianza) {
    const resultBox = document.getElementById(elementId);
    resultBox.innerHTML = `
        <h3>Resultado:</h3>
        <div class="digit">${digito}</div>
        <div class="confidence">Confianza: ${(confianza * 100).toFixed(2)}%</div>
    `;
    resultBox.classList.add('show');
}

function showProbabilities(elementId, probabilities) {
    const probBox = document.getElementById(elementId);
    probBox.innerHTML = '<h4>Probabilidades por Dígito:</h4>';
    
    probabilities.forEach((prob, digit) => {
        const percentage = (prob * 100).toFixed(2);
        const bar = document.createElement('div');
        bar.className = 'prob-bar';
        bar.innerHTML = `
            <div class="prob-label">${digit}:</div>
            <div class="prob-container">
                <div class="prob-fill" style="width: ${percentage}%">
                    ${percentage}%
                </div>
            </div>
        `;
        probBox.appendChild(bar);
    });
    
    probBox.classList.add('show');
}
