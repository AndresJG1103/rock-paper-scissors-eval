# Rock Paper Scissors - Evaluador con YOLOv8

Sistema de deteccion y evaluacion automatica de partidas de Piedra, Papel o Tijera utilizando YOLOv8 y FastAPI.

## Descripcion

API REST que permite jugar Piedra, Papel o Tijera mediante deteccion visual de gestos con las manos. El sistema detecta simultaneamente los gestos de dos jugadores en imagenes y determina automaticamente el ganador.

## Caracteristicas

- Deteccion de gestos (piedra, papel, tijera) con YOLOv8
- API REST con FastAPI
- Logica de juego automatica con validacion de confianza
- Sistema de logs configurable
- Soporte para entrenamiento de modelos personalizados
- Dockerizado con soporte CUDA

## Requisitos

- Python 3.8+
- CUDA 11.8 (opcional, para GPU)
- Docker (opcional)

## Instalacion

### Opcion 1: Instalacion local

```bash
# Instalar dependencias
pip install -r requirements.txt

# Configurar variables de entorno (opcional)
cp .env.example .env
```

### Opcion 2: Docker

```bash
# Construir imagen
docker build -t rock-paper-scissors .

# Ejecutar contenedor
docker run -p 8000:8000 rock-paper-scissors
```

## Estructura del Proyecto

```
rock-paper-scissors-eval/
├── src/
│   ├── app/              # Aplicacion FastAPI
│   │   ├── main.py       # Endpoints de la API
│   │   ├── model.py      # Detector YOLOv8
│   │   ├── game_logic.py # Logica del juego
│   │   ├── settings.py   # Configuracion
│   │   └── utils.py      # Utilidades
│   └── train/            # Scripts de entrenamiento
│       ├── train_yolo.py
│       └── download_dataset.py
├── data/                 # Datasets de entrenamiento
├── weights/              # Modelos entrenados
├── logs/                 # Logs de la aplicacion
├── scripts/              # Scripts para correr la app
└── requirements.txt
```

## Configuracion de Datos

**IMPORTANTE**: Coloque los datasets de entrenamiento dentro de la carpeta `data/`. La estructura esperada es:

```
data/
├── dataset_1/
│   ├── data.yaml
│   ├── train/
│   │   ├── images/
│   │   └── labels/
│   ├── valid/
│   │   ├── images/
│   │   └── labels/
│   └── test/
│       ├── images/
│       └── labels/
```

El archivo `data.yaml` debe especificar las rutas relativas a train, valid y test, asi como las clases del dataset.

## Entrenamiento del modelo
Para el funcionamiento de la API, debe existir el archivo `weights/best_model`. Por tanto, primero se debe entrenar el modelo de detección, utilizando el comando
```
python -m src.train.train_yolo --action train 
```
Para validación, se puede utilizar
```
python -m src.train.train_yolo --action validate 
```


## Uso

### Iniciar API

```bash
# Con uvicorn directamente
uvicorn src.app.main:app --host 0.0.0.0 --port 8000

# O con Python
python -m uvicorn src.app.main:app --host 0.0.0.0 --port 8000
```

### Endpoints

#### GET `/`
Verifica el estado de la API.

#### POST `/health`
Endpoint de salud del servicio.

#### POST `/play`
Juega una partida subiendo dos imagenes.

**Parametros:**
- `image_a`: Imagen del jugador A (multipart/form-data)
- `image_b`: Imagen del jugador B (multipart/form-data)

**Respuesta:**
```json
{
  "winner": "player_a",
  "reason": "Piedra aplasta Tijera",
  "gestures": {
    "player_a": "rock",
    "player_b": "scissors"
  },
  "confidences": {
    "player_a": 0.95,
    "player_b": 0.92
  },
  "game_valid": true
}
```

## Entrenamiento

Para entrenar un modelo personalizado:

```bash
# Asegurese de tener los datos en data/
python -m src.train.train_yolo
```

Configuracion de entrenamiento en `src/app/settings.py`:
- `training_epochs`: Numero de epocas (default: 100)
- `training_batch_size`: Tamano del batch (default: 16)
- `training_patience`: Early stopping (default: 10)
- `confidence_threshold`: Umbral de confianza para predicciones (default: 0.4)

## Configuracion

Variables de entorno principales:

```bash
# Modelo
MODEL_PATH=./weights/best_model.pt
MODEL_CONFIDENCE_THRESHOLD=0.4
MODEL_IMAGE_SIZE=640

# API
API_MAX_FILE_SIZE=10485760
API_MAX_PROCESSING_TIME=5.0

# Logs
LOG_LEVEL=INFO
LOG_FILE=./logs/app.log
```

## Logs

Los logs se guardan en `logs/app.log` y se rotan automaticamente. Niveles configurables: DEBUG, INFO, WARNING, ERROR.

## Modelos
Los modelos entrenados se guardan en `weights/rock_paper_scissors_vX/`. Y el mejor se guarda como `weights/best_model.pt`

## Dependencias

- ultralytics: Framework YOLO
- fastapi: Framework web
- uvicorn: Servidor ASGI
- pydantic: Validacion de datos
- python-multipart: Procesamiento de archivos

## Notas Tecnicas

- Soporta imagenes JPG, JPEG y PNG
- Tamano maximo de imagen: 10 MB
- Tiempo maximo de procesamiento: 5 segundos
- El modelo requiere detectar exactamente un gesto por imagen
- Umbral minimo de confianza configurable para validacion de partidas