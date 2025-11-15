import asyncio
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, UploadFile, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from .logger import get_logger
from .settings import get_settings
from .model import get_detector
from .game_logic import GameLogic
from .utils import validate_image, process_image, generate_request_id

logger = get_logger("api")
settings = get_settings()

# Game logic instance
game_logic = GameLogic()

@asynccontextmanager
async def lifespan(app: FastAPI):
    """ Handle startup and shutdown events """
    # Startup
    logger.info("Starting Rock Paper Scissors API...")
    
    # Load model in background
    detector = get_detector()
    await asyncio.get_event_loop().run_in_executor(None, detector.load_model)
    
    if detector.is_loaded():
        logger.info("API ready to receive requests")
    else:
        logger.error("Error loading model - API started without model")

    yield
    
    # Shutdown
    logger.info("Shutting down API")

# Crear app FastAPI
app = FastAPI(
    title="Rock Paper Scissors API",
    description="API para jugar Piedra, Papel o Tijera usando YOLOv8",
    version="1.0.0",
    lifespan=lifespan
)

@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "Rock Paper Scissors API",
        "version": "1.0.0",
        "status": "running",
        "endpoints": {
            "play": "/play",
            "predict": "/predict",
            "health": "/health"
        }
    }

@app.get("/health")
async def health_check():
    """Health check"""
    detector = get_detector()
    return {
        "status": "healthy",
        "model_loaded": detector.is_loaded(),
        "model_path": detector.model_path,
        "timestamp": time.time()
    }

@app.post("/play")
async def play_game(
    player_a: UploadFile = File(..., description="Image of player A"),
    player_b: UploadFile = File(..., description="Image of player B")
):
    """Play a game of Rock Paper Scissors

    Args:
        player_a (UploadFile, optional): Image of player A. Defaults to File(..., description="Image of player A").
        player_b (UploadFile, optional): Image of player B. Defaults to File(..., description="Image of player B").

    Raises:
        HTTPException: _if model is not loaded

    Returns:
        _type_: JSONResponse with game result
    """

    request_id = generate_request_id()
    start_time = time.time()
    
    try:
        # Validate images
        validate_image(player_a)
        validate_image(player_b)

        # Process images in parallel
        logger.info(f"Processing images for request {request_id}")
        
        images = await asyncio.gather(
            process_image(player_a),
            process_image(player_b)
        )
        
        image_a, image_b = images
        
        # Predict in parallel
        detector = get_detector()
        if not detector.is_loaded():
            raise HTTPException(status_code=503, detail="Model not available")

        logger.info(f"Making predictions for request {request_id}")

        predictions = await asyncio.gather(
            asyncio.get_event_loop().run_in_executor(None, detector.predict, image_a, request_id),
            asyncio.get_event_loop().run_in_executor(None, detector.predict, image_b, request_id)
        )
        
        pred_a, pred_b = predictions
        
        # Determine game result
        game_result = game_logic.determine_winner(pred_a, pred_b)
        
        # Build response
        response_data = {
            "player_a": {
                "prediction": pred_a.get("class"),
                "confidence": pred_a.get("confidence"),
                "bbox": pred_a.get("bbox", []),
                "detections": pred_a.get("detections", 0)
            },
            "player_b": {
                "prediction": pred_b.get("class"), 
                "confidence": pred_b.get("confidence"),
                "bbox": pred_b.get("bbox", []),
                "detections": pred_b.get("detections", 0)
            },
            "game_result": game_result
        }
        
        return response_data
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error processing request {request_id}: {e}")
        return JSONResponse(status_code=500, content={"error": str(e)})

@app.post("/predict")
async def predict_single(
    image: UploadFile = File(..., description="Image for prediction")
):
    """Predict the class of a single image

    Args:
        image (UploadFile, optional): Image for prediction. Defaults to File(..., description="Image for prediction").

    Raises:
        HTTPException: _if model is not loaded

    Returns:
        _type_: JSONResponse with prediction result
    """
    request_id = generate_request_id()
    
    try:
        # Validate and process image
        validate_image(image)
        processed_image = await process_image(image)
        
        # Predict
        detector = get_detector()
        if not detector.is_loaded():
            raise HTTPException(status_code=503, detail="Model not available")
        
        prediction = await asyncio.get_event_loop().run_in_executor(
            None, detector.predict, processed_image, request_id
        )
        
        response_data = {
            "prediction": prediction.get("class"),
            "confidence": prediction.get("confidence"),
            "bbox": prediction.get("bbox", []),
            "detections": prediction.get("detections", 0)
        }
        
        return response_data
        
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})

if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run(
        "main:app",
        host=settings.api.host,
        port=settings.api.port,
        reload=settings.api.reload,
        workers=settings.api.workers if not settings.api.reload else 1
    )