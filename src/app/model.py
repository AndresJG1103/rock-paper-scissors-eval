import time
import numpy as np
from typing import Dict, Any, Optional
from ultralytics import YOLO

from .logger import get_logger
from .settings import get_settings
from .utils import ImageProcessor

logger = get_logger("model")
settings = get_settings()

class RockPaperScissorsDetector:
    """Detector for Rock-Paper-Scissors using YOLOv8"""
    
    def __init__(self):
        self.model = None
        self.model_path = settings.get_model_path()
        self.confidence_threshold = settings.model.confidence_threshold
        self.class_names = settings.dataset.class_names
        self.processor = ImageProcessor()

        logger.info(f"Initializing model: {self.model_path}")

    def load_model(self) -> bool:
        """Load YOLOv8 model"""
        try:
            logger.info(f"Loading model: {self.model_path}")
            
            # Loading model
            self.model = YOLO(self.model_path)
            
            # Warmup the model
            self._warmup()
            
            logger.info("Loaded model successfully")
            return True
            
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            return False
    
    def _warmup(self):
        """Warmup the model with a dummy image"""
        try:
            dummy_img = np.zeros((640, 640, 3), dtype=np.uint8)
            self.model(dummy_img, verbose=False)
            logger.debug("Warmup completed")
        except Exception as e:
            logger.warning(f"Error during warmup: {e}")
    
    def is_loaded(self) -> bool:
        """Check if the model is loaded"""
        return self.model is not None
    
    def predict(self, image: np.ndarray, request_id: Optional[str] = None) -> Dict[str, Any]:
        """
        Make a prediction on the image
        
        Args:
            image: Input image as numpy array
            request_id: Optional request identifier
            
        Returns:
            Dict with prediction results
        """
        start_time = time.time()
        
        try:
            if not self.is_loaded():
                raise RuntimeError("Model is not loaded")
            
            # Preprocess image
            processed_img = self.processor.preprocess_for_yolo(image)
            
            # Inference
            results = self.model(processed_img, verbose=False, conf=self.confidence_threshold)
            
            # Process results
            prediction = self._process_result(results[0], image.shape, processed_img.shape)
            
            # Log prediction time
            processing_time = time.time() - start_time
            logger.info(f"Prediction completed in {processing_time:.3f}s for request {request_id or 'N/A'}")
            
            return prediction
            
        except Exception as e:
            processing_time = time.time() - start_time
            logger.error(f"Error during prediction: {e}")
            
            return {
                "class": "unknown",
                "confidence": 0.0,
                "bbox": [],
                "error": str(e),
                "processing_time": processing_time
            }
    
    def _process_result(self, result, original_shape, processed_shape) -> Dict[str, Any]:
        """Process YOLOv8 results to extract best detection"""
        boxes = result.boxes
        
        if boxes is None or len(boxes) == 0:
            logger.warning(f"No boxes found, prediction scores: {result.probs}")
            return {
                "class": "unknown",
                "confidence": 0.0,
                "bbox": [],
                "detections": 0
            }
        
        # Find the best detection
        best_detection = None
        best_score = 0.0
        
        for box in boxes:
            confidence = float(box.conf[0])
            
            if confidence > best_score:
                best_score = confidence
                class_id = int(box.cls[0])
                
                # Get bbox and adjust to original image size
                bbox = box.xyxy[0].cpu().numpy().tolist()
                adjusted_bbox = self.processor.postprocess_bbox(bbox, original_shape, processed_shape)
                
                best_detection = {
                    "class": self.class_names[class_id] if class_id < len(self.class_names) else "unknown",
                    "confidence": confidence,
                    "bbox": adjusted_bbox,
                    "class_id": class_id
                }
        
        if best_detection:
            best_detection["detections"] = len(boxes)
            return best_detection
        
        logger.warning("No valid detections after processing")
        return {
            "class": "unknown", 
            "confidence": 0.0,
            "bbox": [],
            "detections": len(boxes)
        }

# Singleton detector instance
detector_instance = None

def get_detector() -> RockPaperScissorsDetector:
    """Get singleton detector instance"""
    global detector_instance
    if detector_instance is None:
        detector_instance = RockPaperScissorsDetector()
    return detector_instance