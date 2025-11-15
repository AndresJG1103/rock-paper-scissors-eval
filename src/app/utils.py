import io
import uuid
from typing import Tuple
from fastapi import UploadFile, HTTPException
from PIL import Image
import numpy as np
import cv2

from .logger import get_logger
from .settings import get_settings

logger = get_logger("utils")
settings = get_settings()

def generate_request_id() -> str:
    """Create a unique request ID"""
    return str(uuid.uuid4())

def validate_image(file: UploadFile) -> None:
    """
    Validate image file
    
    Args:
        file: Uploaded image file
        
    Raises:
        HTTPException: If the file is not valid
    """
    # Validate content type
    if not file.content_type or not file.content_type.startswith('image/'):
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file type. Expected image, got: {file.content_type}"
        )
    
    # Validate file extension
    if file.filename:
        extension = file.filename.lower().split('.')[-1]
        if extension not in settings.api.allowed_formats:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file format: {extension}. Valid formats: {settings.api.allowed_formats}"
            )

    # Validate file size (this is approximate, the actual size is checked when reading)
    if hasattr(file, 'size') and file.size > settings.api.max_file_size:
        raise HTTPException(
            status_code=413,
            detail=f"File too large. Maximum: {settings.api.max_file_size // (1024*1024)}MB"
        )

async def process_image(file: UploadFile) -> np.ndarray:
    """
    Process uploaded image and convert to numpy format
    
    Args:
        file: Uploaded image file
        
    Returns:
        np.ndarray: Processed image in BGR format
        
    Raises:
        HTTPException: If there is an error processing the image
    """
    try:
        # Read file contents
        contents = await file.read()
        
        # Validate file size
        if len(contents) > settings.api.max_file_size:
            raise HTTPException(
                status_code=413,
                detail=f"File too large: {len(contents)} bytes. Maximum: {settings.api.max_file_size} bytes"
            )
        
        # Open image with PIL
        image = Image.open(io.BytesIO(contents))
        
        # Validate minimum dimensions
        if image.size[0] < 32 or image.size[1] < 32:
            raise HTTPException(
                status_code=400,
                detail="Image too small. Minimum 32x32 pixels"
            )
        
        # Convertir a RGB si es necesario
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        # Convert to numpy array
        img_array = np.array(image)

        # Convert image to BGR for OpenCV/YOLOv8 compatibility
        # img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)

        logger.debug(f"Image processed: {img_array.shape}, file: {file.filename}")

        return img_array
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error processing image {file.filename}: {e}")
        raise HTTPException(
            status_code=400,
            detail=f"Error processing image: {str(e)}"
        )

def resize_image_for_inference(image: np.ndarray, target_size: int = 640) -> np.ndarray:
    """
    Resize image for inference while maintaining aspect ratio
    
    Args:
        image: Input image as numpy array
        target_size: Target size (default: 640)
        
    Returns:
        np.ndarray: Resized image
    """
    try:
        h, w = image.shape[:2]
        
        # Calculate new dimensions while maintaining aspect ratio
        if h > w:
            new_h = target_size
            new_w = int(w * target_size / h)
        else:
            new_w = target_size
            new_h = int(h * target_size / w)
        
        # Resize image
        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        
        # Add padding to make it square if necessary
        if new_h != target_size or new_w != target_size:
            # Create square image with black padding
            square_img = np.zeros((target_size, target_size, 3), dtype=np.uint8)
            
            # Calculate offsets
            y_offset = (target_size - new_h) // 2
            x_offset = (target_size - new_w) // 2
            
            square_img[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized
            return square_img
        
        return resized
        
    except Exception as e:
        logger.error(f"Error resizing image: {e}")
        return image

class ImageProcessor:
    """ Image processing utilities for model inference """
    
    def __init__(self):
        self.target_size = settings.model.image_size
    
    def preprocess_for_yolo(self, image: np.ndarray) -> np.ndarray:
        """Preprocess image for YOLOv8 inference

        Args:
            image (np.ndarray): Input image

        Returns:
            np.ndarray: Processed image
        """
        
        # Resize image
        processed = resize_image_for_inference(image, self.target_size)
        
        # Convert to RGB
        processed = cv2.cvtColor(processed, cv2.COLOR_BGR2RGB)
        
        return processed
    
    def postprocess_bbox(self, bbox: list, original_shape: Tuple[int, int], processed_shape: Tuple[int, int]) -> list:
        """Adjust bounding box coordinates to original image size
        Args:
            bbox (list): Bounding box [x1, y1, x2, y2]
            original_shape (Tuple[int, int]): Original image shape (height, width)
            processed_shape (Tuple[int, int]): Processed image shape (height, width)
        Returns:
            list: Adjusted bounding box
        """
        if not bbox or len(bbox) != 4:
            return bbox
        
        orig_h, orig_w = original_shape[:2]
        proc_h, proc_w = processed_shape[:2]
        
        # Calcular escalas
        scale_x = orig_w / proc_w
        scale_y = orig_h / proc_h
        
        # Ajustar coordenadas
        x1, y1, x2, y2 = bbox
        
        adjusted_bbox = [
            x1 * scale_x,
            y1 * scale_y,
            x2 * scale_x,
            y2 * scale_y
        ]
        
        return adjusted_bbox