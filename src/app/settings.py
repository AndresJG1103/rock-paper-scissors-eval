import os
from pathlib import Path
from typing import List, Optional, Dict
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict
from functools import lru_cache

class ModelSettings(BaseSettings):
    """YOLOv8 model configuration"""
    model_config = SettingsConfigDict(
        env_prefix="MODEL_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )

    # Model paths
    weights_dir: str = Field(default="./weights")
    model_path: str = Field(default="./weights/best_model.pt")
    backup_model_path: str = Field(default="./weights/yolov8n.pt")

    # Inference parameters
    confidence_threshold: float = Field(default=0.4, ge=0.0, le=1.0)
    image_size: int = Field(default=640, ge=320)
    
    # Training parameters
    training_epochs: int = Field(default=100, ge=1)
    training_batch_size: int = Field(default=16, ge=1)
    training_patience: int = Field(default=10, ge=1)
    training_device: str = Field(default="auto")
    training_cache: bool = Field(default=True)
    workers: int = Field(default=4, ge=1)
    base_model: str = Field(default="yolov8n.pt")
    learning_rate: float = Field(default=0.001429, ge=1e-6)
    momentum: float = Field(default=0.9, ge=0.0, le=1.0)
    optimizer: str = Field(default="AdamW")

class APISettings(BaseSettings):
    """ FastAPI configuration settings """
    model_config = SettingsConfigDict(
        env_prefix="API_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )
    
    # Max request settings
    max_file_size: int = Field(default=10485760, ge=1024)  # 10MB
    max_processing_time: float = Field(default=5.0, ge=0.1)
    rate_limit: int = Field(default=60, ge=1)
    
    # Allow file formats
    allowed_formats: List[str] = Field(default=["jpg", "jpeg", "png", "bmp", "tiff"])

class DatasetSettings(BaseSettings):
    """Dataset configuration"""
    model_config = SettingsConfigDict(
        env_prefix="DATA_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )

    # Dataset paths
    root_dir: str = Field(default="./data")
    train_dir: str = Field(default="./data/train")
    val_dir: str = Field(default="./data/val")
    test_dir: str = Field(default="./data/test")
    yaml_file: str = Field(default="./data/data.yaml")
    
    # Classes
    class_names: List[str] = Field(default=["rock", "paper", "scissors"])
    num_classes: int = Field(default=3)

class GameSettings(BaseSettings):
    """Game configuration settings for Rock Paper Scissors"""
    model_config = SettingsConfigDict(
        env_prefix="GAME_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )

    # Game rules
    rules: Dict[str, str] = Field(default={
        "rock": "scissors",
        "paper": "rock",
        "scissors": "paper"
    })

    # Confidence settings
    min_confidence: float = Field(default=0.3, ge=0.0, le=1.0)
    tie_threshold: float = Field(default=0.05, ge=0.0, le=0.5)

class LoggingSettings(BaseSettings):
    """Logger configuration settings"""
    model_config = SettingsConfigDict(
        env_prefix="LOG_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )
    
    level: str = Field(default="INFO")
    file: str = Field(default="./logs/app.log")
    format: str = Field(default="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    max_file_size: int = Field(default=10485760)  # 10MB
    backup_count: int = Field(default=5)


class TestingSettings(BaseSettings):
    """Testing configuration settings"""
    model_config = SettingsConfigDict(
        env_prefix="TEST_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )
    
    test_data_dir: str = Field(default="./tests/data")
    max_latency: float = Field(default=0.5, ge=0.1)  # 500ms
    min_accuracy: float = Field(default=0.85, ge=0.0, le=1.0)
    min_coverage: int = Field(default=80, ge=0, le=100)

class Settings(BaseSettings):
    """Main application settings"""
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore"
    )
    
    # Project information
    project_name: str = Field(default="rock-paper-scissors-eval")
    project_version: str = Field(default="1.0.0")
    environment: str = Field(default="development")
    debug: bool = Field(default=True)

    # Sub-configurations
    model: ModelSettings = Field(default_factory=ModelSettings)
    api: APISettings = Field(default_factory=APISettings)
    dataset: DatasetSettings = Field(default_factory=DatasetSettings)
    game: GameSettings = Field(default_factory=GameSettings)
    logging: LoggingSettings = Field(default_factory=LoggingSettings)
    testing: TestingSettings = Field(default_factory=TestingSettings)
    
    def get_model_path(self) -> str:
        """Get model path, with fallback to backup"""
        model_path = Path(self.model.model_path)
        if model_path.exists():
            return str(model_path)
        
        return "yolov8n.pt"

@lru_cache()
def get_settings() -> Settings:
    """
    Get singleton configuration instance
    Uses LRU cache to avoid reloading configuration multiple times
    """
    return Settings()

# Global configuration instance
settings = get_settings()

# Function to reload configuration (useful for testing)
def reload_settings():
    """Reload configuration (clears the cache)"""
    get_settings.cache_clear()
    return get_settings()