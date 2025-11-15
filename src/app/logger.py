from src.app.settings import settings
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

def get_logger(name):
    """
    Configure and return a logger instance based on LoggingSettings
    
    Args:
        name: Logger name
        
    Returns:
        logging.Logger: Configured logger instance
    """
    logger = logging.getLogger(name)
    
    # Avoid adding handlers multiple times
    if logger.handlers:
        return logger
    
    # Set log level from settings
    logger.setLevel(settings.logging.level)
    
    # Create logs directory if it doesn't exist
    log_file_path = Path(settings.logging.file)
    log_file_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Create formatter
    formatter = logging.Formatter(settings.logging.format)
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(settings.logging.level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # File handler with rotation
    file_handler = RotatingFileHandler(
        filename=settings.logging.file,
        maxBytes=settings.logging.max_file_size,
        backupCount=settings.logging.backup_count,
        encoding='utf-8'
    )
    file_handler.setLevel(settings.logging.level)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    
    # Prevent propagation to root logger
    logger.propagate = False
    
    return logger