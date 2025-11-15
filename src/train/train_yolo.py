import torch
from pathlib import Path
from ultralytics import YOLO
import yaml

from ..app.logger import get_logger
from ..app.settings import get_settings

logger = get_logger("training")
settings = get_settings()

class YOLOTrainer:
    """Class to handle YOLOv8 training for Rock Paper Scissors dataset"""
    
    def __init__(self):
        self.data_yaml = Path(settings.dataset.yaml_file)
        self.weights_dir = Path(settings.model.weights_dir)
        self.weights_dir.mkdir(exist_ok=True)
        self.data_root_dir = Path(settings.dataset.root_dir)
        
        # Training Configuration
        self.config = {
            'model': settings.model.base_model,
            'data': str(self.data_yaml),
            'epochs': settings.model.training_epochs,
            'batch': settings.model.training_batch_size,
            'imgsz': settings.model.image_size,
            'device': settings.model.training_device,
            'patience': settings.model.training_patience,
            'cache': settings.model.training_cache,
            'workers': settings.model.workers,
            'project': str(self.weights_dir),
            'optimizer': settings.model.optimizer,
            'lr0': settings.model.learning_rate,
            'momentum': settings.model.momentum,
            'name': 'rock_paper_scissors_v1',
            'save': True,
            'verbose': True,
            'seed': 100
        }
    
    def validate_dataset(self):
        """Validate that the dataset exists and is properly configured"""
        if not self.data_yaml.exists():
            raise FileNotFoundError(f"Dataset YAML not found: {self.data_yaml}")

        # Read dataset configuration
        with open(self.data_yaml, 'r') as f:
            logger.debug(f"Reading dataset configuration from {self.data_yaml}")
            data_config = yaml.safe_load(f)

        logger.debug(f"Dataset configuration: {data_config}")
        
        # Check if train and val directories exist
        data_path = Path(self.data_root_dir)
        for split in ['train', 'val']:
            split_path = data_path / data_config[split]
            if not split_path.exists():
                raise FileNotFoundError(f"Directory not found: {split_path}")
        
        logger.info("Dattaset validated successfully.")
        return data_config
    
    def check_gpu(self):
        """Check GPU availability"""
        if torch.cuda.is_available():
            gpu_count = torch.cuda.device_count()
            gpu_name = torch.cuda.get_device_name(0)
            logger.info(f"GPU available: {gpu_name} ({gpu_count} GPUs)")
            return 'cuda'
        else:
            logger.info("Using CPU for training")
            return 'cpu'
    
    def train(self):
        """Train YOLOv8 model"""
        try:
            logger.info("Training YOLOv8 model for Rock Paper Scissors")
            
            # Validar dataset
            self.validate_dataset()
            
            # Check device
            device = self.check_gpu()
            self.config['device'] = device
            
            logger.info(f"Training configuration:")
            for key, value in self.config.items():
                logger.info(f"   {key}: {value}")
            
            # Loading base model
            logger.info(f"Loading base model: {self.config['model']}")
            model = YOLO(self.config['model'])
            
            # Training
            logger.info("Starting training...")
            results = model.train(**self.config)
            
            # Save best model
            self.save_best_model(results)
            
            logger.info("Training completed successfully!")
            return results
            
        except Exception as e:
            logger.error(f"Error during training: {e}")
            logger.exception(e)
            raise
    
    def save_best_model(self, results):
        """Save the best model"""
        try:
            # Path to best model
            best_model_path = results.save_dir / 'weights' / 'best.pt'
            
            if best_model_path.exists():
                # Save to final location
                final_path = self.weights_dir / 'best_model.pt'
                import shutil
                shutil.copy2(best_model_path, final_path)

                logger.info(f"Best model saved to: {final_path}")
            else:
                raise FileNotFoundError(f"Best model not found at: {best_model_path}")      
                
        except Exception as e:
            logger.error(f"Error saving best model: {e}")
    
    def validate_model(self, model_path=None):
        """Validate the trained model on the test dataset"""
        try:
            if model_path is None:
                model_path = self.weights_dir / 'best_model.pt'
            
            if not Path(model_path).exists():
                logger.error(f"Model not found: {model_path}")
                raise FileNotFoundError(f"Model not found: {model_path}")
            
            logger.info(f"Validating model: {model_path}")
            
            # Load model
            model = YOLO(str(model_path))
            
            # Validate model on validation set
            metrics = model.val(data=str(self.data_yaml), split='val')
            
            # Log de métricas
            logger.info("Validation Metrics:")
            logger.info(f"mAP@0.5: {metrics.box.map50:.3f}")
            logger.info(f"mAP@0.5:0.95: {metrics.box.map:.3f}")
            logger.info(f"Precisión: {metrics.box.mp:.3f}")
            logger.info(f"Recall: {metrics.box.mr:.3f}")
            
            return metrics
            
        except Exception as e:
            logger.error(f"Error validating model: {e}")
            logger.exception(e)
            raise

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Training YOLOv8 para Rock Paper Scissors")
    parser.add_argument('--action', choices=['train', 'validate'], default='train',
                       help='Action (train/validate)')
    parser.add_argument('--model', type=str, help='Path to model for validation')
    
    args = parser.parse_args()
    
    trainer = YOLOTrainer()
    
    if args.action == 'train':
        results = trainer.train()
        trainer.validate_model()
    else:
        trainer.validate_model(args.model)

if __name__ == "__main__":
    main()