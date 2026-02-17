"""Main entry point for sender (Raspberry Pi #1)."""

import argparse
import yaml
import logging
from pathlib import Path
import sys

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.logger import setup_logger
from camera.capture import CameraCapture
from camera.motion_trigger import MotionTrigger
from detection.yolo_detector import YOLODetector
from compression.encoder_inference import EncoderInference
from transmission.lora_sender import LORASender


class SenderSystem:
    """Main sender system orchestrating all components."""
    
    def __init__(self, config_path):
        """Initialize sender system."""
        self.logger = setup_logger('sender', 'logs/sender.log')
        
        # Load configuration
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.logger.info("Initializing Sender System")
        
        # Initialize components
        self.camera = CameraCapture(self.config['camera'])
        self.motion_detector = MotionTrigger(self.config['motion'])
        self.yolo_detector = YOLODetector(self.config['detection'])
        self.encoder = EncoderInference(self.config['compression'])
        self.lora_sender = LORASender(self.config['transmission'])
        
        self.logger.info("All components initialized successfully")
    
    def run(self):
        """Main loop."""
        try:
            self.logger.info("Starting sender main loop")
            
            while True:
                # Capture frame
                frame = self.camera.capture()
                if frame is None:
                    continue
                
                # Check motion
                if not self.motion_detector.detect_motion(frame):
                    continue
                
                # Run YOLO detection
                detections = self.yolo_detector.detect(frame)
                has_objects = len(detections) > 0
                
                # Encode frame
                latent = self.encoder.encode(frame)
                
                # Send over LoRA
                self.lora_sender.send(latent, has_objects=has_objects)
        
        except KeyboardInterrupt:
            self.logger.info("Interrupted by user")
        except Exception as e:
            self.logger.error(f"Error in main loop: {e}")
        finally:
            self.cleanup()
    
    def cleanup(self):
        """Cleanup resources."""
        self.logger.info("Cleaning up resources")
        self.camera.release()
        self.lora_sender.close()


def main():
    """Parse arguments and start sender."""
    parser = argparse.ArgumentParser(description='Sender (Raspberry Pi #1)')
    parser.add_argument('--config', type=str, default='../config/sender_config.yaml',
                       help='Path to config file')
    args = parser.parse_args()
    
    sender = SenderSystem(args.config)
    sender.run()


if __name__ == '__main__':
    main()
