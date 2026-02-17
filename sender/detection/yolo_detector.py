"""YOLO object detection."""

import cv2
import numpy as np
import logging
from detection.model_loader import ONNXModelLoader


class YOLODetector:
    """YOLO object detector."""
    
    def __init__(self, config):
        """Initialize YOLO detector."""
        self.logger = logging.getLogger(__name__)
        self.config = config
        
        # Load model
        self.model = ONNXModelLoader(
            config['model_path'],
            device=config.get('device', 'cpu')
        )
        
        self.conf_threshold = config.get('confidence_threshold', 0.5)
        self.nms_threshold = config.get('nms_threshold', 0.45)
        
        self.logger.info("YOLO detector initialized")
    
    def detect(self, frame):
        """Detect objects in frame."""
        
        # Preprocess
        img = cv2.resize(frame, (640, 640))
        img = img.astype(np.float32) / 255.0
        img = np.transpose(img, (2, 0, 1))
        img = np.expand_dims(img, 0)
        
        # Inference
        outputs = self.model.infer(img)
        
        # Parse outputs
        detections = self._parse_outputs(outputs[0], frame.shape)
        
        return detections
    
    def _parse_outputs(self, outputs, frame_shape):
        """Parse YOLO outputs."""
        detections = []
        
        # Simple parsing - would be more complex for real YOLO
        if outputs.ndim > 1 and outputs.shape[0] > 0:
            for detection in outputs[:, :5]:
                if detection[4] > self.conf_threshold:
                    detections.append(detection)
        
        return detections
