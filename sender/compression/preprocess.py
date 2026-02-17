"""Preprocessing for compression."""

import cv2
import numpy as np


class Preprocessor:
    """Preprocesses frames before encoding."""
    
    def __init__(self, config):
        """Initialize preprocessor."""
        self.config = config
        
        self.target_height = config.get('resize_height', 224)
        self.target_width = config.get('resize_width', 224)
    
    def process(self, frame):
        """Preprocess frame."""
        
        # Resize
        resized = cv2.resize(frame, (self.target_width, self.target_height))
        
        # Normalize to [0, 1]
        normalized = resized.astype(np.float32) / 255.0
        
        # Convert BGR to RGB
        rgb = cv2.cvtColor(normalized, cv2.COLOR_BGR2RGB)
        
        # Add batch dimension
        tensor = np.expand_dims(rgb, 0)
        
        return tensor
