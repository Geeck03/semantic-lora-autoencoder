"""Postprocessing for decompression."""

import cv2
import numpy as np


class Postprocessor:
    """Postprocesses decoded frames."""
    
    def __init__(self, config):
        """Initialize postprocessor."""
        self.config = config
        
        self.output_height = config.get('output_height', 480)
        self.output_width = config.get('output_width', 640)
    
    def process(self, frame):
        """Postprocess decoded frame."""
        
        # Ensure proper shape
        if frame.ndim == 4:
            frame = frame[0]  # Remove batch dimension
        
        if frame.ndim == 2:
            # Grayscale - convert to RGB
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2RGB)
        elif frame.shape[0] == 3:
            # CHW format - convert to HWC
            frame = np.transpose(frame, (1, 2, 0))
        
        # Denormalize from [0, 1] to [0, 255]
        if frame.max() <= 1.0:
            frame = (frame * 255).astype(np.uint8)
        else:
            frame = frame.astype(np.uint8)
        
        # Convert RGB to BGR for OpenCV
        if frame.shape[2] == 3:
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        
        # Resize to output dimensions
        frame = cv2.resize(frame, (self.output_width, self.output_height))
        
        return frame
