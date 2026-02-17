"""Camera capture module."""

import cv2
import logging
from typing import Optional


class CameraCapture:
    """Handles camera frame capture."""
    
    def __init__(self, config):
        """Initialize camera capture."""
        self.logger = logging.getLogger(__name__)
        self.config = config
        
        self.width = config.get('width', 640)
        self.height = config.get('height', 480)
        self.fps = config.get('fps', 30)
        self.device = config.get('device', 0)
        
        # Initialize camera
        self.cap = cv2.VideoCapture(self.device)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self.cap.set(cv2.CAP_PROP_FPS, self.fps)
        
        self.logger.info(f"Camera initialized: {self.width}x{self.height} @ {self.fps}fps")
    
    def capture(self) -> Optional[object]:
        """Capture a frame from the camera."""
        ret, frame = self.cap.read()
        if not ret:
            self.logger.warning("Failed to capture frame")
            return None
        return frame
    
    def release(self):
        """Release camera resources."""
        self.cap.release()
        self.logger.info("Camera released")
