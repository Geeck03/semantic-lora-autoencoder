"""Motion detection trigger."""

import cv2
import numpy as np
import logging


class MotionTrigger:
    """Detects motion to trigger transmission."""
    
    def __init__(self, config):
        """Initialize motion trigger."""
        self.logger = logging.getLogger(__name__)
        self.config = config
        
        self.enable_trigger = config.get('enable_trigger', True)
        self.diff_threshold = config.get('diff_threshold', 10.0)
        self.interval_frames = config.get('interval_frames', 5)
        
        self.previous_frame = None
        self.frame_counter = 0
    
    def detect_motion(self, frame) -> bool:
        """Detect motion in the frame."""
        
        if not self.enable_trigger:
            # Always transmit if trigger disabled
            self.frame_counter += 1
            return self.frame_counter % self.interval_frames == 0
        
        # Convert to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        if self.previous_frame is None:
            self.previous_frame = gray
            return True
        
        # Compute difference
        diff = cv2.absdiff(self.previous_frame, gray)
        motion_pixels = np.sum(diff > self.diff_threshold)
        
        self.previous_frame = gray
        
        return motion_pixels > (gray.size * 0.01)  # 1% of pixels changed
