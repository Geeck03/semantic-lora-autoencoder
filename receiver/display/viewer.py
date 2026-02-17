"""Display viewer for received frames."""

import cv2
import logging
import time


class Viewer:
    """Displays received frames."""
    
    def __init__(self, config):
        """Initialize viewer."""
        self.logger = logging.getLogger(__name__)
        self.config = config
        
        self.enable_display = config.get('enable_display', True)
        self.framerate = config.get('framerate', 30)
        self.window_title = config.get('window_title', 'LoRA Video Stream')
        
        self.frame_time = 1.0 / self.framerate
        self.last_frame_time = 0
        
        if self.enable_display:
            cv2.namedWindow(self.window_title)
        
        self.logger.info(f"Viewer initialized: {self.framerate}fps")
    
    def show(self, frame):
        """Display frame."""
        
        if not self.enable_display:
            return
        
        try:
            # Control framerate
            current_time = time.time()
            elapsed = current_time - self.last_frame_time
            if elapsed < self.frame_time:
                time.sleep(self.frame_time - elapsed)
            
            self.last_frame_time = time.time()
            
            # Display
            cv2.imshow(self.window_title, frame)
            
            # Check for exit key
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                self.logger.info("Quit requested by user")
                return False
        
        except Exception as e:
            self.logger.error(f"Error displaying frame: {e}")
        
        return True
    
    def close(self):
        """Close viewer."""
        cv2.destroyAllWindows()
        self.logger.info("Viewer closed")
