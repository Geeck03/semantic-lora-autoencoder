"""Event logic based on detection results."""

import logging


class EventLogic:
    """Determines events based on detections."""
    
    def __init__(self, config=None):
        """Initialize event logic."""
        self.logger = logging.getLogger(__name__)
        self.config = config or {}
        
        self.detection_history = []
        self.history_size = self.config.get('history_size', 10)
    
    def process_detections(self, detections):
        """Process detection results."""
        
        self.detection_history.append(detections)
        if len(self.detection_history) > self.history_size:
            self.detection_history.pop(0)
        
        # Determine events
        has_objects = len(detections) > 0
        
        return {
            'has_objects': has_objects,
            'detection_count': len(detections),
            'history_length': len(self.detection_history)
        }
