"""LoRA transmission sender."""

import logging
import time
from transmission.packetizer import Packetizer


class LORASender:
    """Sends data over LoRA."""
    
    def __init__(self, config):
        """Initialize LoRA sender."""
        self.logger = logging.getLogger(__name__)
        self.config = config
        
        self.freq = config.get('lora_freq', 915.0)
        self.csma = config.get('lora_csma', True)
        self.packet_size = config.get('packet_size', 256)
        self.timeout = config.get('timeout', 5.0)
        
        self.packetizer = Packetizer(self.packet_size)
        self.sequence_id = 0
        
        self.logger.info(f"LoRA sender initialized: {self.freq}MHz, CSMA={self.csma}")
    
    def send(self, data, has_objects=False):
        """Send data over LoRA."""
        
        try:
            # Create packets
            packets = self.packetizer.packetize(data, self.sequence_id, has_objects)
            
            # Send packets
            for packet in packets:
                self._send_packet(packet)
            
            self.sequence_id += 1
            
            self.logger.debug(f"Sent {len(packets)} packets, sequence_id={self.sequence_id - 1}")
        
        except Exception as e:
            self.logger.error(f"Error sending data: {e}")
    
    def _send_packet(self, packet):
        """Send single packet over LoRA."""
        
        # In real implementation, would use RFM9x module
        # For now, just simulate
        time.sleep(0.01)  # Simulate transmission delay
    
    def close(self):
        """Close LoRA sender."""
        self.logger.info("LoRA sender closed")
