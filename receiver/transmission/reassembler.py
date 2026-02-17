"""Packet reassembler."""

import logging
import time


class Reassembler:
    """Reassembles packets into complete data."""
    
    def __init__(self, config):
        """Initialize reassembler."""
        self.logger = logging.getLogger(__name__)
        self.config = config
        
        self.timeout = config.get('reassembly_timeout', 30.0)
        self.packets = {}
        self.last_packet_time = {}
    
    def add_packet(self, packet_info):
        """Add packet to reassembler."""
        
        sequence_id = packet_info['sequence_id']
        packet_index = packet_info['packet_index']
        total_packets = packet_info['total_packets']
        payload = packet_info['payload']
        
        # Initialize sequence if needed
        if sequence_id not in self.packets:
            self.packets[sequence_id] = {}
            self.last_packet_time[sequence_id] = time.time()
        
        # Add packet
        self.packets[sequence_id][packet_index] = payload
        self.last_packet_time[sequence_id] = time.time()
        
        # Check if complete
        if len(self.packets[sequence_id]) == total_packets:
            # Reassemble
            complete_data = b''.join(
                self.packets[sequence_id][i] 
                for i in range(total_packets)
            )
            
            # Cleanup
            del self.packets[sequence_id]
            del self.last_packet_time[sequence_id]
            
            return complete_data
        
        return None
    
    def cleanup_expired(self):
        """Remove expired sequences."""
        
        current_time = time.time()
        expired = [
            seq_id for seq_id, last_time in self.last_packet_time.items()
            if current_time - last_time > self.timeout
        ]
        
        for seq_id in expired:
            del self.packets[seq_id]
            del self.last_packet_time[seq_id]
            self.logger.warning(f"Sequence {seq_id} timed out")
