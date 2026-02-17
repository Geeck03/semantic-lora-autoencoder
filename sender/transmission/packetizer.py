"""Packet creation for transmission."""

import struct
import numpy as np


class Packetizer:
    """Creates packets for transmission."""
    
    def __init__(self, packet_size=256):
        """Initialize packetizer."""
        self.packet_size = packet_size
    
    def packetize(self, data, sequence_id=0, has_objects=False):
        """Break data into packets."""
        
        data_bytes = data.tobytes() if isinstance(data, np.ndarray) else data
        
        packets = []
        num_packets = (len(data_bytes) + self.packet_size - 1) // self.packet_size
        
        for i in range(num_packets):
            start = i * self.packet_size
            end = min(start + self.packet_size, len(data_bytes))
            payload = data_bytes[start:end]
            
            # Create packet header: sequence_id (4 bytes) + packet_index (2 bytes) + total_packets (2 bytes) + has_objects (1 byte)
            header = struct.pack('<HHB', sequence_id, i, num_packets, int(has_objects))
            
            packet = header + payload
            packets.append(packet)
        
        return packets
    
    def depacketize_single(self, packet):
        """Decode single packet."""
        
        header_size = 7  # 4 + 2 + 2 + 1 bytes
        
        header = struct.unpack('<HHB', packet[:header_size])
        sequence_id, packet_index, total_packets, has_objects = header[0], header[1], header[2], header[3]
        
        payload = packet[header_size:]
        
        return {
            'sequence_id': sequence_id,
            'packet_index': packet_index,
            'total_packets': total_packets,
            'has_objects': bool(has_objects),
            'payload': payload
        }
