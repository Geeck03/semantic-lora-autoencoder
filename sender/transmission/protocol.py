"""Communication protocol definitions."""

import struct


class Protocol:
    """Defines communication protocol."""
    
    # Message types
    MSG_DATA = 0x01
    MSG_ACK = 0x02
    MSG_HEARTBEAT = 0x03
    
    # Packet structure
    HEADER_SIZE = 7  # bytes
    SEQUENCE_ID_SIZE = 2
    PACKET_INDEX_SIZE = 2
    TOTAL_PACKETS_SIZE = 2
    HAS_OBJECTS_SIZE = 1
    
    @staticmethod
    def create_header(msg_type, sequence_id, packet_index, total_packets, has_objects=False):
        """Create packet header."""
        return struct.pack('<BHHB', msg_type, sequence_id, packet_index, total_packets)
    
    @staticmethod
    def parse_header(data):
        """Parse packet header."""
        if len(data) < 7:
            return None
        
        msg_type, sequence_id, packet_index, total_packets = struct.unpack('<BHHB', data[:7])
        
        return {
            'msg_type': msg_type,
            'sequence_id': sequence_id,
            'packet_index': packet_index,
            'total_packets': total_packets,
            'payload': data[7:]
        }
