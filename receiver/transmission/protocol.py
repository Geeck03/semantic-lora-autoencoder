"""Communication protocol definitions (receiver side)."""

import struct


class Protocol:
    """Defines communication protocol."""
    
    # Message types
    MSG_DATA = 0x01
    MSG_ACK = 0x02
    MSG_HEARTBEAT = 0x03
    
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
