"""Tests for transmission."""

import pytest
import numpy as np
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from sender.transmission.packetizer import Packetizer


class TestTransmission:
    """Test transmission functionality."""
    
    def test_packetizer_initialization(self):
        """Test packetizer initialization."""
        packetizer = Packetizer(packet_size=256)
        assert packetizer.packet_size == 256
    
    def test_packetizer_small_data(self):
        """Test packetizing small data."""
        packetizer = Packetizer(packet_size=256)
        data = np.random.randint(0, 256, 128, dtype=np.uint8)
        
        packets = packetizer.packetize(data)
        
        assert len(packets) == 1
    
    def test_packetizer_large_data(self):
        """Test packetizing large data."""
        packetizer = Packetizer(packet_size=256)
        data = np.random.randint(0, 256, 1000, dtype=np.uint8)
        
        packets = packetizer.packetize(data)
        
        assert len(packets) == 4  # 1000 / 256 = 3.9 -> 4 packets


if __name__ == '__main__':
    pytest.main([__file__])
