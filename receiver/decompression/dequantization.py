"""Dequantization utilities."""

import numpy as np


class Dequantizer:
    """Handles dequantization of data."""
    
    @staticmethod
    def dequantize(quantized, min_val, max_val, bits=8):
        """Dequantize data."""
        levels = 2 ** bits
        
        # Convert to float
        quantized_float = quantized.astype(np.float32)
        
        # Normalize from quantized range to [0, 1]
        normalized = quantized_float / (levels - 1)
        
        # Denormalize to original range
        dequantized = normalized * (max_val - min_val) + min_val
        
        return dequantized
