"""Quantization utilities."""

import numpy as np


class Quantizer:
    """Handles quantization of data."""
    
    @staticmethod
    def quantize(data, bits=8):
        """Quantize data to given bits."""
        levels = 2 ** bits
        
        data_min = data.min()
        data_max = data.max()
        
        if data_max > data_min:
            normalized = (data - data_min) / (data_max - data_min)
        else:
            normalized = data
        
        quantized = np.round(normalized * (levels - 1)).astype(np.uint8)
        
        return quantized, (data_min, data_max)
    
    @staticmethod
    def dequantize(quantized, min_val, max_val, bits=8):
        """Dequantize data."""
        levels = 2 ** bits
        
        normalized = quantized.astype(np.float32) / (levels - 1)
        dequantized = normalized * (max_val - min_val) + min_val
        
        return dequantized
