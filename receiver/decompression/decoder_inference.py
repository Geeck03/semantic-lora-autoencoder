"""Decoder inference for decompression."""

import numpy as np
import logging
from detection.model_loader import ONNXModelLoader
from decompression.postprocess import Postprocessor


class DecoderInference:
    """Runs decoder inference."""
    
    def __init__(self, config):
        """Initialize decoder."""
        self.logger = logging.getLogger(__name__)
        self.config = config
        
        # Load decoder model
        self.decoder = ONNXModelLoader(
            config['decoder_model'],
            device=config.get('device', 'cpu')
        )
        
        self.postprocessor = Postprocessor(config)
        self.dequantization_scale = config.get('dequantization_scale', 1.0)
        
        self.logger.info("Decoder inference initialized")
    
    def decode(self, quantized_data):
        """Decode latent representation to frame."""
        
        # Dequantize
        latent = self._dequantize(quantized_data)
        
        # Inference
        outputs = self.decoder.infer(latent.astype(np.float32))
        frame = outputs[0]
        
        # Postprocess
        processed = self.postprocessor.process(frame)
        
        return processed
    
    def _dequantize(self, quantized):
        """Dequantize latent representation."""
        
        # Simple dequantization - inverse of quantization in encoder
        latent = quantized.astype(np.float32) * self.dequantization_scale
        
        return latent
