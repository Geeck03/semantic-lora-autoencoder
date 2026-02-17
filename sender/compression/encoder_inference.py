"""Encoder inference for compression."""

import numpy as np
import logging
from compression.preprocess import Preprocessor
from detection.model_loader import ONNXModelLoader


class EncoderInference:
    """Runs encoder inference."""
    
    def __init__(self, config):
        """Initialize encoder."""
        self.logger = logging.getLogger(__name__)
        self.config = config
        
        # Load encoder model
        self.encoder = ONNXModelLoader(
            config['encoder_model'],
            device=config.get('device', 'cpu')
        )
        
        self.preprocessor = Preprocessor(config)
        self.quantization_bits = config.get('quantization_bits', 8)
        
        self.logger.info("Encoder inference initialized")
    
    def encode(self, frame):
        """Encode frame to latent representation."""
        
        # Preprocess
        tensor = self.preprocessor.process(frame)
        
        # Inference
        outputs = self.encoder.infer(tensor.astype(np.float32))
        latent = outputs[0]
        
        # Quantize
        quantized = self._quantize(latent)
        
        return quantized
    
    def _quantize(self, latent):
        """Quantize latent representation."""
        
        # Min-max quantization
        latent_min = latent.min()
        latent_max = latent.max()
        
        # Normalize to [0, 1]
        if latent_max > latent_min:
            latent_norm = (latent - latent_min) / (latent_max - latent_min)
        else:
            latent_norm = latent
        
        # Quantize
        levels = 2 ** self.quantization_bits
        quantized = np.round(latent_norm * (levels - 1)).astype(np.uint8)
        
        return quantized
