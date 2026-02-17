"""Model loader for ONNX models."""

import onnxruntime as ort
import logging
from pathlib import Path


class ONNXModelLoader:
    """Loads and manages ONNX models."""
    
    def __init__(self, model_path, device='cpu'):
        """Initialize ONNX model loader."""
        self.logger = logging.getLogger(__name__)
        self.model_path = model_path
        self.device = device
        
        # Setup execution provider
        providers = ['CPUExecutionProvider']
        if device == 'gpu':
            providers.insert(0, 'CUDAExecutionProvider')
        
        # Load session
        self.session = ort.InferenceSession(model_path, providers=providers)
        
        # Get input/output info
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        
        self.logger.info(f"ONNX model loaded: {Path(model_path).name}")
    
    def infer(self, input_data):
        """Run inference."""
        return self.session.run([self.output_name], {self.input_name: input_data})
