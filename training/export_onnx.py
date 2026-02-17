"""Export trained models to ONNX format."""

import torch
import argparse
from pathlib import Path
from model import Autoencoder, Encoder, Decoder


def export_encoder_onnx(model_path, output_path, latent_dim=64):
    """Export encoder to ONNX."""
    
    encoder = Encoder(latent_dim=latent_dim)
    
    # Create dummy input
    dummy_input = torch.randn(1, 3, 224, 224)
    
    # Export
    torch.onnx.export(
        encoder,
        dummy_input,
        output_path,
        input_names=['image'],
        output_names=['latent'],
        opset_version=11,
        do_constant_folding=True
    )
    
    print(f"Encoder exported to {output_path}")


def export_decoder_onnx(model_path, output_path, latent_dim=64):
    """Export decoder to ONNX."""
    
    decoder = Decoder(latent_dim=latent_dim)
    
    # Create dummy input
    dummy_input = torch.randn(1, latent_dim)
    
    # Export
    torch.onnx.export(
        decoder,
        dummy_input,
        output_path,
        input_names=['latent'],
        output_names=['image'],
        opset_version=11,
        do_constant_folding=True
    )
    
    print(f"Decoder exported to {output_path}")


def main(model_path, encoder_output, decoder_output, latent_dim=64):
    """Export both encoder and decoder."""
    
    # Create output directories
    Path(encoder_output).parent.mkdir(parents=True, exist_ok=True)
    Path(decoder_output).parent.mkdir(parents=True, exist_ok=True)
    
    # Export models
    export_encoder_onnx(model_path, encoder_output, latent_dim)
    export_decoder_onnx(model_path, decoder_output, latent_dim)
    
    print("ONNX export complete!")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Export models to ONNX')
    parser.add_argument('--model', type=str, default='../models/autoencoder/autoencoder_weights.pth',
                       help='Path to saved model weights')
    parser.add_argument('--encoder_output', type=str, default='../models/autoencoder/encoder.onnx',
                       help='Output path for encoder ONNX')
    parser.add_argument('--decoder_output', type=str, default='../models/autoencoder/decoder.onnx',
                       help='Output path for decoder ONNX')
    parser.add_argument('--latent_dim', type=int, default=64,
                       help='Latent dimension')
    args = parser.parse_args()
    
    main(args.model, args.encoder_output, args.decoder_output, args.latent_dim)
