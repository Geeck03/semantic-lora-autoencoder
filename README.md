# Semantic LoRA Autoencoder

A multi-device system for real-time video compression and transmission using semantic autoencoders and LoRA wireless communication.

## Project Overview

This project implements a distributed system with two Raspberry Pi devices:
- **Sender (Pi #1)**: Captures video, detects objects with YOLOv5, compresses frames using an autoencoder
- **Receiver (Pi #2)**: Receives compressed data over LoRA, decompresses, and displays the reconstructed video

## Architecture

```
Camera → YOLO Detection → Autoencoder Compression → LoRA Transmission → Decompression → Display
```

## Directory Structure

- **training/**: Training code for the autoencoder (runs on laptop)
- **sender/**: Code for the sending Raspberry Pi
- **receiver/**: Code for the receiving Raspberry Pi
- **models/**: Pre-trained ONNX models
- **config/**: Configuration files for both devices
- **utils/**: Shared utility functions
- **tests/**: Test suites

## Requirements

See `requirements.txt` for dependencies.

## Setup and Usage

### Training the Autoencoder (Laptop)

```bash
python training/train_autoencoder.py --config config/training_config.yaml
python training/export_onnx.py
```

### Sender (Pi #1)

```bash
python sender/sender_main.py --config config/sender_config.yaml
```

### Receiver (Pi #2)

```bash
python receiver/receiver_main.py --config config/receiver_config.yaml
```

## Configuration

Configure both devices in:
- `config/sender_config.yaml`
- `config/receiver_config.yaml`

## Testing

```bash
pytest tests/
```
