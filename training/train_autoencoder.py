"""Training script for the autoencoder."""

import argparse
import torch
import torch.optim as optim
from pathlib import Path
import yaml
import logging

from model import Autoencoder
from loss import CombinedLoss
from dataset import create_dataloaders


def setup_logging(log_file='autoencoder_training.log'):
    """Setup logging."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)


def train_epoch(model, dataloader, optimizer, criterion, device):
    """Train for one epoch."""
    model.train()
    total_loss = 0.0
    
    for batch_idx, images in enumerate(dataloader):
        images = images.to(device)
        
        optimizer.zero_grad()
        recon, latent = model(images)
        loss = criterion(recon, images)
        
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
    
    return total_loss / len(dataloader)


def validate(model, dataloader, criterion, device):
    """Validate the model."""
    model.eval()
    total_loss = 0.0
    
    with torch.no_grad():
        for images in dataloader:
            images = images.to(device)
            recon, _ = model(images)
            loss = criterion(recon, images)
            total_loss += loss.item()
    
    return total_loss / len(dataloader)


def main(config_path):
    """Main training loop."""
    
    logger = setup_logging()
    
    # Load config
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    
    # Create model
    model = Autoencoder(latent_dim=config.get('latent_dim', 64))
    model.to(device)
    
    # Create dataloaders
    train_loader, val_loader = create_dataloaders(
        config['train_dir'],
        config.get('val_dir'),
        batch_size=config.get('batch_size', 32)
    )
    
    # Setup training
    optimizer = optim.Adam(model.parameters(), lr=config.get('learning_rate', 1e-3))
    criterion = CombinedLoss()
    
    num_epochs = config.get('num_epochs', 50)
    
    logger.info(f"Starting training for {num_epochs} epochs")
    
    for epoch in range(num_epochs):
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
        
        val_loss = 0.0
        if val_loader:
            val_loss = validate(model, val_loader, criterion, device)
            logger.info(f"Epoch {epoch+1}/{num_epochs} - Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}")
        else:
            logger.info(f"Epoch {epoch+1}/{num_epochs} - Train Loss: {train_loss:.6f}")
    
    # Save checkpoint
    checkpoint_path = config.get('checkpoint_path', '../models/autoencoder/autoencoder_weights.pth')
    Path(checkpoint_path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), checkpoint_path)
    logger.info(f"Model saved to {checkpoint_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train autoencoder')
    parser.add_argument('--config', type=str, default='training_config.yaml',
                       help='Path to config file')
    args = parser.parse_args()
    
    main(args.config)
