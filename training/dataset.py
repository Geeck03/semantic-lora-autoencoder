"""Dataset loading and preprocessing for autoencoder training."""

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from pathlib import Path
from PIL import Image


class AutoencoderDataset(Dataset):
    """Dataset for autoencoder training."""
    
    def __init__(self, image_dir, img_size=224, transform=None):
        """
        Args:
            image_dir: Directory containing training images
            img_size: Target image size
            transform: Optional transforms to apply
        """
        self.image_dir = Path(image_dir)
        self.img_size = img_size
        self.image_paths = list(self.image_dir.glob("*.jpg")) + list(self.image_dir.glob("*.png"))
        
        if transform is None:
            self.transform = transforms.Compose([
                transforms.Resize((img_size, img_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                   std=[0.229, 0.224, 0.225])
            ])
        else:
            self.transform = transform
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert("RGB")
        
        if self.transform:
            image = self.transform(image)
        
        return image


def create_dataloaders(train_dir, val_dir=None, batch_size=32, num_workers=4):
    """Create training and validation dataloaders."""
    
    train_dataset = AutoencoderDataset(train_dir)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, 
                             shuffle=True, num_workers=num_workers)
    
    val_loader = None
    if val_dir:
        val_dataset = AutoencoderDataset(val_dir)
        val_loader = DataLoader(val_dataset, batch_size=batch_size,
                               shuffle=False, num_workers=num_workers)
    
    return train_loader, val_loader
