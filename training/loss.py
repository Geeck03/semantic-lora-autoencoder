"""Loss functions for autoencoder training."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ReconstructionLoss(nn.Module):
    """MSE reconstruction loss."""
    
    def __init__(self):
        super(ReconstructionLoss, self).__init__()
        self.mse = nn.MSELoss()
    
    def forward(self, x_recon, x_orig):
        return self.mse(x_recon, x_orig)


class PerceptualLoss(nn.Module):
    """Perceptual loss using pre-trained features."""
    
    def __init__(self, layer_name='layer3'):
        super(PerceptualLoss, self).__init__()
        # Would use VGG or ResNet features in practice
        self.layer_name = layer_name
    
    def forward(self, x_recon, x_orig):
        # Placeholder for perceptual loss
        return torch.tensor(0.0)


class CombinedLoss(nn.Module):
    """Combined reconstruction and perceptual loss."""
    
    def __init__(self, recon_weight=1.0, perceptual_weight=0.1):
        super(CombinedLoss, self).__init__()
        self.recon_loss = ReconstructionLoss()
        self.perceptual_loss = PerceptualLoss()
        self.recon_weight = recon_weight
        self.perceptual_weight = perceptual_weight
    
    def forward(self, x_recon, x_orig):
        recon = self.recon_loss(x_recon, x_orig)
        perceptual = self.perceptual_loss(x_recon, x_orig)
        return self.recon_weight * recon + self.perceptual_weight * perceptual
