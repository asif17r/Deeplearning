#!/usr/bin/env python3
"""
Conditional Generative Adversarial Network Implementation
Generates images conditioned on class labels using deep convolutional architectures
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import torchvision.transforms as transforms
import torchvision.utils as vutils
import torchvision.datasets as dset
from torch.utils.data import DataLoader, Dataset
import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple, Dict, List, Optional
from dataclasses import dataclass
import logging
import os
from pathlib import Path
import time
from PIL import Image

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Set device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
logger.info(f"Using device: {device}")


@dataclass
class ConditionalGANConfig:
    """Configuration for Conditional GAN training"""
    image_size: int = 64
    num_channels: int = 3
    latent_dim: int = 100
    num_classes: int = 10
    generator_features: int = 64
    discriminator_features: int = 64
    batch_size: int = 64
    num_epochs: int = 100
    learning_rate: float = 0.0002
    beta1: float = 0.5
    label_embedding_dim: int = 100
    

class ConditionalBatchNorm2d(nn.Module):
    """Conditional Batch Normalization for class-conditional generation"""
    
    def __init__(self, num_features: int, num_classes: int, eps: float = 2e-5):
        super().__init__()
        self.num_features = num_features
        self.num_classes = num_classes
        self.eps = eps
        
        # Standard batch norm components
        self.bn = nn.BatchNorm2d(num_features, affine=False, eps=eps)
        
        # Class-conditional scaling and shifting
        self.embed_gamma = nn.Embedding(num_classes, num_features)
        self.embed_beta = nn.Embedding(num_classes, num_features)
        
        # Initialize parameters
        nn.init.ones_(self.embed_gamma.weight)
        nn.init.zeros_(self.embed_beta.weight)
    
    def forward(self, x: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        # Apply standard batch norm (without learnable affine parameters)
        normalized = self.bn(x)
        
        # Get class-conditional parameters
        gamma = self.embed_gamma(labels).unsqueeze(2).unsqueeze(3)
        beta = self.embed_beta(labels).unsqueeze(2).unsqueeze(3)
        
        # Apply conditional scaling and shifting
        return gamma * normalized + beta


class ConditionalGenerator(nn.Module):
    """Conditional Generator Network for CGAN"""
    
    def __init__(self, config: ConditionalGANConfig):
        super().__init__()
        self.config = config
        
        # Label embedding
        self.label_embedding = nn.Embedding(config.num_classes, config.label_embedding_dim)
        
        # Input dimension (latent + embedded label)
        input_dim = config.latent_dim + config.label_embedding_dim
        
        # Initial projection layer
        self.initial_size = 4
        self.projection = nn.Linear(input_dim, config.generator_features * 8 * self.initial_size * self.initial_size)
        
        # Transposed convolution layers
        self.conv_layers = nn.ModuleList([
            self._make_deconv_block(config.generator_features * 8, config.generator_features * 4, config.num_classes),
            self._make_deconv_block(config.generator_features * 4, config.generator_features * 2, config.num_classes),
            self._make_deconv_block(config.generator_features * 2, config.generator_features, config.num_classes),
        ])
        
        # Final layer
        self.final_layer = nn.Sequential(
            nn.ConvTranspose2d(config.generator_features, config.num_channels, 4, 2, 1),
            nn.Tanh()
        )
        
        # Initialize weights
        self.apply(self._init_weights)
    
    def _make_deconv_block(self, in_channels: int, out_channels: int, num_classes: int):
        """Create deconvolutional block with conditional batch norm"""
        return nn.ModuleList([
            nn.ConvTranspose2d(in_channels, out_channels, 4, 2, 1, bias=False),
            ConditionalBatchNorm2d(out_channels, num_classes),
            nn.ReLU(True)
        ])
    
    def _init_weights(self, module):
        """Initialize network weights"""
        if isinstance(module, (nn.ConvTranspose2d, nn.Conv2d)):
            nn.init.normal_(module.weight, 0.0, 0.02)
        elif isinstance(module, nn.BatchNorm2d):
            nn.init.normal_(module.weight, 1.0, 0.02)
            nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, 0.0, 0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
    
    def forward(self, noise: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        # Embed labels
        label_embed = self.label_embedding(labels)
        
        # Concatenate noise and label embeddings
        combined_input = torch.cat([noise, label_embed], dim=1)
        
        # Project to initial spatial size
        x = self.projection(combined_input)
        x = x.view(x.size(0), self.config.generator_features * 8, self.initial_size, self.initial_size)
        
        # Apply transposed convolution blocks
        for conv, bn, activation in self.conv_layers:
            x = conv(x)
            x = bn(x, labels)
            x = activation(x)
        
        # Final layer
        x = self.final_layer(x)
        
        return x


class ConditionalDiscriminator(nn.Module):
    """Conditional Discriminator Network for CGAN"""
    
    def __init__(self, config: ConditionalGANConfig):
        super().__init__()
        self.config = config
        
        # Label embedding (project to spatial dimensions)
        self.label_embedding = nn.Embedding(config.num_classes, config.image_size * config.image_size)
        
        # Convolution layers
        self.conv_layers = nn.Sequential(
            # Input: (channels + 1) x 64 x 64
            self._make_conv_block(config.num_channels + 1, config.discriminator_features, normalize=False),
            # State: discriminator_features x 32 x 32
            self._make_conv_block(config.discriminator_features, config.discriminator_features * 2),
            # State: (discriminator_features*2) x 16 x 16  
            self._make_conv_block(config.discriminator_features * 2, config.discriminator_features * 4),
            # State: (discriminator_features*4) x 8 x 8
            self._make_conv_block(config.discriminator_features * 4, config.discriminator_features * 8),
            # State: (discriminator_features*8) x 4 x 4
        )
        
        # Final classifier
        self.classifier = nn.Sequential(
            nn.Conv2d(config.discriminator_features * 8, 1, 4, 1, 0, bias=False),
            nn.Sigmoid()
        )
        
        # Initialize weights
        self.apply(self._init_weights)
    
    def _make_conv_block(self, in_channels: int, out_channels: int, normalize: bool = True):
        """Create convolutional block"""
        layers = [nn.Conv2d(in_channels, out_channels, 4, 2, 1, bias=False)]
        
        if normalize:
            layers.append(nn.BatchNorm2d(out_channels))
        
        layers.append(nn.LeakyReLU(0.2, inplace=True))
        
        return nn.Sequential(*layers)
    
    def _init_weights(self, module):
        """Initialize network weights"""
        if isinstance(module, nn.Conv2d):
            nn.init.normal_(module.weight, 0.0, 0.02)
        elif isinstance(module, nn.BatchNorm2d):
            nn.init.normal_(module.weight, 1.0, 0.02)
            nn.init.zeros_(module.bias)
    
    def forward(self, images: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        # Embed and reshape labels to match image dimensions
        label_embed = self.label_embedding(labels)
        label_embed = label_embed.view(labels.size(0), 1, self.config.image_size, self.config.image_size)
        
        # Concatenate image and label
        combined_input = torch.cat([images, label_embed], dim=1)
        
        # Apply convolution layers
        x = self.conv_layers(combined_input)
        
        # Final classification
        output = self.classifier(x)
        
        return output.view(-1, 1).squeeze(1)


class ConditionalGANTrainer:
    """Trainer for Conditional GAN"""
    
    def __init__(self, config: ConditionalGANConfig):
        self.config = config
        
        # Initialize networks
        self.generator = ConditionalGenerator(config).to(device)
        self.discriminator = ConditionalDiscriminator(config).to(device)
        
        # Loss function
        self.criterion = nn.BCELoss()
        
        # Optimizers
        self.optimizer_G = optim.Adam(
            self.generator.parameters(), 
            lr=config.learning_rate, 
            betas=(config.beta1, 0.999)
        )
        self.optimizer_D = optim.Adam(
            self.discriminator.parameters(), 
            lr=config.learning_rate, 
            betas=(config.beta1, 0.999)
        )
        
        # Fixed noise for visualization
        self.fixed_noise = torch.randn(config.num_classes * 8, config.latent_dim, device=device)
        self.fixed_labels = torch.arange(0, config.num_classes, device=device).repeat(8)
        
        # Training history
        self.losses_G = []
        self.losses_D = []
        
        logger.info(f"Generator parameters: {sum(p.numel() for p in self.generator.parameters())}")
        logger.info(f"Discriminator parameters: {sum(p.numel() for p in self.discriminator.parameters())}")
    
    def train_step(self, real_images: torch.Tensor, real_labels: torch.Tensor) -> Tuple[float, float]:
        """Single training step"""
        batch_size = real_images.size(0)
        
        # Labels for real and fake
        real_label = torch.ones(batch_size, device=device)
        fake_label = torch.zeros(batch_size, device=device)
        
        ############################
        # Train Discriminator
        ############################
        self.discriminator.zero_grad()
        
        # Train with real images
        real_output = self.discriminator(real_images, real_labels)
        loss_D_real = self.criterion(real_output, real_label)
        
        # Generate fake images
        noise = torch.randn(batch_size, self.config.latent_dim, device=device)
        fake_images = self.generator(noise, real_labels)
        
        # Train with fake images
        fake_output = self.discriminator(fake_images.detach(), real_labels)
        loss_D_fake = self.criterion(fake_output, fake_label)
        
        # Total discriminator loss
        loss_D = loss_D_real + loss_D_fake
        loss_D.backward()
        self.optimizer_D.step()
        
        ############################
        # Train Generator
        ############################
        self.generator.zero_grad()
        
        # Generate fake images and get discriminator output
        fake_output = self.discriminator(fake_images, real_labels)
        loss_G = self.criterion(fake_output, real_label)  # Generator wants to fool discriminator
        
        loss_G.backward()
        self.optimizer_G.step()
        
        return loss_D.item(), loss_G.item()
    
    def train(self, dataloader: DataLoader, num_epochs: int) -> None:
        """Complete training loop"""
        logger.info("Starting Conditional GAN training...")
        
        for epoch in range(num_epochs):
            epoch_losses_D = []
            epoch_losses_G = []
            
            for i, (images, labels) in enumerate(dataloader):
                images = images.to(device)
                labels = labels.to(device)
                
                loss_D, loss_G = self.train_step(images, labels)
                
                epoch_losses_D.append(loss_D)
                epoch_losses_G.append(loss_G)
                
                if i % 100 == 0:
                    logger.info(f'Epoch [{epoch+1}/{num_epochs}] Step [{i}/{len(dataloader)}] '
                              f'Loss_D: {loss_D:.4f} Loss_G: {loss_G:.4f}')
            
            # Store epoch losses
            avg_loss_D = np.mean(epoch_losses_D)
            avg_loss_G = np.mean(epoch_losses_G)
            self.losses_D.append(avg_loss_D)
            self.losses_G.append(avg_loss_G)
            
            logger.info(f'Epoch [{epoch+1}/{num_epochs}] completed - '
                       f'Avg Loss_D: {avg_loss_D:.4f} Avg Loss_G: {avg_loss_G:.4f}')
            
            # Generate samples every 10 epochs
            if (epoch + 1) % 10 == 0:
                self.generate_samples(epoch + 1)
        
        logger.info("Training completed!")
    
    def generate_samples(self, epoch: int, num_samples: int = 8) -> torch.Tensor:
        """Generate sample images"""
        self.generator.eval()
        with torch.no_grad():
            fake_images = self.generator(self.fixed_noise[:num_samples * self.config.num_classes], 
                                       self.fixed_labels[:num_samples * self.config.num_classes])
            
            # Rescale to [0, 1]
            fake_images = (fake_images + 1) / 2.0
            
            # Create grid
            grid = vutils.make_grid(fake_images, nrow=num_samples, padding=2, normalize=True)
            
            # Display
            plt.figure(figsize=(12, 12))
            plt.imshow(grid.cpu().permute(1, 2, 0))
            plt.title(f'Generated Images - Epoch {epoch}', fontsize=16)
            plt.axis('off')
            plt.show()
        
        self.generator.train()
        return fake_images
    
    def plot_losses(self) -> None:
        """Plot training losses"""
        plt.figure(figsize=(10, 5))
        plt.plot(self.losses_D, label='Discriminator Loss', color='red')
        plt.plot(self.losses_G, label='Generator Loss', color='blue')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('Conditional GAN Training Losses')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.show()
    
    def generate_class_samples(self, target_class: int, num_samples: int = 16) -> torch.Tensor:
        """Generate samples for a specific class"""
        self.generator.eval()
        with torch.no_grad():
            noise = torch.randn(num_samples, self.config.latent_dim, device=device)
            labels = torch.full((num_samples,), target_class, device=device)
            
            fake_images = self.generator(noise, labels)
            fake_images = (fake_images + 1) / 2.0
            
            grid = vutils.make_grid(fake_images, nrow=4, padding=2, normalize=True)
            
            plt.figure(figsize=(8, 8))
            plt.imshow(grid.cpu().permute(1, 2, 0))
            plt.title(f'Generated Images - Class {target_class}', fontsize=16)
            plt.axis('off')
            plt.show()
        
        self.generator.train()
        return fake_images


def create_cifar10_dataloader(config: ConditionalGANConfig) -> DataLoader:
    """Create CIFAR-10 dataloader"""
    transform = transforms.Compose([
        transforms.Resize(config.image_size),
        transforms.CenterCrop(config.image_size),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    
    dataset = dset.CIFAR10(
        root='./data', 
        train=True, 
        download=True, 
        transform=transform
    )
    
    dataloader = DataLoader(
        dataset, 
        batch_size=config.batch_size,
        shuffle=True, 
        num_workers=2,
        drop_last=True
    )
    
    return dataloader


def main():
    """Execute conditional GAN training"""
    print("=== Conditional Generative Adversarial Network ===\\n")
    
    # Configuration
    config = ConditionalGANConfig(
        image_size=64,
        num_channels=3,
        latent_dim=100,
        num_classes=10,
        generator_features=64,
        discriminator_features=64,
        batch_size=64,
        num_epochs=50,  # Reduced for demo
        learning_rate=0.0002,
        beta1=0.5,
        label_embedding_dim=100
    )
    
    # Create dataloader
    logger.info("Loading CIFAR-10 dataset...")
    dataloader = create_cifar10_dataloader(config)
    
    # Initialize trainer
    trainer = ConditionalGANTrainer(config)
    
    # Display some real images
    logger.info("Displaying sample real images...")
    real_batch = next(iter(dataloader))
    real_images, real_labels = real_batch
    
    plt.figure(figsize=(8, 8))
    plt.imshow(vutils.make_grid(real_images[:16], nrow=4, padding=2, normalize=True).permute(1, 2, 0))
    plt.title('Real CIFAR-10 Images', fontsize=16)
    plt.axis('off')
    plt.show()
    
    # Train the model
    trainer.train(dataloader, config.num_epochs)
    
    # Plot training losses
    trainer.plot_losses()
    
    # Generate samples for each class
    logger.info("Generating class-conditional samples...")
    class_names = ['plane', 'car', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']
    
    for class_idx in range(min(3, config.num_classes)):  # Show first 3 classes
        logger.info(f"Generating samples for class {class_idx} ({class_names[class_idx]})")
        trainer.generate_class_samples(class_idx, num_samples=16)
    
    # Final evaluation
    logger.info("Generating final mixed-class samples...")
    final_samples = trainer.generate_samples(config.num_epochs)
    
    print("\\n=== Key Features ===")
    print("1. Class-conditional image generation")
    print("2. Conditional batch normalization in generator")
    print("3. Label embedding for both networks")
    print("4. Adversarial training with class information")
    print("5. Progressive quality improvement during training")


if __name__ == "__main__":
    main()