#!/usr/bin/env python3
"""
Crowd Density Estimation System
Implements MCNN and U-Net architectures for crowd counting and density map generation
"""

import tensorflow as tf
from tensorflow.keras import layers, Model, optimizers, losses, metrics
from tensorflow.keras.applications import VGG16
import numpy as np
import matplotlib.pyplot as plt
import cv2
from typing import Tuple, List, Dict, Optional, Union
from dataclasses import dataclass
import logging
from pathlib import Path
import os

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


@dataclass
class CrowdCountingConfig:
    """Configuration for crowd counting models"""
    input_height: int = 384
    input_width: int = 512
    batch_size: int = 4
    epochs: int = 50
    learning_rate: float = 1e-4
    density_map_downsample: int = 4


class DensityMapGenerator:
    """Generates density maps from crowd annotations"""
    
    @staticmethod
    def generate_gaussian_kernel(sigma: float, kernel_size: int = 15) -> np.ndarray:
        """Generate 2D Gaussian kernel for density map"""
        ax = np.arange(-kernel_size // 2 + 1., kernel_size // 2 + 1.)
        xx, yy = np.meshgrid(ax, ax)
        kernel = np.exp(-(xx**2 + yy**2) / (2 * sigma**2))
        return kernel / kernel.sum()
    
    @staticmethod
    def create_density_map(image_shape: Tuple[int, int], 
                          head_positions: List[Tuple[int, int]],
                          sigma: float = 4.0) -> np.ndarray:
        """Create density map from head positions"""
        height, width = image_shape[:2]
        density_map = np.zeros((height, width), dtype=np.float32)
        
        kernel = DensityMapGenerator.generate_gaussian_kernel(sigma)
        kernel_size = kernel.shape[0]
        
        for x, y in head_positions:
            # Ensure coordinates are within bounds
            x, y = int(x), int(y)
            if 0 <= x < width and 0 <= y < height:
                
                # Calculate kernel boundaries
                y_min = max(0, y - kernel_size // 2)
                y_max = min(height, y + kernel_size // 2 + 1)
                x_min = max(0, x - kernel_size // 2)
                x_max = min(width, x + kernel_size // 2 + 1)
                
                # Kernel indices
                ky_min = max(0, -(y - kernel_size // 2))
                ky_max = ky_min + (y_max - y_min)
                kx_min = max(0, -(x - kernel_size // 2))
                kx_max = kx_min + (x_max - x_min)
                
                # Add kernel to density map
                density_map[y_min:y_max, x_min:x_max] += kernel[ky_min:ky_max, kx_min:kx_max]
        
        return density_map


class MCNNArchitecture:
    """Multi-Column Neural Network for crowd counting"""
    
    @staticmethod
    def create_column(input_layer: layers.Layer, filters: List[int], 
                     kernel_sizes: List[int], name_prefix: str) -> layers.Layer:
        """Create a single column of MCNN"""
        x = input_layer
        
        for i, (f, k) in enumerate(zip(filters, kernel_sizes)):
            x = layers.Conv2D(
                f, kernel_size=k, padding='same',
                activation='relu', name=f'{name_prefix}_conv{i+1}'
            )(x)
            
            if i < 2:  # Add max pooling to first two layers
                x = layers.MaxPooling2D(2, name=f'{name_prefix}_pool{i+1}')(x)
        
        return x
    
    @staticmethod
    def build_mcnn(input_shape: Tuple[int, int, int]) -> Model:
        """Build complete MCNN architecture"""
        inputs = layers.Input(shape=input_shape)
        
        # Column 1: Large receptive field
        column1 = MCNNArchitecture.create_column(
            inputs, 
            filters=[16, 32, 16], 
            kernel_sizes=[9, 7, 7],
            name_prefix='col1'
        )
        
        # Column 2: Medium receptive field  
        column2 = MCNNArchitecture.create_column(
            inputs,
            filters=[20, 40, 20],
            kernel_sizes=[7, 5, 5], 
            name_prefix='col2'
        )
        
        # Column 3: Small receptive field
        column3 = MCNNArchitecture.create_column(
            inputs,
            filters=[24, 48, 24],
            kernel_sizes=[5, 3, 3],
            name_prefix='col3'
        )
        
        # Merge columns
        merged = layers.Concatenate(name='column_merge')([column1, column2, column3])
        
        # Final convolution to produce density map
        output = layers.Conv2D(1, 1, activation='linear', name='density_output')(merged)
        
        model = Model(inputs=inputs, outputs=output, name='MCNN')
        return model


class UNetArchitecture:
    """U-Net architecture adapted for crowd counting"""
    
    @staticmethod
    def conv_block(inputs: layers.Layer, filters: int, name_prefix: str) -> layers.Layer:
        """Convolutional block for U-Net"""
        x = layers.Conv2D(filters, 3, padding='same', name=f'{name_prefix}_conv1')(inputs)
        x = layers.BatchNormalization(name=f'{name_prefix}_bn1')(x)
        x = layers.ReLU(name=f'{name_prefix}_relu1')(x)
        
        x = layers.Conv2D(filters, 3, padding='same', name=f'{name_prefix}_conv2')(x)
        x = layers.BatchNormalization(name=f'{name_prefix}_bn2')(x)
        x = layers.ReLU(name=f'{name_prefix}_relu2')(x)
        
        return x
    
    @staticmethod
    def build_unet(input_shape: Tuple[int, int, int]) -> Model:
        """Build U-Net for crowd counting"""
        inputs = layers.Input(shape=input_shape)
        
        # Encoder
        e1 = UNetArchitecture.conv_block(inputs, 64, 'enc1')
        p1 = layers.MaxPooling2D(2, name='pool1')(e1)
        
        e2 = UNetArchitecture.conv_block(p1, 128, 'enc2')
        p2 = layers.MaxPooling2D(2, name='pool2')(e2)
        
        e3 = UNetArchitecture.conv_block(p2, 256, 'enc3')
        p3 = layers.MaxPooling2D(2, name='pool3')(e3)
        
        e4 = UNetArchitecture.conv_block(p3, 512, 'enc4')
        p4 = layers.MaxPooling2D(2, name='pool4')(e4)
        
        # Bottleneck
        bottleneck = UNetArchitecture.conv_block(p4, 1024, 'bottleneck')
        
        # Decoder
        u4 = layers.UpSampling2D(2, name='up4')(bottleneck)
        u4 = layers.Concatenate(name='concat4')([u4, e4])
        d4 = UNetArchitecture.conv_block(u4, 512, 'dec4')
        
        u3 = layers.UpSampling2D(2, name='up3')(d4)
        u3 = layers.Concatenate(name='concat3')([u3, e3])
        d3 = UNetArchitecture.conv_block(u3, 256, 'dec3')
        
        u2 = layers.UpSampling2D(2, name='up2')(d3)
        u2 = layers.Concatenate(name='concat2')([u2, e2])
        d2 = UNetArchitecture.conv_block(u2, 128, 'dec2')
        
        u1 = layers.UpSampling2D(2, name='up1')(d2)
        u1 = layers.Concatenate(name='concat1')([u1, e1])
        d1 = UNetArchitecture.conv_block(u1, 64, 'dec1')
        
        # Output layer
        output = layers.Conv2D(1, 1, activation='linear', name='density_output')(d1)
        
        model = Model(inputs=inputs, outputs=output, name='UNet_CrowdCount')
        return model


class SyntheticDataGenerator:
    """Generates synthetic crowd data for demonstration"""
    
    @staticmethod
    def create_synthetic_crowd_image(height: int, width: int, 
                                   num_people: int) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
        """Create synthetic crowd image with random people positions"""
        # Create base image
        image = np.random.randint(50, 200, (height, width, 3), dtype=np.uint8)
        
        # Add some texture
        noise = np.random.normal(0, 20, (height, width, 3))
        image = np.clip(image + noise, 0, 255).astype(np.uint8)
        
        # Generate random head positions
        head_positions = []
        for _ in range(num_people):
            x = np.random.randint(20, width - 20)
            y = np.random.randint(20, height - 20)
            head_positions.append((x, y))
            
            # Draw simple head representation
            cv2.circle(image, (x, y), 5, (255, 255, 255), -1)
            cv2.circle(image, (x, y), 3, (0, 0, 0), -1)
        
        return image, head_positions
    
    @staticmethod
    def generate_dataset(num_samples: int, image_shape: Tuple[int, int],
                        min_people: int = 10, max_people: int = 50) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Generate complete synthetic dataset"""
        height, width = image_shape
        images = []
        density_maps = []
        counts = []
        
        for i in range(num_samples):
            num_people = np.random.randint(min_people, max_people + 1)
            
            # Create image and positions
            image, head_positions = SyntheticDataGenerator.create_synthetic_crowd_image(
                height, width, num_people
            )
            
            # Create density map
            density_map = DensityMapGenerator.create_density_map(
                (height, width), head_positions
            )
            
            images.append(image)
            density_maps.append(density_map)
            counts.append(num_people)
        
        images = np.array(images, dtype=np.float32) / 255.0
        density_maps = np.expand_dims(np.array(density_maps), -1)
        counts = np.array(counts)
        
        logger.info(f"Generated {num_samples} synthetic crowd images")
        return images, density_maps, counts


class CrowdCountingTrainer:
    """Trainer for crowd counting models"""
    
    def __init__(self, config: CrowdCountingConfig):
        self.config = config
        self.training_history = {}
    
    def euclidean_loss(self, y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
        """Euclidean loss for density map prediction"""
        return tf.reduce_mean(tf.square(y_true - y_pred))
    
    def count_accuracy(self, y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
        """Accuracy based on predicted vs actual count"""
        true_count = tf.reduce_sum(y_true, axis=[1, 2, 3])
        pred_count = tf.reduce_sum(y_pred, axis=[1, 2, 3])
        return tf.reduce_mean(tf.abs(true_count - pred_count))
    
    def train_model(self, model: Model, x_train: np.ndarray, y_train: np.ndarray,
                   x_val: np.ndarray, y_val: np.ndarray) -> Dict:
        """Train crowd counting model"""
        
        # Compile model
        model.compile(
            optimizer=optimizers.Adam(learning_rate=self.config.learning_rate),
            loss=self.euclidean_loss,
            metrics=[self.count_accuracy]
        )
        
        # Callbacks
        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor='val_loss', patience=10, restore_best_weights=True
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss', patience=5, factor=0.5, min_lr=1e-7
            )
        ]
        
        # Train model
        logger.info(f"Training {model.name} model...")
        history = model.fit(
            x_train, y_train,
            validation_data=(x_val, y_val),
            epochs=self.config.epochs,
            batch_size=self.config.batch_size,
            callbacks=callbacks,
            verbose=1
        )
        
        self.training_history[model.name] = history
        return history


class ResultsVisualizer:
    """Visualizes crowd counting results"""
    
    @staticmethod
    def visualize_predictions(images: np.ndarray, true_densities: np.ndarray,
                            pred_densities: np.ndarray, num_samples: int = 4):
        """Visualize predictions alongside ground truth"""
        
        fig, axes = plt.subplots(3, num_samples, figsize=(16, 12))
        
        for i in range(num_samples):
            # Original image
            axes[0, i].imshow(images[i])
            axes[0, i].set_title(f'Original Image {i+1}')
            axes[0, i].axis('off')
            
            # True density map
            true_count = np.sum(true_densities[i])
            axes[1, i].imshow(true_densities[i, :, :, 0], cmap='hot')
            axes[1, i].set_title(f'True Density (Count: {true_count:.1f})')
            axes[1, i].axis('off')
            
            # Predicted density map
            pred_count = np.sum(pred_densities[i])
            axes[2, i].imshow(pred_densities[i, :, :, 0], cmap='hot')
            axes[2, i].set_title(f'Predicted Density (Count: {pred_count:.1f})')
            axes[2, i].axis('off')
        
        plt.tight_layout()
        plt.show()
    
    @staticmethod
    def plot_training_comparison(histories: Dict[str, any]):
        """Plot training histories for model comparison"""
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        colors = ['blue', 'red', 'green', 'orange']
        
        for i, (name, history) in enumerate(histories.items()):
            color = colors[i % len(colors)]
            
            # Training loss
            epochs = range(1, len(history.history['loss']) + 1)
            axes[0, 0].plot(epochs, history.history['loss'], 
                          color=color, label=f'{name} Train', linewidth=2)
            axes[0, 1].plot(epochs, history.history['val_loss'], 
                          color=color, label=f'{name} Val', linestyle='--', linewidth=2)
            
            # Count accuracy
            axes[1, 0].plot(epochs, history.history['count_accuracy'], 
                          color=color, label=f'{name} Train', linewidth=2)
            axes[1, 1].plot(epochs, history.history['val_count_accuracy'], 
                          color=color, label=f'{name} Val', linestyle='--', linewidth=2)
        
        axes[0, 0].set_title('Training Loss')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        axes[0, 1].set_title('Validation Loss')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        axes[1, 0].set_title('Training Count Error')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Mean Absolute Error')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        axes[1, 1].set_title('Validation Count Error')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Mean Absolute Error')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()


def main():
    """Execute crowd density estimation comparison"""
    print("=== Crowd Density Estimation System ===\\n")
    
    # Configuration
    config = CrowdCountingConfig(
        input_height=256,
        input_width=256,
        batch_size=8,
        epochs=20,  # Reduced for demo
        learning_rate=1e-4
    )
    
    # Generate synthetic dataset
    logger.info("Generating synthetic crowd dataset...")
    images, density_maps, true_counts = SyntheticDataGenerator.generate_dataset(
        num_samples=200, 
        image_shape=(config.input_height, config.input_width),
        min_people=10, 
        max_people=40
    )
    
    # Split dataset
    split_idx = int(0.8 * len(images))
    x_train, x_val = images[:split_idx], images[split_idx:]
    y_train, y_val = density_maps[:split_idx], density_maps[split_idx:]
    
    logger.info(f"Training set: {x_train.shape}, Validation set: {x_val.shape}")
    
    # Initialize trainer
    trainer = CrowdCountingTrainer(config)
    trained_models = {}
    
    # Build and train MCNN
    logger.info("Building MCNN architecture...")
    mcnn_model = MCNNArchitecture.build_mcnn((config.input_height, config.input_width, 3))
    logger.info(f"MCNN parameters: {mcnn_model.count_params()}")
    
    mcnn_history = trainer.train_model(mcnn_model, x_train, y_train, x_val, y_val)
    trained_models['MCNN'] = mcnn_model
    
    # Build and train U-Net
    logger.info("Building U-Net architecture...")
    unet_model = UNetArchitecture.build_unet((config.input_height, config.input_width, 3))
    logger.info(f"U-Net parameters: {unet_model.count_params()}")
    
    unet_history = trainer.train_model(unet_model, x_train, y_train, x_val, y_val)
    trained_models['UNet'] = unet_model
    
    # Visualize results
    logger.info("Generating comparison visualizations...")
    
    # Plot training histories
    ResultsVisualizer.plot_training_comparison(trainer.training_history)
    
    # Make predictions
    mcnn_predictions = mcnn_model.predict(x_val[:4])
    unet_predictions = unet_model.predict(x_val[:4])
    
    # Visualize predictions
    logger.info("MCNN Predictions:")
    ResultsVisualizer.visualize_predictions(x_val[:4], y_val[:4], mcnn_predictions)
    
    logger.info("U-Net Predictions:")
    ResultsVisualizer.visualize_predictions(x_val[:4], y_val[:4], unet_predictions)
    
    # Compare final performance
    logger.info("\\n=== Model Performance Comparison ===")
    for name, model in trained_models.items():
        val_loss = model.evaluate(x_val, y_val, verbose=0)
        logger.info(f"{name}: Validation Loss = {val_loss[0]:.4f}, Count Error = {val_loss[1]:.2f}")


if __name__ == "__main__":
    main()