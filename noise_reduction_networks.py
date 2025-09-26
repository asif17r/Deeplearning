#!/usr/bin/env python3
"""
Advanced Image Denoising Network Suite
Implements various deep learning approaches for image noise reduction
"""

import tensorflow as tf
from tensorflow.keras import layers, Model, optimizers, losses, callbacks
import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple, Dict, List, Optional, Callable
from dataclasses import dataclass
import logging
import cv2
from pathlib import Path
import time

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


@dataclass
class DenoisingConfig:
    """Configuration for denoising experiments"""
    input_shape: Tuple[int, int, int] = (64, 64, 1)
    batch_size: int = 32
    epochs: int = 50
    learning_rate: float = 1e-3
    noise_factor: float = 0.3
    validation_split: float = 0.2


class NoiseGenerator:
    """Generates various types of noise for training and testing"""
    
    @staticmethod
    def add_gaussian_noise(images: np.ndarray, noise_factor: float = 0.3) -> np.ndarray:
        """Add Gaussian noise to images"""
        noise = np.random.normal(0, 1, images.shape).astype(np.float32)
        noisy_images = images + noise_factor * noise
        return np.clip(noisy_images, 0.0, 1.0)
    
    @staticmethod
    def add_salt_pepper_noise(images: np.ndarray, salt_prob: float = 0.05, 
                             pepper_prob: float = 0.05) -> np.ndarray:
        """Add salt and pepper noise to images"""
        noisy_images = images.copy()
        
        # Salt noise (white pixels)
        salt_mask = np.random.random(images.shape) < salt_prob
        noisy_images[salt_mask] = 1.0
        
        # Pepper noise (black pixels)  
        pepper_mask = np.random.random(images.shape) < pepper_prob
        noisy_images[pepper_mask] = 0.0
        
        return noisy_images
    
    @staticmethod
    def add_speckle_noise(images: np.ndarray, noise_factor: float = 0.2) -> np.ndarray:
        """Add speckle (multiplicative) noise to images"""
        noise = np.random.randn(*images.shape)
        noisy_images = images + images * noise_factor * noise
        return np.clip(noisy_images, 0.0, 1.0)
    
    @staticmethod
    def add_poisson_noise(images: np.ndarray) -> np.ndarray:
        """Add Poisson noise to images"""
        # Scale images to appropriate range for Poisson
        scaled_images = images * 255.0
        noisy_images = np.random.poisson(scaled_images) / 255.0
        return np.clip(noisy_images, 0.0, 1.0)


class DenoisingArchitectures:
    """Collection of denoising network architectures"""
    
    @staticmethod
    def build_simple_autoencoder(input_shape: Tuple[int, int, int]) -> Model:
        """Simple convolutional autoencoder for denoising"""
        
        inputs = layers.Input(shape=input_shape)
        
        # Encoder
        x = layers.Conv2D(32, 3, activation='relu', padding='same')(inputs)
        x = layers.MaxPooling2D(2, padding='same')(x)
        x = layers.Conv2D(64, 3, activation='relu', padding='same')(x)
        x = layers.MaxPooling2D(2, padding='same')(x)
        x = layers.Conv2D(128, 3, activation='relu', padding='same')(x)
        encoded = layers.MaxPooling2D(2, padding='same')(x)
        
        # Decoder
        x = layers.Conv2D(128, 3, activation='relu', padding='same')(encoded)
        x = layers.UpSampling2D(2)(x)
        x = layers.Conv2D(64, 3, activation='relu', padding='same')(x)
        x = layers.UpSampling2D(2)(x)
        x = layers.Conv2D(32, 3, activation='relu', padding='same')(x)
        x = layers.UpSampling2D(2)(x)
        decoded = layers.Conv2D(input_shape[-1], 3, activation='sigmoid', padding='same')(x)
        
        model = Model(inputs, decoded, name='SimpleAutoencoder')
        return model
    
    @staticmethod
    def build_unet_denoiser(input_shape: Tuple[int, int, int]) -> Model:
        """U-Net architecture for denoising with skip connections"""
        
        inputs = layers.Input(shape=input_shape)
        
        # Encoder (downsampling path)
        conv1 = layers.Conv2D(64, 3, activation='relu', padding='same')(inputs)
        conv1 = layers.Conv2D(64, 3, activation='relu', padding='same')(conv1)
        pool1 = layers.MaxPooling2D(2)(conv1)
        
        conv2 = layers.Conv2D(128, 3, activation='relu', padding='same')(pool1)
        conv2 = layers.Conv2D(128, 3, activation='relu', padding='same')(conv2)
        pool2 = layers.MaxPooling2D(2)(conv2)
        
        conv3 = layers.Conv2D(256, 3, activation='relu', padding='same')(pool2)
        conv3 = layers.Conv2D(256, 3, activation='relu', padding='same')(conv3)
        pool3 = layers.MaxPooling2D(2)(conv3)
        
        # Bottleneck
        conv4 = layers.Conv2D(512, 3, activation='relu', padding='same')(pool3)
        conv4 = layers.Conv2D(512, 3, activation='relu', padding='same')(conv4)
        
        # Decoder (upsampling path)
        up5 = layers.UpSampling2D(2)(conv4)
        up5 = layers.Concatenate()([up5, conv3])
        conv5 = layers.Conv2D(256, 3, activation='relu', padding='same')(up5)
        conv5 = layers.Conv2D(256, 3, activation='relu', padding='same')(conv5)
        
        up6 = layers.UpSampling2D(2)(conv5)
        up6 = layers.Concatenate()([up6, conv2])
        conv6 = layers.Conv2D(128, 3, activation='relu', padding='same')(up6)
        conv6 = layers.Conv2D(128, 3, activation='relu', padding='same')(conv6)
        
        up7 = layers.UpSampling2D(2)(conv6)
        up7 = layers.Concatenate()([up7, conv1])
        conv7 = layers.Conv2D(64, 3, activation='relu', padding='same')(up7)
        conv7 = layers.Conv2D(64, 3, activation='relu', padding='same')(conv7)
        
        outputs = layers.Conv2D(input_shape[-1], 1, activation='sigmoid', padding='same')(conv7)
        
        model = Model(inputs, outputs, name='UNetDenoiser')
        return model
    
    @staticmethod
    def build_residual_denoiser(input_shape: Tuple[int, int, int], num_residual_blocks: int = 5) -> Model:
        """Residual network for denoising"""
        
        def residual_block(x, filters, kernel_size=3):
            shortcut = x
            
            x = layers.Conv2D(filters, kernel_size, padding='same')(x)
            x = layers.BatchNormalization()(x)
            x = layers.ReLU()(x)
            
            x = layers.Conv2D(filters, kernel_size, padding='same')(x)
            x = layers.BatchNormalization()(x)
            
            # Add shortcut connection
            x = layers.Add()([x, shortcut])
            x = layers.ReLU()(x)
            
            return x
        
        inputs = layers.Input(shape=input_shape)
        
        # Initial convolution
        x = layers.Conv2D(64, 3, activation='relu', padding='same')(inputs)
        
        # Residual blocks
        for _ in range(num_residual_blocks):
            x = residual_block(x, 64)
        
        # Final convolution
        outputs = layers.Conv2D(input_shape[-1], 3, activation='sigmoid', padding='same')(x)
        
        model = Model(inputs, outputs, name='ResidualDenoiser')
        return model
    
    @staticmethod
    def build_attention_denoiser(input_shape: Tuple[int, int, int]) -> Model:
        """Denoiser with attention mechanisms"""
        
        def attention_block(x, gate, inter_channels):
            """Attention gate implementation"""
            x_shape = tf.shape(x)
            gate_shape = tf.shape(gate)
            
            # Transform inputs
            theta_x = layers.Conv2D(inter_channels, 1, strides=1, padding='same')(x)
            phi_g = layers.Conv2D(inter_channels, 1, strides=1, padding='same')(gate)
            
            # Resize gate to match x
            phi_g_resized = layers.UpSampling2D(size=(x_shape[1]//gate_shape[1], x_shape[2]//gate_shape[2]))(phi_g)
            
            # Add and apply activation
            add_xg = layers.Add()([theta_x, phi_g_resized])
            act_xg = layers.ReLU()(add_xg)
            
            # Generate attention coefficients
            psi = layers.Conv2D(1, 1, padding='same')(act_xg)
            attention = layers.Activation('sigmoid')(psi)
            
            # Apply attention
            attended = layers.Multiply()([x, attention])
            
            return attended
        
        inputs = layers.Input(shape=input_shape)
        
        # Encoder with attention
        conv1 = layers.Conv2D(64, 3, activation='relu', padding='same')(inputs)
        conv1 = layers.Conv2D(64, 3, activation='relu', padding='same')(conv1)
        pool1 = layers.MaxPooling2D(2)(conv1)
        
        conv2 = layers.Conv2D(128, 3, activation='relu', padding='same')(pool1)
        conv2 = layers.Conv2D(128, 3, activation='relu', padding='same')(conv2)
        pool2 = layers.MaxPooling2D(2)(conv2)
        
        # Bottleneck
        conv3 = layers.Conv2D(256, 3, activation='relu', padding='same')(pool2)
        conv3 = layers.Conv2D(256, 3, activation='relu', padding='same')(conv3)
        
        # Decoder with attention
        up4 = layers.UpSampling2D(2)(conv3)
        att2 = attention_block(conv2, conv3, 128)
        up4 = layers.Concatenate()([up4, att2])
        conv4 = layers.Conv2D(128, 3, activation='relu', padding='same')(up4)
        conv4 = layers.Conv2D(128, 3, activation='relu', padding='same')(conv4)
        
        up5 = layers.UpSampling2D(2)(conv4)
        att1 = attention_block(conv1, conv4, 64)
        up5 = layers.Concatenate()([up5, att1])
        conv5 = layers.Conv2D(64, 3, activation='relu', padding='same')(up5)
        conv5 = layers.Conv2D(64, 3, activation='relu', padding='same')(conv5)
        
        outputs = layers.Conv2D(input_shape[-1], 1, activation='sigmoid', padding='same')(conv5)
        
        model = Model(inputs, outputs, name='AttentionDenoiser')
        return model


class QualityMetrics:
    """Image quality assessment metrics"""
    
    @staticmethod
    def psnr(y_true: tf.Tensor, y_pred: tf.Tensor, max_val: float = 1.0) -> tf.Tensor:
        """Peak Signal-to-Noise Ratio"""
        return tf.image.psnr(y_true, y_pred, max_val=max_val)
    
    @staticmethod
    def ssim(y_true: tf.Tensor, y_pred: tf.Tensor, max_val: float = 1.0) -> tf.Tensor:
        """Structural Similarity Index"""
        return tf.image.ssim(y_true, y_pred, max_val=max_val)
    
    @staticmethod
    def combined_loss(y_true: tf.Tensor, y_pred: tf.Tensor, 
                     alpha: float = 0.85) -> tf.Tensor:
        """Combined MSE and SSIM loss"""
        mse_loss = tf.reduce_mean(tf.square(y_true - y_pred))
        ssim_loss = 1 - tf.reduce_mean(tf.image.ssim(y_true, y_pred, max_val=1.0))
        return alpha * mse_loss + (1 - alpha) * ssim_loss


class DenoisingTrainer:
    """Trainer for denoising models with various configurations"""
    
    def __init__(self, config: DenoisingConfig):
        self.config = config
        self.training_histories = {}
        self.trained_models = {}
        self.evaluation_results = {}
    
    def train_model(self, model: Model, clean_images: np.ndarray, 
                   noisy_images: np.ndarray, model_name: str,
                   use_combined_loss: bool = True) -> Dict:
        """Train a denoising model"""
        
        logger.info(f"Training {model_name}...")
        
        # Compile model with appropriate loss and metrics
        if use_combined_loss:
            loss_func = QualityMetrics.combined_loss
        else:
            loss_func = 'mse'
        
        model.compile(
            optimizer=optimizers.Adam(learning_rate=self.config.learning_rate),
            loss=loss_func,
            metrics=[QualityMetrics.psnr, QualityMetrics.ssim]
        )
        
        # Callbacks
        callbacks_list = [
            callbacks.EarlyStopping(
                monitor='val_loss', patience=10, restore_best_weights=True
            ),
            callbacks.ReduceLROnPlateau(
                monitor='val_loss', patience=5, factor=0.5, min_lr=1e-7
            ),
            callbacks.ModelCheckpoint(
                f'best_{model_name.lower()}_denoiser.h5',
                save_best_only=True, monitor='val_loss'
            )
        ]
        
        # Train model
        start_time = time.time()
        history = model.fit(
            noisy_images, clean_images,
            batch_size=self.config.batch_size,
            epochs=self.config.epochs,
            validation_split=self.config.validation_split,
            callbacks=callbacks_list,
            verbose=1
        )
        
        training_time = time.time() - start_time
        logger.info(f"{model_name} training completed in {training_time:.2f} seconds")
        
        # Store results
        self.training_histories[model_name] = history
        self.trained_models[model_name] = model
        
        return history
    
    def evaluate_models(self, clean_test: np.ndarray, noisy_test: np.ndarray) -> Dict[str, Dict]:
        """Evaluate all trained models"""
        
        results = {}
        
        for model_name, model in self.trained_models.items():
            logger.info(f"Evaluating {model_name}...")
            
            # Make predictions
            predictions = model.predict(noisy_test, verbose=0)
            
            # Calculate metrics
            test_loss = model.evaluate(noisy_test, clean_test, verbose=0)
            
            # Calculate additional metrics manually
            psnr_values = [QualityMetrics.psnr(clean_test[i:i+1], predictions[i:i+1]).numpy() 
                          for i in range(len(clean_test))]
            ssim_values = [QualityMetrics.ssim(clean_test[i:i+1], predictions[i:i+1]).numpy() 
                          for i in range(len(clean_test))]
            
            results[model_name] = {
                'test_loss': test_loss[0] if isinstance(test_loss, list) else test_loss,
                'avg_psnr': np.mean(psnr_values),
                'avg_ssim': np.mean(ssim_values),
                'predictions': predictions
            }
            
            logger.info(f"{model_name} - PSNR: {results[model_name]['avg_psnr']:.2f}, "
                       f"SSIM: {results[model_name]['avg_ssim']:.4f}")
        
        self.evaluation_results = results
        return results


class ResultsVisualizer:
    """Visualizes denoising results and comparisons"""
    
    @staticmethod
    def plot_training_curves(histories: Dict[str, any]):
        """Plot training curves for all models"""
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        colors = ['blue', 'red', 'green', 'orange', 'purple']
        
        for i, (name, history) in enumerate(histories.items()):
            color = colors[i % len(colors)]
            epochs = range(1, len(history.history['loss']) + 1)
            
            # Loss curves
            axes[0, 0].plot(epochs, history.history['loss'], 
                           color=color, label=f'{name} Train', linewidth=2)
            axes[0, 0].plot(epochs, history.history['val_loss'], 
                           color=color, label=f'{name} Val', linestyle='--', linewidth=2)
            
            # PSNR curves
            axes[0, 1].plot(epochs, history.history['psnr'], 
                           color=color, label=f'{name} Train', linewidth=2)
            axes[0, 1].plot(epochs, history.history['val_psnr'], 
                           color=color, label=f'{name} Val', linestyle='--', linewidth=2)
            
            # SSIM curves
            axes[1, 0].plot(epochs, history.history['ssim'], 
                           color=color, label=f'{name} Train', linewidth=2)
            axes[1, 0].plot(epochs, history.history['val_ssim'], 
                           color=color, label=f'{name} Val', linestyle='--', linewidth=2)
        
        # Configure plots
        axes[0, 0].set_title('Training Loss', fontsize=14, fontweight='bold')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        axes[0, 1].set_title('PSNR', fontsize=14, fontweight='bold')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('PSNR (dB)')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        axes[1, 0].set_title('SSIM', fontsize=14, fontweight='bold')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('SSIM')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # Performance comparison bar chart
        model_names = list(histories.keys())
        final_losses = [hist.history['val_loss'][-1] for hist in histories.values()]
        
        axes[1, 1].bar(model_names, final_losses, color=colors[:len(model_names)])
        axes[1, 1].set_title('Final Validation Loss', fontsize=14, fontweight='bold')
        axes[1, 1].set_ylabel('Loss')
        axes[1, 1].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.show()
    
    @staticmethod
    def visualize_denoising_results(clean_images: np.ndarray, noisy_images: np.ndarray,
                                   predictions: Dict[str, np.ndarray], num_samples: int = 5):
        """Visualize denoising results for multiple models"""
        
        n_models = len(predictions)
        fig, axes = plt.subplots(n_models + 2, num_samples, 
                               figsize=(3 * num_samples, 3 * (n_models + 2)))
        
        for i in range(num_samples):
            # Clean images
            axes[0, i].imshow(clean_images[i].squeeze(), cmap='gray')
            axes[0, i].set_title('Clean')
            axes[0, i].axis('off')
            
            # Noisy images
            axes[1, i].imshow(noisy_images[i].squeeze(), cmap='gray')
            axes[1, i].set_title('Noisy')
            axes[1, i].axis('off')
            
            # Denoised images from each model
            for j, (model_name, pred) in enumerate(predictions.items(), 2):
                axes[j, i].imshow(pred[i].squeeze(), cmap='gray')
                axes[j, i].set_title(f'{model_name}')
                axes[j, i].axis('off')
        
        plt.tight_layout()
        plt.show()
    
    @staticmethod
    def plot_metrics_comparison(results: Dict[str, Dict]):
        """Plot comparison of evaluation metrics"""
        
        model_names = list(results.keys())
        psnr_values = [results[name]['avg_psnr'] for name in model_names]
        ssim_values = [results[name]['avg_ssim'] for name in model_names]
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        # PSNR comparison
        bars1 = ax1.bar(model_names, psnr_values, color='skyblue', alpha=0.8)
        ax1.set_title('Average PSNR Comparison', fontsize=14, fontweight='bold')
        ax1.set_ylabel('PSNR (dB)')
        ax1.tick_params(axis='x', rotation=45)
        
        # Add value labels
        for bar, psnr in zip(bars1, psnr_values):
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                    f'{psnr:.2f}', ha='center', va='bottom')
        
        # SSIM comparison
        bars2 = ax2.bar(model_names, ssim_values, color='lightcoral', alpha=0.8)
        ax2.set_title('Average SSIM Comparison', fontsize=14, fontweight='bold')
        ax2.set_ylabel('SSIM')
        ax2.tick_params(axis='x', rotation=45)
        ax2.set_ylim(0, 1)
        
        # Add value labels
        for bar, ssim in zip(bars2, ssim_values):
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{ssim:.4f}', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.show()


def main():
    """Execute comprehensive denoising comparison"""
    print("=== Advanced Image Denoising Network Suite ===\\n")
    
    # Configuration
    config = DenoisingConfig(
        input_shape=(64, 64, 1),
        batch_size=32,
        epochs=20,  # Reduced for demo
        learning_rate=1e-3,
        noise_factor=0.3
    )
    
    # Load dataset (using MNIST as example)
    logger.info("Loading dataset...")
    (x_train, _), (x_test, _) = tf.keras.datasets.mnist.load_data()
    
    # Preprocess data
    x_train = x_train.astype('float32') / 255.0
    x_test = x_test.astype('float32') / 255.0
    
    # Resize images to match config
    x_train = tf.image.resize(x_train[..., np.newaxis], config.input_shape[:2]).numpy()
    x_test = tf.image.resize(x_test[..., np.newaxis], config.input_shape[:2]).numpy()
    
    # Sample subset for faster training
    x_train = x_train[:5000]
    x_test = x_test[:1000]
    
    # Generate noisy versions
    logger.info("Generating noisy datasets...")
    x_train_noisy = NoiseGenerator.add_gaussian_noise(x_train, config.noise_factor)
    x_test_noisy = NoiseGenerator.add_gaussian_noise(x_test, config.noise_factor)
    
    # Initialize trainer
    trainer = DenoisingTrainer(config)
    
    # Build and train models
    architectures = {
        'SimpleAE': DenoisingArchitectures.build_simple_autoencoder,
        'UNet': DenoisingArchitectures.build_unet_denoiser,
        'ResNet': lambda shape: DenoisingArchitectures.build_residual_denoiser(shape, 3),
        'Attention': DenoisingArchitectures.build_attention_denoiser
    }
    
    for name, arch_func in architectures.items():
        logger.info(f"\\n=== Training {name} Model ===")
        model = arch_func(config.input_shape)
        logger.info(f"{name} parameters: {model.count_params():,}")
        
        trainer.train_model(model, x_train, x_train_noisy, name)
    
    # Evaluate models
    logger.info("\\n=== Evaluating Models ===")
    evaluation_results = trainer.evaluate_models(x_test, x_test_noisy)
    
    # Visualize results
    logger.info("\\n=== Generating Visualizations ===")
    
    # Training curves
    ResultsVisualizer.plot_training_curves(trainer.training_histories)
    
    # Denoising results
    predictions = {name: results['predictions'] 
                  for name, results in evaluation_results.items()}
    ResultsVisualizer.visualize_denoising_results(x_test[:5], x_test_noisy[:5], predictions, 5)
    
    # Metrics comparison
    ResultsVisualizer.plot_metrics_comparison(evaluation_results)
    
    # Print summary
    logger.info("\\n=== Performance Summary ===")
    for name, results in evaluation_results.items():
        logger.info(f"{name}:")
        logger.info(f"  PSNR: {results['avg_psnr']:.2f} dB")
        logger.info(f"  SSIM: {results['avg_ssim']:.4f}")
        logger.info(f"  Loss: {results['test_loss']:.6f}")


if __name__ == "__main__":
    main()