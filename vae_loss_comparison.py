#!/usr/bin/env python3
"""
Variational Autoencoder Loss Function Analysis
Compares MSE and Binary Cross-Entropy reconstruction losses in VAE training
"""

import tensorflow as tf
from tensorflow.keras import layers, Model, optimizers, losses, backend as K
import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple, Dict, List, Optional, Callable
from dataclasses import dataclass
import logging
from pathlib import Path
import time

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


@dataclass
class VAEConfig:
    """Configuration for VAE experiments"""
    latent_dimensions: int = 20
    input_shape: Tuple[int, ...] = (28, 28, 1)
    batch_size: int = 128
    epochs: int = 50
    learning_rate: float = 1e-3
    beta: float = 1.0  # KL divergence weight


class VariationalLayer(layers.Layer):
    """Custom variational sampling layer for VAE"""
    
    def call(self, inputs):
        z_mean, z_log_var = inputs
        batch_size = tf.shape(z_mean)[0]
        latent_dim = tf.shape(z_mean)[1]
        epsilon = tf.keras.backend.random_normal(shape=(batch_size, latent_dim))
        return z_mean + tf.exp(0.5 * z_log_var) * epsilon


class VAEArchitecture:
    """Builds different VAE architectures with various loss functions"""
    
    @staticmethod
    def build_encoder(input_shape: Tuple[int, ...], latent_dim: int) -> Model:
        """Build VAE encoder network"""
        inputs = layers.Input(shape=input_shape, name='encoder_input')
        
        # Convolutional encoder
        x = layers.Conv2D(32, 3, strides=2, padding='same', activation='relu')(inputs)
        x = layers.BatchNormalization()(x)
        x = layers.Conv2D(64, 3, strides=2, padding='same', activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Flatten()(x)
        x = layers.Dense(256, activation='relu')(x)
        x = layers.Dropout(0.2)(x)
        
        # Latent space parameters
        z_mean = layers.Dense(latent_dim, name='z_mean')(x)
        z_log_var = layers.Dense(latent_dim, name='z_log_var')(x)
        
        # Sampling layer
        z = VariationalLayer(name='z_sampling')([z_mean, z_log_var])
        
        encoder = Model(inputs, [z_mean, z_log_var, z], name='encoder')
        return encoder
    
    @staticmethod
    def build_decoder(latent_dim: int, output_shape: Tuple[int, ...]) -> Model:
        """Build VAE decoder network"""
        latent_inputs = layers.Input(shape=(latent_dim,), name='decoder_input')
        
        # Calculate intermediate shape for reshape
        h, w, c = output_shape
        intermediate_h, intermediate_w = h // 4, w // 4
        
        x = layers.Dense(intermediate_h * intermediate_w * 64, activation='relu')(latent_inputs)
        x = layers.Reshape((intermediate_h, intermediate_w, 64))(x)
        
        # Deconvolutional decoder
        x = layers.Conv2DTranspose(64, 3, strides=2, padding='same', activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Conv2DTranspose(32, 3, strides=2, padding='same', activation='relu')(x)
        x = layers.BatchNormalization()(x)
        
        # Output layer
        outputs = layers.Conv2D(c, 3, padding='same', activation='sigmoid', name='decoder_output')(x)
        
        decoder = Model(latent_inputs, outputs, name='decoder')
        return decoder


class VAEModel(Model):
    """Custom VAE model with configurable loss functions"""
    
    def __init__(self, encoder: Model, decoder: Model, config: VAEConfig, 
                 reconstruction_loss: str = 'bce'):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.config = config
        self.reconstruction_loss_type = reconstruction_loss
        
        # Metrics trackers
        self.total_loss_tracker = tf.keras.metrics.Mean(name='total_loss')
        self.reconstruction_loss_tracker = tf.keras.metrics.Mean(name='reconstruction_loss')
        self.kl_loss_tracker = tf.keras.metrics.Mean(name='kl_loss')
        
        # Loss functions
        self.mse_loss = losses.MeanSquaredError(reduction='sum')
        self.bce_loss = losses.BinaryCrossentropy(reduction='sum')
    
    @property
    def metrics(self):
        return [self.total_loss_tracker, self.reconstruction_loss_tracker, self.kl_loss_tracker]
    
    def train_step(self, data):
        with tf.GradientTape() as tape:
            z_mean, z_log_var, z = self.encoder(data)
            reconstruction = self.decoder(z)
            
            # Reconstruction loss
            if self.reconstruction_loss_type == 'mse':
                recon_loss = self.mse_loss(data, reconstruction)
            elif self.reconstruction_loss_type == 'bce':
                recon_loss = self.bce_loss(data, reconstruction)
            else:
                raise ValueError("reconstruction_loss must be 'mse' or 'bce'")
            
            # KL divergence loss
            kl_loss = -0.5 * tf.reduce_sum(
                1 + z_log_var - tf.square(z_mean) - tf.exp(z_log_var)
            )
            kl_loss *= self.config.beta
            
            # Total loss
            total_loss = recon_loss + kl_loss
        
        # Compute gradients and update weights
        gradients = tape.gradient(total_loss, self.trainable_variables)
        self.optimizer.apply_gradients(zip(gradients, self.trainable_variables))
        
        # Update metrics
        self.total_loss_tracker.update_state(total_loss)
        self.reconstruction_loss_tracker.update_state(recon_loss)
        self.kl_loss_tracker.update_state(kl_loss)
        
        return {
            'loss': self.total_loss_tracker.result(),
            'reconstruction_loss': self.reconstruction_loss_tracker.result(),
            'kl_loss': self.kl_loss_tracker.result()
        }
    
    def test_step(self, data):
        z_mean, z_log_var, z = self.encoder(data)
        reconstruction = self.decoder(z)
        
        # Compute losses
        if self.reconstruction_loss_type == 'mse':
            recon_loss = self.mse_loss(data, reconstruction)
        else:
            recon_loss = self.bce_loss(data, reconstruction)
        
        kl_loss = -0.5 * tf.reduce_sum(
            1 + z_log_var - tf.square(z_mean) - tf.exp(z_log_var)
        )
        kl_loss *= self.config.beta
        
        total_loss = recon_loss + kl_loss
        
        # Update metrics
        self.total_loss_tracker.update_state(total_loss)
        self.reconstruction_loss_tracker.update_state(recon_loss)
        self.kl_loss_tracker.update_state(kl_loss)
        
        return {
            'loss': self.total_loss_tracker.result(),
            'reconstruction_loss': self.reconstruction_loss_tracker.result(),
            'kl_loss': self.kl_loss_tracker.result()
        }
    
    def call(self, inputs):
        z_mean, z_log_var, z = self.encoder(inputs)
        reconstruction = self.decoder(z)
        return reconstruction


class DatasetProcessor:
    """Handles dataset loading and preprocessing"""
    
    @staticmethod
    def load_mnist(normalize: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        """Load and preprocess MNIST dataset"""
        (x_train, _), (x_test, _) = tf.keras.datasets.mnist.load_data()
        
        # Reshape and normalize
        x_train = x_train.reshape(x_train.shape[0], 28, 28, 1).astype('float32')
        x_test = x_test.reshape(x_test.shape[0], 28, 28, 1).astype('float32')
        
        if normalize:
            x_train /= 255.0
            x_test /= 255.0
        
        logger.info(f"MNIST loaded: Train {x_train.shape}, Test {x_test.shape}")
        return x_train, x_test
    
    @staticmethod
    def create_tf_dataset(x_data: np.ndarray, batch_size: int, shuffle: bool = True) -> tf.data.Dataset:
        """Create TensorFlow dataset from numpy array"""
        dataset = tf.data.Dataset.from_tensor_slices(x_data)
        
        if shuffle:
            dataset = dataset.shuffle(buffer_size=len(x_data))
        
        dataset = dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)
        return dataset


class ExperimentRunner:
    """Runs VAE experiments with different loss functions"""
    
    def __init__(self, config: VAEConfig):
        self.config = config
        self.training_histories = {}
        self.trained_models = {}
    
    def run_experiment(self, x_train: np.ndarray, x_test: np.ndarray, 
                      loss_type: str, experiment_name: str = None) -> Dict:
        """Run single VAE experiment with specified loss type"""
        
        if experiment_name is None:
            experiment_name = f"VAE_{loss_type.upper()}"
        
        logger.info(f"Starting experiment: {experiment_name}")
        
        # Create datasets
        train_dataset = DatasetProcessor.create_tf_dataset(x_train, self.config.batch_size)
        test_dataset = DatasetProcessor.create_tf_dataset(x_test, self.config.batch_size, shuffle=False)
        
        # Build model
        encoder = VAEArchitecture.build_encoder(self.config.input_shape, self.config.latent_dimensions)
        decoder = VAEArchitecture.build_decoder(self.config.latent_dimensions, self.config.input_shape)
        
        vae_model = VAEModel(encoder, decoder, self.config, reconstruction_loss=loss_type)
        vae_model.compile(optimizer=optimizers.Adam(learning_rate=self.config.learning_rate))
        
        # Train model
        start_time = time.time()
        history = vae_model.fit(
            train_dataset,
            epochs=self.config.epochs,
            validation_data=test_dataset,
            verbose=1
        )
        
        training_time = time.time() - start_time
        logger.info(f"Training completed in {training_time:.2f} seconds")
        
        # Store results
        self.training_histories[experiment_name] = history
        self.trained_models[experiment_name] = vae_model
        
        return history
    
    def run_comparative_experiments(self, x_train: np.ndarray, x_test: np.ndarray) -> Dict[str, Dict]:
        """Run comparative experiments with both MSE and BCE losses"""
        
        results = {}
        
        # MSE Loss Experiment
        logger.info("=" * 60)
        logger.info("Running VAE with MSE Reconstruction Loss")
        logger.info("=" * 60)
        mse_history = self.run_experiment(x_train, x_test, 'mse', 'VAE_MSE')
        results['MSE'] = mse_history
        
        # BCE Loss Experiment  
        logger.info("=" * 60)
        logger.info("Running VAE with BCE Reconstruction Loss")
        logger.info("=" * 60)
        bce_history = self.run_experiment(x_train, x_test, 'bce', 'VAE_BCE')
        results['BCE'] = bce_history
        
        return results


class ResultsAnalyzer:
    """Analyzes and visualizes experimental results"""
    
    @staticmethod
    def plot_loss_comparison(histories: Dict[str, any]):
        """Plot training loss comparison between different loss functions"""
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        colors = {'MSE': 'blue', 'BCE': 'red'}
        
        for name, history in histories.items():
            color = colors.get(name, 'green')
            epochs = range(1, len(history.history['loss']) + 1)
            
            # Total loss
            axes[0, 0].plot(epochs, history.history['loss'], 
                           color=color, label=f'{name} Train', linewidth=2)
            axes[0, 0].plot(epochs, history.history['val_loss'], 
                           color=color, label=f'{name} Val', linestyle='--', linewidth=2)
            
            # Reconstruction loss
            axes[0, 1].plot(epochs, history.history['reconstruction_loss'], 
                           color=color, label=f'{name} Train', linewidth=2)
            axes[0, 1].plot(epochs, history.history['val_reconstruction_loss'], 
                           color=color, label=f'{name} Val', linestyle='--', linewidth=2)
            
            # KL loss
            axes[1, 0].plot(epochs, history.history['kl_loss'], 
                           color=color, label=f'{name} Train', linewidth=2)
            axes[1, 0].plot(epochs, history.history['val_kl_loss'], 
                           color=color, label=f'{name} Val', linestyle='--', linewidth=2)
        
        # Loss ratios
        for name, history in histories.items():
            color = colors.get(name, 'green')
            epochs = range(1, len(history.history['loss']) + 1)
            
            recon_losses = np.array(history.history['reconstruction_loss'])
            kl_losses = np.array(history.history['kl_loss'])
            ratios = recon_losses / (kl_losses + 1e-8)  # Avoid division by zero
            
            axes[1, 1].plot(epochs, ratios, color=color, label=f'{name}', linewidth=2)
        
        # Configure subplots
        axes[0, 0].set_title('Total Loss', fontsize=14, fontweight='bold')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        axes[0, 1].set_title('Reconstruction Loss', fontsize=14, fontweight='bold')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Reconstruction Loss')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        axes[1, 0].set_title('KL Divergence Loss', fontsize=14, fontweight='bold')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('KL Loss')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        axes[1, 1].set_title('Reconstruction/KL Loss Ratio', fontsize=14, fontweight='bold')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Ratio')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    @staticmethod
    def visualize_reconstructions(models: Dict[str, VAEModel], test_data: np.ndarray, 
                                num_samples: int = 8):
        """Visualize reconstructions from different VAE models"""
        
        sample_images = test_data[:num_samples]
        
        fig, axes = plt.subplots(len(models) + 1, num_samples, figsize=(16, 3 * (len(models) + 1)))
        
        # Original images
        for i in range(num_samples):
            axes[0, i].imshow(sample_images[i, :, :, 0], cmap='gray')
            axes[0, i].set_title('Original')
            axes[0, i].axis('off')
        
        # Reconstructions from each model
        for model_idx, (name, model) in enumerate(models.items(), 1):
            reconstructions = model(sample_images).numpy()
            
            for i in range(num_samples):
                axes[model_idx, i].imshow(reconstructions[i, :, :, 0], cmap='gray')
                axes[model_idx, i].set_title(f'{name} Recon')
                axes[model_idx, i].axis('off')
        
        plt.tight_layout()
        plt.show()
    
    @staticmethod
    def generate_latent_samples(models: Dict[str, VAEModel], num_samples: int = 8):
        """Generate samples from latent space"""
        
        fig, axes = plt.subplots(len(models), num_samples, figsize=(16, 3 * len(models)))
        
        for model_idx, (name, model) in enumerate(models.items()):
            # Sample from standard normal distribution
            latent_samples = tf.random.normal((num_samples, model.config.latent_dimensions))
            generated_images = model.decoder(latent_samples).numpy()
            
            for i in range(num_samples):
                ax = axes[model_idx, i] if len(models) > 1 else axes[i]
                ax.imshow(generated_images[i, :, :, 0], cmap='gray')
                ax.set_title(f'{name} Generated')
                ax.axis('off')
        
        plt.tight_layout()
        plt.show()
    
    @staticmethod
    def print_final_metrics(models: Dict[str, VAEModel], test_dataset: tf.data.Dataset):
        """Print final evaluation metrics"""
        logger.info("\\n" + "="*60)
        logger.info("FINAL MODEL COMPARISON")
        logger.info("="*60)
        
        for name, model in models.items():
            test_metrics = model.evaluate(test_dataset, verbose=0)
            
            if isinstance(test_metrics, list):
                total_loss, recon_loss, kl_loss = test_metrics
            else:
                total_loss = test_metrics
                recon_loss = kl_loss = "N/A"
            
            logger.info(f"\\n{name} Results:")
            logger.info(f"  Total Loss:          {total_loss:.4f}")
            logger.info(f"  Reconstruction Loss: {recon_loss:.4f}")
            logger.info(f"  KL Divergence Loss:  {kl_loss:.4f}")


def main():
    """Execute comprehensive VAE loss function comparison"""
    print("=== Variational Autoencoder Loss Function Analysis ===\\n")
    
    # Configuration
    config = VAEConfig(
        latent_dimensions=20,
        input_shape=(28, 28, 1),
        batch_size=128,
        epochs=30,  # Reduced for demo
        learning_rate=1e-3,
        beta=1.0
    )
    
    # Load data
    x_train, x_test = DatasetProcessor.load_mnist()
    
    # Run experiments
    experiment_runner = ExperimentRunner(config)
    results = experiment_runner.run_comparative_experiments(x_train, x_test)
    
    # Create test dataset for evaluation
    test_dataset = DatasetProcessor.create_tf_dataset(x_test, config.batch_size, shuffle=False)
    
    # Analyze results
    logger.info("\\n=== Generating Analysis Results ===")
    
    # Plot training curves
    ResultsAnalyzer.plot_loss_comparison(results)
    
    # Visualize reconstructions
    ResultsAnalyzer.visualize_reconstructions(experiment_runner.trained_models, x_test)
    
    # Generate samples from latent space
    ResultsAnalyzer.generate_latent_samples(experiment_runner.trained_models)
    
    # Print final metrics
    ResultsAnalyzer.print_final_metrics(experiment_runner.trained_models, test_dataset)
    
    logger.info("\\n=== Key Findings ===")
    print("1. MSE loss tends to produce blurrier reconstructions")
    print("2. BCE loss typically yields sharper, more realistic images")
    print("3. KL divergence regularizes the latent space similarly in both cases")
    print("4. BCE is more suitable for binary/bounded data like images")
    print("5. MSE may converge faster but with lower visual quality")


if __name__ == "__main__":
    main()