#!/usr/bin/env python3
"""
Generative Model Reconstruction Analysis
Compares standard autoencoders, denoising autoencoders, and variational autoencoders
"""

import tensorflow as tf
from tensorflow.keras import layers, models, backend as K
import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple, List, Dict, Any
from dataclasses import dataclass
from abc import ABC, abstractmethod
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


@dataclass
class TrainingConfig:
    """Configuration for model training parameters"""
    latent_dimensions: int = 64
    training_epochs: int = 10
    batch_size: int = 128
    noise_factor: float = 0.5
    learning_rate: float = 0.001


class DataHandler:
    """Manages dataset loading and preprocessing operations"""
    
    @staticmethod
    def load_and_normalize_mnist() -> Tuple[np.ndarray, np.ndarray]:
        """Load MNIST dataset and normalize pixel values"""
        (train_images, _), (test_images, _) = tf.keras.datasets.mnist.load_data()
        
        # Normalize to [0, 1] range
        train_normalized = train_images.astype('float32') / 255.0
        test_normalized = test_images.astype('float32') / 255.0
        
        # Reshape for CNN input
        train_reshaped = train_normalized.reshape(-1, 28, 28, 1)
        test_reshaped = test_normalized.reshape(-1, 28, 28, 1)
        
        logger.info(f"Dataset loaded: {train_reshaped.shape[0]} training, {test_reshaped.shape[0]} test samples")
        return train_reshaped, test_reshaped
    
    @staticmethod
    def add_gaussian_noise(images: np.ndarray, noise_factor: float) -> np.ndarray:
        """Add Gaussian noise to images for denoising experiments"""
        noise = np.random.normal(loc=0.0, scale=1.0, size=images.shape)
        noisy_images = images + noise_factor * noise
        return np.clip(noisy_images, 0.0, 1.0)


class ReconstructionModel(ABC):
    """Abstract base class for reconstruction models"""
    
    def __init__(self, config: TrainingConfig):
        self.config = config
        self.encoder = None
        self.decoder = None
        self.model = None
        self.training_history = None
    
    @abstractmethod
    def build_architecture(self):
        """Build the model architecture"""
        pass
    
    @abstractmethod
    def train_model(self, train_data: np.ndarray, test_data: np.ndarray):
        """Train the model"""
        pass
    
    def evaluate_reconstruction(self, test_data: np.ndarray) -> float:
        """Evaluate reconstruction quality"""
        if self.model is None:
            raise ValueError("Model must be trained before evaluation")
        return self.model.evaluate(test_data, test_data, verbose=0)


class StandardAutoencoder(ReconstructionModel):
    """Standard autoencoder implementation"""
    
    def build_architecture(self):
        """Construct encoder-decoder architecture"""
        # Encoder network
        encoder_input = layers.Input(shape=(28, 28, 1), name='encoder_input')
        conv1 = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(encoder_input)
        pool1 = layers.MaxPooling2D((2, 2), padding='same')(conv1)
        conv2 = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(pool1)
        pool2 = layers.MaxPooling2D((2, 2), padding='same')(conv2)
        flatten = layers.Flatten()(pool2)
        encoded = layers.Dense(self.config.latent_dimensions, activation='relu', name='latent_representation')(flatten)
        
        self.encoder = models.Model(encoder_input, encoded, name='standard_encoder')
        
        # Decoder network  
        decoder_input = layers.Input(shape=(self.config.latent_dimensions,), name='decoder_input')
        dense1 = layers.Dense(7 * 7 * 64, activation='relu')(decoder_input)
        reshape = layers.Reshape((7, 7, 64))(dense1)
        deconv1 = layers.Conv2DTranspose(64, (3, 3), activation='relu', strides=2, padding='same')(reshape)
        deconv2 = layers.Conv2DTranspose(32, (3, 3), activation='relu', strides=2, padding='same')(deconv1)
        decoded = layers.Conv2D(1, (3, 3), activation='sigmoid', padding='same', name='reconstruction')(deconv2)
        
        self.decoder = models.Model(decoder_input, decoded, name='standard_decoder')
        
        # Complete autoencoder
        autoencoder_output = self.decoder(self.encoder(encoder_input))
        self.model = models.Model(encoder_input, autoencoder_output, name='standard_autoencoder')
        
        logger.info("Standard autoencoder architecture built")
    
    def train_model(self, train_data: np.ndarray, test_data: np.ndarray):
        """Train the standard autoencoder"""
        if self.model is None:
            self.build_architecture()
        
        self.model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=self.config.learning_rate),
            loss='binary_crossentropy',
            metrics=['mae']
        )
        
        self.training_history = self.model.fit(
            train_data, train_data,
            epochs=self.config.training_epochs,
            batch_size=self.config.batch_size,
            validation_data=(test_data, test_data),
            verbose=1
        )
        
        logger.info("Standard autoencoder training completed")


class DenoisingAutoencoder(ReconstructionModel):
    """Denoising autoencoder implementation"""
    
    def build_architecture(self):
        """Use same architecture as standard autoencoder"""
        standard_ae = StandardAutoencoder(self.config)
        standard_ae.build_architecture()
        
        self.encoder = standard_ae.encoder
        self.decoder = standard_ae.decoder
        self.model = standard_ae.model
        
        # Rename for clarity
        self.model._name = 'denoising_autoencoder'
        
        logger.info("Denoising autoencoder architecture built")
    
    def train_model(self, train_data: np.ndarray, test_data: np.ndarray):
        """Train with noisy inputs and clean targets"""
        if self.model is None:
            self.build_architecture()
        
        # Generate noisy versions
        train_noisy = DataHandler.add_gaussian_noise(train_data, self.config.noise_factor)
        test_noisy = DataHandler.add_gaussian_noise(test_data, self.config.noise_factor)
        
        self.model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=self.config.learning_rate),
            loss='binary_crossentropy',
            metrics=['mae']
        )
        
        self.training_history = self.model.fit(
            train_noisy, train_data,  # Noisy input, clean target
            epochs=self.config.training_epochs,
            batch_size=self.config.batch_size,
            validation_data=(test_noisy, test_data),
            verbose=1
        )
        
        logger.info("Denoising autoencoder training completed")


class VariationalAutoencoder(ReconstructionModel):
    """Variational autoencoder with KL divergence regularization"""
    
    def __init__(self, config: TrainingConfig):
        super().__init__(config)
        self.vae_model = None
    
    @staticmethod
    def reparameterization_sampling(args):
        """Reparameterization trick for VAE"""
        z_mean, z_log_variance = args
        batch_size = K.shape(z_mean)[0]
        latent_dim = K.int_shape(z_mean)[1]
        epsilon = K.random_normal(shape=(batch_size, latent_dim))
        return z_mean + K.exp(0.5 * z_log_variance) * epsilon
    
    def build_architecture(self):
        """Construct variational autoencoder"""
        # Probabilistic encoder
        encoder_input = layers.Input(shape=(28, 28, 1), name='vae_encoder_input')
        conv1 = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(encoder_input)
        pool1 = layers.MaxPooling2D((2, 2), padding='same')(conv1)
        conv2 = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(pool1)
        pool2 = layers.MaxPooling2D((2, 2), padding='same')(conv2)
        flatten = layers.Flatten()(pool2)
        
        # Latent space parameters
        z_mean = layers.Dense(self.config.latent_dimensions, name='z_mean')(flatten)
        z_log_var = layers.Dense(self.config.latent_dimensions, name='z_log_var')(flatten)
        z_sample = layers.Lambda(self.reparameterization_sampling, name='z_sampling')([z_mean, z_log_var])
        
        self.encoder = models.Model(encoder_input, [z_mean, z_log_var, z_sample], name='vae_encoder')
        
        # Decoder (same as standard)
        decoder_input = layers.Input(shape=(self.config.latent_dimensions,), name='vae_decoder_input')
        dense1 = layers.Dense(7 * 7 * 64, activation='relu')(decoder_input)
        reshape = layers.Reshape((7, 7, 64))(dense1)
        deconv1 = layers.Conv2DTranspose(64, (3, 3), activation='relu', strides=2, padding='same')(reshape)
        deconv2 = layers.Conv2DTranspose(32, (3, 3), activation='relu', strides=2, padding='same')(deconv1)
        decoded = layers.Conv2D(1, (3, 3), activation='sigmoid', padding='same')(deconv2)
        
        self.decoder = models.Model(decoder_input, decoded, name='vae_decoder')
        
        # VAE model
        self.vae_model = VAETrainer(self.encoder, self.decoder)
        
        logger.info("Variational autoencoder architecture built")
    
    def train_model(self, train_data: np.ndarray, test_data: np.ndarray):
        """Train VAE with custom training loop"""
        if self.vae_model is None:
            self.build_architecture()
        
        optimizer = tf.keras.optimizers.Adam(learning_rate=self.config.learning_rate)
        self.vae_model.compile(optimizer=optimizer)
        
        # Create data generators
        train_dataset = tf.data.Dataset.from_tensor_slices(train_data).batch(self.config.batch_size)
        test_dataset = tf.data.Dataset.from_tensor_slices(test_data).batch(self.config.batch_size)
        
        # Training loop
        for epoch in range(self.config.training_epochs):
            logger.info(f"VAE Epoch {epoch + 1}/{self.config.training_epochs}")
            
            for step, batch in enumerate(train_dataset):
                self.vae_model.train_step(batch)
                
                if step % 100 == 0:
                    total_loss = self.vae_model.total_loss_tracker.result()
                    recon_loss = self.vae_model.reconstruction_loss_tracker.result()
                    kl_loss = self.vae_model.kl_loss_tracker.result()
                    logger.info(f"Step {step}: Total={total_loss:.4f}, Recon={recon_loss:.4f}, KL={kl_loss:.4f}")
        
        logger.info("Variational autoencoder training completed")


class VAETrainer(tf.keras.Model):
    """Custom VAE training implementation"""
    
    def __init__(self, encoder, decoder, **kwargs):
        super(VAETrainer, self).__init__(**kwargs)
        self.encoder = encoder
        self.decoder = decoder
        self.total_loss_tracker = tf.keras.metrics.Mean(name="total_loss")
        self.reconstruction_loss_tracker = tf.keras.metrics.Mean(name="reconstruction_loss")
        self.kl_loss_tracker = tf.keras.metrics.Mean(name="kl_loss")
    
    @property
    def metrics(self):
        return [self.total_loss_tracker, self.reconstruction_loss_tracker, self.kl_loss_tracker]
    
    def train_step(self, data):
        with tf.GradientTape() as tape:
            z_mean, z_log_var, z = self.encoder(data)
            reconstruction = self.decoder(z)
            
            # Reconstruction loss
            reconstruction_loss = tf.reduce_mean(
                tf.reduce_sum(tf.keras.losses.binary_crossentropy(data, reconstruction), axis=(1, 2))
            )
            
            # KL divergence loss
            kl_loss = -0.5 * (1 + z_log_var - tf.square(z_mean) - tf.exp(z_log_var))
            kl_loss = tf.reduce_mean(tf.reduce_sum(kl_loss, axis=1))
            
            total_loss = reconstruction_loss + kl_loss
        
        gradients = tape.gradient(total_loss, self.trainable_weights)
        self.optimizer.apply_gradients(zip(gradients, self.trainable_weights))
        
        self.total_loss_tracker.update_state(total_loss)
        self.reconstruction_loss_tracker.update_state(reconstruction_loss)
        self.kl_loss_tracker.update_state(kl_loss)
        
        return {
            "loss": self.total_loss_tracker.result(),
            "reconstruction_loss": self.reconstruction_loss_tracker.result(),
            "kl_loss": self.kl_loss_tracker.result(),
        }
    
    def call(self, inputs):
        z_mean, z_log_var, z = self.encoder(inputs)
        return self.decoder(z)


class GenerationVisualizer:
    """Handles visualization of generated samples"""
    
    @staticmethod
    def generate_random_samples(decoder: models.Model, latent_dim: int, num_samples: int = 5) -> np.ndarray:
        """Generate samples from random latent vectors"""
        random_vectors = np.random.normal(loc=5.0, scale=1.0, size=(num_samples, latent_dim))
        generated = decoder.predict(random_vectors, verbose=0)
        return generated.reshape(num_samples, 28, 28)
    
    @staticmethod
    def plot_generated_samples(generated_images: np.ndarray, title: str):
        """Display generated image samples"""
        num_samples = generated_images.shape[0]
        
        plt.figure(figsize=(15, 3))
        for i in range(num_samples):
            plt.subplot(1, num_samples, i + 1)
            plt.imshow(generated_images[i], cmap='gray')
            plt.axis('off')
            plt.title(f"Sample {i + 1}")
        
        plt.suptitle(title, fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.show()


class ModelComparator:
    """Orchestrates training and comparison of different autoencoder variants"""
    
    def __init__(self, config: TrainingConfig):
        self.config = config
        self.models = {}
        self.results = {}
    
    def run_comprehensive_comparison(self):
        """Execute complete comparison study"""
        logger.info("Starting comprehensive autoencoder comparison")
        
        # Load data
        train_data, test_data = DataHandler.load_and_normalize_mnist()
        
        # Initialize models
        self.models = {
            'standard': StandardAutoencoder(self.config),
            'denoising': DenoisingAutoencoder(self.config),
            'variational': VariationalAutoencoder(self.config)
        }
        
        # Train all models
        for name, model in self.models.items():
            logger.info(f"Training {name} autoencoder...")
            model.train_model(train_data, test_data)
            
            # Evaluate reconstruction performance
            if hasattr(model, 'model') and model.model is not None:
                test_loss = model.evaluate_reconstruction(test_data)
                self.results[name] = {'test_loss': test_loss}
                logger.info(f"{name.capitalize()} autoencoder test loss: {test_loss:.4f}")
        
        # Generate and visualize samples
        self._visualize_generations()
        self._print_comparison_summary()
    
    def _visualize_generations(self):
        """Generate and display samples from all models"""
        logger.info("Generating sample reconstructions...")
        
        for name, model in self.models.items():
            if model.decoder is not None:
                generated_samples = GenerationVisualizer.generate_random_samples(
                    model.decoder, self.config.latent_dimensions
                )
                GenerationVisualizer.plot_generated_samples(
                    generated_samples, f"{name.capitalize()} Autoencoder Generated Images"
                )
    
    def _print_comparison_summary(self):
        """Print comparison results summary"""
        logger.info("\n=== Model Comparison Summary ===")
        for name, metrics in self.results.items():
            logger.info(f"{name.capitalize()}: Test Loss = {metrics['test_loss']:.4f}")


def main():
    """Execute the complete reconstruction model comparison"""
    print("=== Generative Model Reconstruction Analysis ===\n")
    
    # Configuration
    config = TrainingConfig(
        latent_dimensions=64,
        training_epochs=10,
        batch_size=128,
        noise_factor=0.5,
        learning_rate=0.001
    )
    
    # Run comparison
    comparator = ModelComparator(config)
    comparator.run_comprehensive_comparison()
    
    print("\nAnalysis complete! Check the generated visualizations for quality comparison.")


if __name__ == "__main__":
    main()