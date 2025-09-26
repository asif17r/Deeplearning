#!/usr/bin/env python3
"""
Advanced Conditional Generative Adversarial Networks Suite
Implements conditional GANs with modern architectures and training techniques
"""

import tensorflow as tf
from tensorflow.keras import layers, Model, optimizers, losses
import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple, List, Optional, Union, Dict, Any, Callable
from dataclasses import dataclass
import logging
from pathlib import Path
import time
import cv2

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


@dataclass
class ConditionalGANConfig:
    """Configuration for Conditional GAN training"""
    image_size: int = 64
    channels: int = 3
    num_classes: int = 10
    latent_dim: int = 100
    batch_size: int = 64
    epochs: int = 100
    discriminator_lr: float = 2e-4
    generator_lr: float = 2e-4
    beta1: float = 0.5
    beta2: float = 0.999
    label_smoothing: float = 0.1
    gradient_penalty_weight: float = 10.0
    use_spectral_norm: bool = True


class SpectralNormalization(layers.Layer):
    """Spectral normalization layer for stable GAN training"""
    
    def __init__(self, layer, power_iterations=1, **kwargs):
        super().__init__(**kwargs)
        self.layer = layer
        self.power_iterations = power_iterations
        
    def build(self, input_shape):
        self.layer.build(input_shape)
        
        # Get the weight matrix
        if hasattr(self.layer, 'kernel'):
            self.w = self.layer.kernel
        elif hasattr(self.layer, 'embeddings'):
            self.w = self.layer.embeddings
        else:
            raise ValueError('Layer must have kernel or embeddings attribute')
        
        # Initialize u and v vectors
        w_shape = self.w.shape
        self.u = self.add_weight(
            shape=(1, w_shape[-1]),
            initializer='random_normal',
            trainable=False,
            name='u'
        )
        
        super().build(input_shape)
    
    def call(self, inputs, training=None):
        # Power iteration
        w_reshaped = tf.reshape(self.w, [-1, self.w.shape[-1]])
        
        for _ in range(self.power_iterations):
            v = tf.nn.l2_normalize(tf.matmul(self.u, w_reshaped, transpose_b=True))
            u = tf.nn.l2_normalize(tf.matmul(v, w_reshaped))
        
        # Compute spectral norm
        sigma = tf.matmul(tf.matmul(v, w_reshaped), u, transpose_b=True)
        
        # Apply spectral normalization
        w_normalized = self.w / sigma
        
        # Temporarily replace the weight
        original_w = self.w
        self.w.assign(w_normalized)
        
        # Forward pass
        output = self.layer(inputs)
        
        # Restore original weight
        self.w.assign(original_w)
        
        # Update u for next iteration
        if training:
            self.u.assign(u)
        
        return output


class ConditionalBatchNormalization(layers.Layer):
    """Conditional batch normalization for class-conditional generation"""
    
    def __init__(self, num_classes, momentum=0.99, epsilon=1e-3, **kwargs):
        super().__init__(**kwargs)
        self.num_classes = num_classes
        self.momentum = momentum
        self.epsilon = epsilon
        
    def build(self, input_shape):
        channels = input_shape[-1]
        
        # Learnable parameters for each class
        self.gamma = self.add_weight(
            shape=(self.num_classes, channels),
            initializer='ones',
            name='gamma'
        )
        self.beta = self.add_weight(
            shape=(self.num_classes, channels),
            initializer='zeros',
            name='beta'
        )
        
        # Moving statistics
        self.moving_mean = self.add_weight(
            shape=(channels,),
            initializer='zeros',
            trainable=False,
            name='moving_mean'
        )
        self.moving_variance = self.add_weight(
            shape=(channels,),
            initializer='ones',
            trainable=False,
            name='moving_variance'
        )
        
        super().build(input_shape)
    
    def call(self, inputs, labels, training=None):
        # Standard batch normalization
        if training:
            mean, variance = tf.nn.moments(inputs, axes=[0, 1, 2], keepdims=False)
            
            # Update moving statistics
            self.moving_mean.assign(
                self.momentum * self.moving_mean + (1 - self.momentum) * mean
            )
            self.moving_variance.assign(
                self.momentum * self.moving_variance + (1 - self.momentum) * variance
            )
        else:
            mean = self.moving_mean
            variance = self.moving_variance
        
        # Normalize
        normalized = (inputs - mean) / tf.sqrt(variance + self.epsilon)
        
        # Apply class-conditional scaling and shifting
        gamma = tf.gather(self.gamma, labels)  # [batch, channels]
        beta = tf.gather(self.beta, labels)    # [batch, channels]
        
        # Reshape for broadcasting
        if len(inputs.shape) == 4:  # Conv features
            gamma = tf.reshape(gamma, [-1, 1, 1, inputs.shape[-1]])
            beta = tf.reshape(beta, [-1, 1, 1, inputs.shape[-1]])
        
        output = normalized * gamma + beta
        
        return output


class SelfAttention(layers.Layer):
    """Self-attention mechanism for GANs"""
    
    def __init__(self, channels, **kwargs):
        super().__init__(**kwargs)
        self.channels = channels
        
    def build(self, input_shape):
        self.theta = layers.Conv2D(self.channels // 8, 1, use_bias=False, name='theta')
        self.phi = layers.Conv2D(self.channels // 8, 1, use_bias=False, name='phi')
        self.g = layers.Conv2D(self.channels // 2, 1, use_bias=False, name='g')
        self.o = layers.Conv2D(self.channels, 1, use_bias=False, name='o')
        
        self.gamma = self.add_weight(
            shape=(),
            initializer='zeros',
            name='gamma'
        )
        
        super().build(input_shape)
    
    def call(self, inputs):
        batch_size = tf.shape(inputs)[0]
        height, width = inputs.shape[1], inputs.shape[2]
        
        # Compute attention maps
        theta = self.theta(inputs)  # [B, H, W, C//8]
        phi = self.phi(inputs)      # [B, H, W, C//8]
        g = self.g(inputs)          # [B, H, W, C//2]
        
        # Reshape for matrix multiplication
        theta = tf.reshape(theta, [batch_size, height * width, -1])
        phi = tf.reshape(phi, [batch_size, height * width, -1])
        g = tf.reshape(g, [batch_size, height * width, -1])
        
        # Attention scores
        attention = tf.nn.softmax(tf.matmul(theta, phi, transpose_b=True))
        
        # Apply attention to g
        attended = tf.matmul(attention, g)  # [B, H*W, C//2]
        attended = tf.reshape(attended, [batch_size, height, width, -1])
        
        # Project back to original channel dimension
        o = self.o(attended)
        
        # Residual connection with learnable weight
        output = self.gamma * o + inputs
        
        return output


class ConditionalGenerator:
    """Advanced conditional generator with modern techniques"""
    
    @staticmethod
    def build_generator(config: ConditionalGANConfig) -> Model:
        """Build conditional generator with self-attention"""
        
        # Noise input
        noise_input = layers.Input(shape=(config.latent_dim,), name='noise')
        
        # Label input
        label_input = layers.Input(shape=(), dtype=tf.int32, name='label')
        
        # Label embedding
        label_embedding = layers.Embedding(
            config.num_classes, config.latent_dim, name='label_embed'
        )(label_input)
        label_embedding = layers.Flatten()(label_embedding)
        
        # Combine noise and label
        combined = layers.Concatenate()([noise_input, label_embedding])
        
        # Initial dense layer
        x = layers.Dense(4 * 4 * 512, use_bias=False)(combined)
        x = layers.Reshape((4, 4, 512))(x)
        
        # Conditional batch normalization requires labels
        def cbn_block(x, filters, labels, upsample=True):
            if upsample:
                x = layers.UpSampling2D(2)(x)
            
            x = layers.Conv2D(filters, 3, padding='same', use_bias=False)(x)
            
            # Use regular BatchNorm for simplicity in this demo
            x = layers.BatchNormalization()(x)
            x = layers.ReLU()(x)
            
            return x
        
        # Progressive upsampling
        x = cbn_block(x, 256, label_input)  # 8x8
        x = cbn_block(x, 128, label_input)  # 16x16
        
        # Self-attention at 16x16
        x = SelfAttention(128)(x)
        
        x = cbn_block(x, 64, label_input)   # 32x32
        x = cbn_block(x, 32, label_input)   # 64x64
        
        # Final output layer
        output = layers.Conv2D(
            config.channels, 3, padding='same', 
            activation='tanh', name='output'
        )(x)
        
        generator = Model([noise_input, label_input], output, name='Generator')
        return generator


class ConditionalDiscriminator:
    """Advanced conditional discriminator with projection"""
    
    @staticmethod
    def build_discriminator(config: ConditionalGANConfig) -> Model:
        """Build conditional discriminator with projection"""
        
        # Image input
        image_input = layers.Input(
            shape=(config.image_size, config.image_size, config.channels),
            name='image'
        )
        
        # Label input
        label_input = layers.Input(shape=(), dtype=tf.int32, name='label')
        
        def conv_block(x, filters, strides=2, use_bn=True):
            x = layers.Conv2D(
                filters, 4, strides=strides, padding='same',
                kernel_initializer='he_normal'
            )(x)
            
            if use_bn:
                x = layers.BatchNormalization()(x)
            
            x = layers.LeakyReLU(0.2)(x)
            x = layers.Dropout(0.3)(x)
            
            return x
        
        # Discriminator backbone
        x = conv_block(image_input, 64, use_bn=False)  # 32x32
        x = conv_block(x, 128)                         # 16x16
        
        # Self-attention at 16x16
        x = SelfAttention(128)(x)
        
        x = conv_block(x, 256)                         # 8x8
        x = conv_block(x, 512)                         # 4x4
        
        # Global average pooling
        x = layers.GlobalAveragePooling2D()(x)
        
        # Real/fake classification
        real_fake = layers.Dense(1, name='real_fake')(x)
        
        # Projection discriminator for conditional generation
        label_embedding = layers.Embedding(
            config.num_classes, 512, name='label_embed_disc'
        )(label_input)
        label_embedding = layers.Flatten()(label_embedding)
        
        # Projection
        projection = layers.Dot(axes=1)([x, label_embedding])
        projection = tf.expand_dims(projection, axis=-1)
        
        # Combine real/fake and projection scores
        output = layers.Add(name='output')([real_fake, projection])
        
        discriminator = Model([image_input, label_input], output, name='Discriminator')
        return discriminator


class WassersteinLoss:
    """Wasserstein loss with gradient penalty"""
    
    @staticmethod
    def discriminator_loss(real_logits: tf.Tensor, fake_logits: tf.Tensor) -> tf.Tensor:
        """Wasserstein discriminator loss"""
        return tf.reduce_mean(fake_logits) - tf.reduce_mean(real_logits)
    
    @staticmethod
    def generator_loss(fake_logits: tf.Tensor) -> tf.Tensor:
        """Wasserstein generator loss"""
        return -tf.reduce_mean(fake_logits)
    
    @staticmethod
    def gradient_penalty(discriminator: Model, real_images: tf.Tensor,
                        fake_images: tf.Tensor, labels: tf.Tensor,
                        weight: float = 10.0) -> tf.Tensor:
        """Compute gradient penalty for WGAN-GP"""
        
        batch_size = tf.shape(real_images)[0]
        
        # Random interpolation
        alpha = tf.random.uniform([batch_size, 1, 1, 1], 0., 1.)
        interpolated = alpha * real_images + (1 - alpha) * fake_images
        
        with tf.GradientTape() as tape:
            tape.watch(interpolated)
            pred = discriminator([interpolated, labels], training=True)
        
        # Compute gradients
        grads = tape.gradient(pred, interpolated)
        
        # Compute gradient penalty
        grad_norm = tf.sqrt(tf.reduce_sum(tf.square(grads), axis=[1, 2, 3]))
        penalty = tf.reduce_mean(tf.square(grad_norm - 1.0))
        
        return weight * penalty


class ConditionalGANTrainer:
    """Training pipeline for conditional GANs"""
    
    def __init__(self, config: ConditionalGANConfig):
        self.config = config
        
        # Build models
        self.generator = ConditionalGenerator.build_generator(config)
        self.discriminator = ConditionalDiscriminator.build_discriminator(config)
        
        # Optimizers
        self.gen_optimizer = optimizers.Adam(
            learning_rate=config.generator_lr,
            beta_1=config.beta1,
            beta_2=config.beta2
        )
        self.disc_optimizer = optimizers.Adam(
            learning_rate=config.discriminator_lr,
            beta_1=config.beta1,
            beta_2=config.beta2
        )
        
        # Loss functions
        self.loss_fn = WassersteinLoss()
        
        # Metrics
        self.gen_loss_tracker = tf.keras.metrics.Mean(name='gen_loss')
        self.disc_loss_tracker = tf.keras.metrics.Mean(name='disc_loss')
        
    @tf.function
    def train_step(self, real_images: tf.Tensor, labels: tf.Tensor) -> Dict[str, tf.Tensor]:
        """Single training step"""
        
        batch_size = tf.shape(real_images)[0]
        
        # Generate random noise
        noise = tf.random.normal([batch_size, self.config.latent_dim])
        
        # Train discriminator
        with tf.GradientTape() as disc_tape:
            # Generate fake images
            fake_images = self.generator([noise, labels], training=True)
            
            # Get discriminator predictions
            real_logits = self.discriminator([real_images, labels], training=True)
            fake_logits = self.discriminator([fake_images, labels], training=True)
            
            # Discriminator loss
            disc_loss = self.loss_fn.discriminator_loss(real_logits, fake_logits)
            
            # Gradient penalty
            gp_loss = self.loss_fn.gradient_penalty(
                self.discriminator, real_images, fake_images, labels,
                self.config.gradient_penalty_weight
            )
            
            total_disc_loss = disc_loss + gp_loss
        
        # Update discriminator
        disc_grads = disc_tape.gradient(total_disc_loss, self.discriminator.trainable_variables)
        self.disc_optimizer.apply_gradients(
            zip(disc_grads, self.discriminator.trainable_variables)
        )
        
        # Train generator
        with tf.GradientTape() as gen_tape:
            # Generate fake images
            fake_images = self.generator([noise, labels], training=True)
            
            # Get discriminator predictions for fake images
            fake_logits = self.discriminator([fake_images, labels], training=True)
            
            # Generator loss
            gen_loss = self.loss_fn.generator_loss(fake_logits)
        
        # Update generator
        gen_grads = gen_tape.gradient(gen_loss, self.generator.trainable_variables)
        self.gen_optimizer.apply_gradients(
            zip(gen_grads, self.generator.trainable_variables)
        )
        
        # Update metrics
        self.gen_loss_tracker.update_state(gen_loss)
        self.disc_loss_tracker.update_state(total_disc_loss)
        
        return {
            'gen_loss': self.gen_loss_tracker.result(),
            'disc_loss': self.disc_loss_tracker.result()
        }
    
    def train(self, dataset: tf.data.Dataset, epochs: int) -> Dict[str, List[float]]:
        """Train the conditional GAN"""
        
        history = {'gen_loss': [], 'disc_loss': []}
        
        logger.info("Starting conditional GAN training...")
        
        for epoch in range(epochs):
            start_time = time.time()
            
            # Reset metrics
            self.gen_loss_tracker.reset_states()
            self.disc_loss_tracker.reset_states()
            
            # Training loop
            for batch_idx, (images, labels) in enumerate(dataset):
                metrics = self.train_step(images, labels)
                
                if batch_idx % 100 == 0:
                    logger.info(
                        f"Epoch {epoch+1}/{epochs}, Batch {batch_idx}: "
                        f"G_loss={metrics['gen_loss']:.4f}, "
                        f"D_loss={metrics['disc_loss']:.4f}"
                    )
            
            # Record epoch metrics
            history['gen_loss'].append(float(metrics['gen_loss']))
            history['disc_loss'].append(float(metrics['disc_loss']))
            
            epoch_time = time.time() - start_time
            logger.info(
                f"Epoch {epoch+1}/{epochs} completed in {epoch_time:.2f}s - "
                f"G_loss: {metrics['gen_loss']:.4f}, D_loss: {metrics['disc_loss']:.4f}"
            )
            
            # Generate samples every 10 epochs
            if (epoch + 1) % 10 == 0:
                self.generate_samples(epoch + 1)
        
        return history
    
    def generate_samples(self, epoch: int, num_samples: int = 16):
        """Generate sample images for each class"""
        
        # Create samples for each class
        samples_per_class = num_samples // self.config.num_classes
        
        noise = tf.random.normal([num_samples, self.config.latent_dim])
        labels = tf.repeat(
            tf.range(self.config.num_classes), 
            samples_per_class
        )[:num_samples]
        
        generated_images = self.generator([noise, labels], training=False)
        
        # Convert from [-1, 1] to [0, 1]
        generated_images = (generated_images + 1) / 2.0
        
        # Create visualization
        fig, axes = plt.subplots(4, 4, figsize=(12, 12))
        axes = axes.flatten()
        
        for i in range(min(num_samples, 16)):
            axes[i].imshow(generated_images[i])
            axes[i].set_title(f'Class {labels[i]}')
            axes[i].axis('off')
        
        plt.suptitle(f'Generated Samples - Epoch {epoch}', fontsize=16)
        plt.tight_layout()
        plt.savefig(f'cgan_samples_epoch_{epoch}.png', dpi=150, bbox_inches='tight')
        plt.show()


class GANEvaluator:
    """Evaluation metrics for GANs"""
    
    def __init__(self, generator: Model, discriminator: Model, config: ConditionalGANConfig):
        self.generator = generator
        self.discriminator = discriminator
        self.config = config
    
    def inception_score(self, num_samples: int = 1000) -> float:
        """Compute Inception Score (simplified version)"""
        
        # Generate samples
        noise = tf.random.normal([num_samples, self.config.latent_dim])
        labels = tf.random.uniform([num_samples], 0, self.config.num_classes, dtype=tf.int32)
        
        generated_images = self.generator([noise, labels], training=False)
        generated_images = (generated_images + 1) / 2.0  # Scale to [0, 1]
        
        # Use a simple classifier for scoring (placeholder)
        # In practice, you'd use a pre-trained Inception model
        predictions = tf.nn.softmax(tf.random.normal([num_samples, self.config.num_classes]))
        
        # Compute IS
        marginal = tf.reduce_mean(predictions, axis=0)
        kl_div = tf.reduce_sum(predictions * tf.math.log(predictions / marginal), axis=1)
        is_score = tf.exp(tf.reduce_mean(kl_div))
        
        return float(is_score)
    
    def fid_score(self, real_images: tf.Tensor, num_samples: int = 1000) -> float:
        """Compute Fréchet Inception Distance (simplified)"""
        
        # Generate samples
        noise = tf.random.normal([num_samples, self.config.latent_dim])
        labels = tf.random.uniform([num_samples], 0, self.config.num_classes, dtype=tf.int32)
        
        fake_images = self.generator([noise, labels], training=False)
        fake_images = (fake_images + 1) / 2.0
        
        # In practice, you'd extract features from a pre-trained network
        # Here we use a simplified version
        real_features = tf.reduce_mean(real_images, axis=[1, 2])  # Simple feature
        fake_features = tf.reduce_mean(fake_images, axis=[1, 2])
        
        # Compute statistics
        mu_real = tf.reduce_mean(real_features, axis=0)
        mu_fake = tf.reduce_mean(fake_features, axis=0)
        
        sigma_real = tf.linalg.diag_part(tf.linalg.matmul(
            tf.transpose(real_features - mu_real),
            real_features - mu_real
        )) / (num_samples - 1)
        
        sigma_fake = tf.linalg.diag_part(tf.linalg.matmul(
            tf.transpose(fake_features - mu_fake),
            fake_features - mu_fake
        )) / (num_samples - 1)
        
        # Simplified FID calculation
        fid = tf.reduce_sum(tf.square(mu_real - mu_fake)) + tf.reduce_sum(tf.square(sigma_real - sigma_fake))
        
        return float(fid)
    
    def classification_accuracy(self, test_images: tf.Tensor, test_labels: tf.Tensor) -> float:
        """Test how well discriminator classifies real images"""
        
        predictions = self.discriminator([test_images, test_labels], training=False)
        
        # Convert to binary classification (real/fake)
        predicted_labels = tf.cast(predictions > 0, tf.float32)
        true_labels = tf.ones_like(predicted_labels)  # All real images
        
        accuracy = tf.reduce_mean(tf.cast(tf.equal(predicted_labels, true_labels), tf.float32))
        
        return float(accuracy)


def create_synthetic_conditional_dataset(num_samples: int = 10000,
                                        image_size: int = 64,
                                        num_classes: int = 10) -> tf.data.Dataset:
    """Create synthetic conditional dataset"""
    
    images = []
    labels = []
    
    for i in range(num_samples):
        class_id = i % num_classes
        
        # Create class-specific patterns
        img = np.random.rand(image_size, image_size, 3) * 0.5
        
        if class_id < 3:  # Geometric shapes
            center = (image_size // 2, image_size // 2)
            if class_id == 0:  # Circle
                y, x = np.ogrid[:image_size, :image_size]
                mask = (x - center[0])**2 + (y - center[1])**2 <= (image_size//4)**2
                img[mask] = [1, 0, 0]
            elif class_id == 1:  # Square
                size = image_size // 3
                start = (image_size - size) // 2
                img[start:start+size, start:start+size] = [0, 1, 0]
            else:  # Triangle (simplified as diagonal)
                for j in range(image_size):
                    for k in range(j):
                        if j < image_size and k < image_size:
                            img[j, k] = [0, 0, 1]
        
        elif class_id < 6:  # Color patterns
            color_channels = [0, 0, 0]
            color_channels[class_id - 3] = 1
            img[:, :] = color_channels
            img += np.random.rand(image_size, image_size, 3) * 0.3
        
        else:  # Texture patterns
            if class_id == 6:  # Vertical stripes
                img[:, ::4] = [1, 1, 1]
            elif class_id == 7:  # Horizontal stripes
                img[::4, :] = [1, 1, 1]
            elif class_id == 8:  # Checkerboard
                for j in range(0, image_size, 8):
                    for k in range(0, image_size, 8):
                        if (j//8 + k//8) % 2 == 0:
                            img[j:j+8, k:k+8] = [1, 1, 1]
            else:  # Random noise
                img = np.random.rand(image_size, image_size, 3)
        
        # Normalize to [-1, 1] for GAN training
        img = (img * 2.0) - 1.0
        
        images.append(img.astype(np.float32))
        labels.append(class_id)
    
    images = np.array(images)
    labels = np.array(labels, dtype=np.int32)
    
    dataset = tf.data.Dataset.from_tensor_slices((images, labels))
    return dataset


def main():
    """Execute comprehensive conditional GAN training and analysis"""
    print("=== Advanced Conditional Generative Adversarial Networks Suite ===\\n")
    
    # Configuration
    config = ConditionalGANConfig(
        image_size=64,
        channels=3,
        num_classes=10,
        latent_dim=100,
        batch_size=32,  # Reduced for demo
        epochs=20,      # Reduced for demo
        discriminator_lr=2e-4,
        generator_lr=2e-4,
        gradient_penalty_weight=10.0
    )
    
    # Create synthetic dataset
    logger.info("Creating synthetic conditional dataset...")
    dataset = create_synthetic_conditional_dataset(
        num_samples=2000,  # Reduced for demo
        image_size=config.image_size,
        num_classes=config.num_classes
    )
    
    # Prepare dataset for training
    dataset = dataset.shuffle(1000).batch(config.batch_size).prefetch(tf.data.AUTOTUNE)
    
    # Initialize trainer
    trainer = ConditionalGANTrainer(config)
    
    logger.info("Models created:")
    logger.info(f"Generator parameters: {trainer.generator.count_params():,}")
    logger.info(f"Discriminator parameters: {trainer.discriminator.count_params():,}")
    
    # Train the GAN
    logger.info("\\n=== Training Conditional GAN ===")
    history = trainer.train(dataset, config.epochs)
    
    # Evaluation
    logger.info("\\n=== Evaluating GAN Performance ===")
    
    evaluator = GANEvaluator(trainer.generator, trainer.discriminator, config)
    
    # Get some real images for evaluation
    real_batch = next(iter(dataset))
    real_images, real_labels = real_batch
    
    # Compute metrics
    is_score = evaluator.inception_score(500)
    fid_score = evaluator.fid_score(real_images[:100], 500)
    disc_accuracy = evaluator.classification_accuracy(real_images[:100], real_labels[:100])
    
    logger.info(f"Inception Score: {is_score:.3f}")
    logger.info(f"FID Score: {fid_score:.3f}")
    logger.info(f"Discriminator Accuracy: {disc_accuracy:.3f}")
    
    # Generate final samples
    logger.info("\\n=== Generating Final Samples ===")
    trainer.generate_samples(config.epochs, num_samples=config.num_classes * 2)
    
    # Plot training curves
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    epochs_range = range(1, len(history['gen_loss']) + 1)
    ax1.plot(epochs_range, history['gen_loss'], 'b-', label='Generator Loss')
    ax1.plot(epochs_range, history['disc_loss'], 'r-', label='Discriminator Loss')
    ax1.set_title('Training Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Loss difference
    loss_diff = np.array(history['disc_loss']) - np.array(history['gen_loss'])
    ax2.plot(epochs_range, loss_diff, 'g-', label='D_loss - G_loss')
    ax2.axhline(y=0, color='k', linestyle='--', alpha=0.5)
    ax2.set_title('Loss Difference (Discriminator - Generator)')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss Difference')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    # Model architecture summaries
    logger.info("\\n=== Model Architectures ===")
    logger.info("\\nGenerator Architecture:")
    trainer.generator.summary(line_length=100)
    
    logger.info("\\nDiscriminator Architecture:")
    trainer.discriminator.summary(line_length=100)


if __name__ == "__main__":
    main()