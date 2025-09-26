#!/usr/bin/env python3
"""
Comprehensive CycleGAN Implementation Suite
Domain translation with cycle-consistency and advanced stability techniques
"""

import tensorflow as tf
from tensorflow.keras import layers, Model, optimizers, losses, callbacks
import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple, List, Optional, Union, Dict, Any, Callable
from dataclasses import dataclass
import logging
import time
import cv2
from pathlib import Path
import random

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


@dataclass
class CycleGANConfig:
    """Configuration for CycleGAN training"""
    image_size: int = 256
    channels: int = 3
    batch_size: int = 8
    epochs: int = 200
    generator_lr: float = 2e-4
    discriminator_lr: float = 2e-4
    beta1: float = 0.5
    beta2: float = 0.999
    cycle_loss_weight: float = 10.0
    identity_loss_weight: float = 5.0
    use_identity_loss: bool = True
    use_lsgan: bool = True
    buffer_size: int = 50
    use_attention: bool = True
    use_spectral_norm: bool = True


class SpectralNormalization(layers.Layer):
    """Spectral normalization for training stability"""
    
    def __init__(self, layer, iteration=1, eps=1e-12, training=True, **kwargs):
        super().__init__(**kwargs)
        self.layer = layer
        self.iteration = iteration
        self.eps = eps
        self.do_power_iteration = training
        
    def build(self, input_shape):
        self.layer.build(input_shape)
        
        w = self.layer.kernel
        w_shape = w.shape.as_list()
        
        # Flatten the weight matrix
        w_mat = tf.reshape(w, [-1, w_shape[-1]])
        
        # Initialize u and v vectors
        self.u = self.add_weight(
            shape=[1, w_mat.shape[-1]],
            initializer='random_normal',
            trainable=False,
            name='u'
        )
        
        super().build(input_shape)
    
    @tf.function
    def call(self, inputs):
        w = self.layer.kernel
        w_shape = w.shape.as_list()
        w_mat = tf.reshape(w, [-1, w_shape[-1]])
        
        # Power iteration
        if self.do_power_iteration:
            for _ in range(self.iteration):
                v = tf.nn.l2_normalize(tf.matmul(self.u, w_mat, transpose_b=True), eps=self.eps)
                u = tf.nn.l2_normalize(tf.matmul(v, w_mat), eps=self.eps)
            
            self.u.assign(u)
        
        # Compute spectral norm
        u = self.u
        v = tf.nn.l2_normalize(tf.matmul(u, w_mat, transpose_b=True), eps=self.eps)
        
        sigma = tf.matmul(tf.matmul(v, w_mat), u, transpose_b=True)
        
        # Normalize weights
        w_normalized = w / sigma
        self.layer.kernel = w_normalized
        
        return self.layer(inputs)


class ReflectionPadding2D(layers.Layer):
    """Reflection padding for better border handling"""
    
    def __init__(self, padding=(1, 1), **kwargs):
        super().__init__(**kwargs)
        self.padding = padding if isinstance(padding, tuple) else (padding, padding)
    
    def call(self, x):
        pad_top, pad_bottom = self.padding
        pad_left, pad_right = self.padding
        
        padded = tf.pad(x, [[0, 0], [pad_top, pad_bottom], [pad_left, pad_right], [0, 0]], 'REFLECT')
        return padded


class InstanceNormalization(layers.Layer):
    """Instance normalization for style consistency"""
    
    def __init__(self, epsilon=1e-5, **kwargs):
        super().__init__(**kwargs)
        self.epsilon = epsilon
        
    def build(self, input_shape):
        channels = input_shape[-1]
        
        self.scale = self.add_weight(
            shape=(channels,),
            initializer='ones',
            trainable=True,
            name='scale'
        )
        self.offset = self.add_weight(
            shape=(channels,),
            initializer='zeros',
            trainable=True,
            name='offset'
        )
        
        super().build(input_shape)
    
    def call(self, inputs):
        mean, variance = tf.nn.moments(inputs, axes=[1, 2], keepdims=True)
        normalized = (inputs - mean) / tf.sqrt(variance + self.epsilon)
        
        return normalized * self.scale + self.offset


class SelfAttentionModule(layers.Layer):
    """Self-attention for spatial consistency"""
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        
    def build(self, input_shape):
        channels = input_shape[-1]
        
        self.query_conv = layers.Conv2D(channels // 8, 1, use_bias=False)
        self.key_conv = layers.Conv2D(channels // 8, 1, use_bias=False)
        self.value_conv = layers.Conv2D(channels // 2, 1, use_bias=False)
        self.output_conv = layers.Conv2D(channels, 1, use_bias=False)
        
        self.gamma = self.add_weight(
            shape=(),
            initializer='zeros',
            trainable=True,
            name='attention_weight'
        )
        
        super().build(input_shape)
    
    def call(self, inputs):
        batch_size, height, width, channels = tf.shape(inputs)[0], tf.shape(inputs)[1], tf.shape(inputs)[2], tf.shape(inputs)[3]
        
        # Compute query, key, value
        query = self.query_conv(inputs)  # [B, H, W, C//8]
        key = self.key_conv(inputs)      # [B, H, W, C//8]
        value = self.value_conv(inputs)  # [B, H, W, C//2]
        
        # Reshape for attention computation
        query = tf.reshape(query, [batch_size, height * width, channels // 8])
        key = tf.reshape(key, [batch_size, height * width, channels // 8])
        value = tf.reshape(value, [batch_size, height * width, channels // 2])
        
        # Attention weights
        attention = tf.nn.softmax(tf.matmul(query, key, transpose_b=True), axis=-1)
        
        # Apply attention
        attended = tf.matmul(attention, value)  # [B, H*W, C//2]
        attended = tf.reshape(attended, [batch_size, height, width, channels // 2])
        
        # Final projection
        output = self.output_conv(attended)
        
        # Residual connection
        return self.gamma * output + inputs


class ResidualBlock(layers.Layer):
    """Enhanced residual block with normalization and attention"""
    
    def __init__(self, filters: int, use_attention: bool = False, **kwargs):
        super().__init__(**kwargs)
        self.filters = filters
        self.use_attention = use_attention
        
        self.reflection_pad1 = ReflectionPadding2D((1, 1))
        self.conv1 = layers.Conv2D(filters, 3, use_bias=False, kernel_initializer='he_normal')
        self.instance_norm1 = InstanceNormalization()
        
        self.reflection_pad2 = ReflectionPadding2D((1, 1))
        self.conv2 = layers.Conv2D(filters, 3, use_bias=False, kernel_initializer='he_normal')
        self.instance_norm2 = InstanceNormalization()
        
        if use_attention:
            self.attention = SelfAttentionModule()
    
    def call(self, inputs):
        x = self.reflection_pad1(inputs)
        x = self.conv1(x)
        x = self.instance_norm1(x)
        x = tf.nn.relu(x)
        
        x = self.reflection_pad2(x)
        x = self.conv2(x)
        x = self.instance_norm2(x)
        
        # Apply attention if enabled
        if self.use_attention:
            x = self.attention(x)
        
        # Residual connection
        return x + inputs


class CycleGenerator:
    """Advanced CycleGAN Generator with ResNet architecture"""
    
    @staticmethod
    def encoder_block(x, filters: int, strides: int = 2, use_spectral_norm: bool = True, name: str = ""):
        """Encoder block with downsampling"""
        
        conv = layers.Conv2D(
            filters, 4, strides=strides, padding='same',
            use_bias=False, kernel_initializer='he_normal',
            name=f'{name}_conv' if name else None
        )
        
        if use_spectral_norm:
            x = SpectralNormalization(conv)(x)
        else:
            x = conv(x)
            
        x = InstanceNormalization(name=f'{name}_norm' if name else None)(x)
        x = layers.LeakyReLU(0.2, name=f'{name}_leaky' if name else None)(x)
        
        return x
    
    @staticmethod
    def decoder_block(x, filters: int, strides: int = 2, use_dropout: bool = False, 
                     use_spectral_norm: bool = True, name: str = ""):
        """Decoder block with upsampling"""
        
        conv_transpose = layers.Conv2DTranspose(
            filters, 4, strides=strides, padding='same',
            use_bias=False, kernel_initializer='he_normal',
            name=f'{name}_deconv' if name else None
        )
        
        if use_spectral_norm:
            x = SpectralNormalization(conv_transpose)(x)
        else:
            x = conv_transpose(x)
            
        x = InstanceNormalization(name=f'{name}_norm' if name else None)(x)
        
        if use_dropout:
            x = layers.Dropout(0.5, name=f'{name}_dropout' if name else None)(x)
            
        x = tf.nn.relu(x)
        
        return x
    
    @classmethod
    def build_generator(cls, config: CycleGANConfig) -> Model:
        """Build ResNet-based generator"""
        
        inputs = layers.Input(
            shape=(config.image_size, config.image_size, config.channels),
            name='image_input'
        )
        
        # Initial convolution
        x = ReflectionPadding2D((3, 3))(inputs)
        x = layers.Conv2D(
            64, 7, use_bias=False, kernel_initializer='he_normal', name='initial_conv'
        )(x)
        x = InstanceNormalization(name='initial_norm')(x)
        x = tf.nn.relu(x)
        
        # Encoder (downsampling)
        x = cls.encoder_block(x, 128, name='encoder1', use_spectral_norm=config.use_spectral_norm)
        x = cls.encoder_block(x, 256, name='encoder2', use_spectral_norm=config.use_spectral_norm)
        
        # Residual blocks in the bottleneck
        num_residual_blocks = 9 if config.image_size >= 256 else 6
        
        for i in range(num_residual_blocks):
            use_attention = config.use_attention and i == num_residual_blocks // 2
            x = ResidualBlock(256, use_attention=use_attention, name=f'residual_{i+1}')(x)
        
        # Decoder (upsampling)
        x = cls.decoder_block(x, 128, name='decoder1', use_spectral_norm=config.use_spectral_norm)
        x = cls.decoder_block(x, 64, name='decoder2', use_spectral_norm=config.use_spectral_norm)
        
        # Final output layer
        x = ReflectionPadding2D((3, 3))(x)
        x = layers.Conv2D(
            config.channels, 7, activation='tanh', 
            kernel_initializer='he_normal', name='output_conv'
        )(x)
        
        generator = Model(inputs, x, name='CycleGenerator')
        return generator


class CycleDiscriminator:
    """Advanced CycleGAN Discriminator (PatchGAN)"""
    
    @staticmethod
    def discriminator_block(x, filters: int, strides: int = 2, 
                          use_bn: bool = True, use_spectral_norm: bool = True, name: str = ""):
        """Discriminator convolutional block"""
        
        conv = layers.Conv2D(
            filters, 4, strides=strides, padding='same',
            kernel_initializer='he_normal',
            name=f'{name}_conv' if name else None
        )
        
        if use_spectral_norm:
            x = SpectralNormalization(conv)(x)
        else:
            x = conv(x)
            
        if use_bn:
            x = layers.BatchNormalization(name=f'{name}_bn' if name else None)(x)
            
        x = layers.LeakyReLU(0.2, name=f'{name}_leaky' if name else None)(x)
        
        return x
    
    @classmethod
    def build_discriminator(cls, config: CycleGANConfig) -> Model:
        """Build PatchGAN discriminator"""
        
        inputs = layers.Input(
            shape=(config.image_size, config.image_size, config.channels),
            name='image_input'
        )
        
        # Progressive downsampling
        x = cls.discriminator_block(
            inputs, 64, use_bn=False, name='block1',
            use_spectral_norm=config.use_spectral_norm
        )
        x = cls.discriminator_block(
            x, 128, name='block2',
            use_spectral_norm=config.use_spectral_norm
        )
        x = cls.discriminator_block(
            x, 256, name='block3',
            use_spectral_norm=config.use_spectral_norm
        )
        
        # Optional additional layers for larger images
        if config.image_size >= 256:
            x = cls.discriminator_block(
                x, 512, strides=1, name='block4',
                use_spectral_norm=config.use_spectral_norm
            )
        
        # Final classification layer (PatchGAN output)
        x = layers.Conv2D(
            1, 4, strides=1, padding='same',
            kernel_initializer='he_normal', name='output_conv'
        )(x)
        
        discriminator = Model(inputs, x, name='CycleDiscriminator')
        return discriminator


class ImageBuffer:
    """Buffer for storing previously generated images to stabilize training"""
    
    def __init__(self, buffer_size: int = 50):
        self.buffer_size = buffer_size
        self.buffer = []
    
    def query(self, images: tf.Tensor) -> tf.Tensor:
        """Return images from buffer with probability 0.5"""
        
        if self.buffer_size == 0:
            return images
        
        return_images = []
        
        for image in images:
            image = tf.expand_dims(image, 0)
            
            if len(self.buffer) < self.buffer_size:
                self.buffer.append(image)
                return_images.append(image)
            else:
                if np.random.random() > 0.5:
                    # Return random image from buffer
                    random_idx = np.random.randint(0, len(self.buffer))
                    return_images.append(self.buffer[random_idx])
                    self.buffer[random_idx] = image
                else:
                    # Return current image
                    return_images.append(image)
        
        return tf.concat(return_images, axis=0)


class CycleLoss:
    """Advanced loss functions for CycleGAN"""
    
    @staticmethod
    def adversarial_loss(logits: tf.Tensor, is_real: bool, use_lsgan: bool = True) -> tf.Tensor:
        """Adversarial loss (LSGAN or standard)"""
        
        if use_lsgan:
            # Least squares loss
            if is_real:
                return tf.reduce_mean(tf.square(logits - 1.0))
            else:
                return tf.reduce_mean(tf.square(logits))
        else:
            # Standard GAN loss
            if is_real:
                return tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(
                    labels=tf.ones_like(logits), logits=logits
                ))
            else:
                return tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(
                    labels=tf.zeros_like(logits), logits=logits
                ))
    
    @staticmethod
    def cycle_consistency_loss(real_images: tf.Tensor, 
                             reconstructed_images: tf.Tensor) -> tf.Tensor:
        """Cycle consistency loss (L1)"""
        return tf.reduce_mean(tf.abs(real_images - reconstructed_images))
    
    @staticmethod
    def identity_loss(real_images: tf.Tensor, 
                     same_images: tf.Tensor) -> tf.Tensor:
        """Identity loss for color consistency"""
        return tf.reduce_mean(tf.abs(real_images - same_images))
    
    @staticmethod
    def perceptual_loss(real_images: tf.Tensor, 
                       generated_images: tf.Tensor,
                       feature_extractor: Model) -> tf.Tensor:
        """Perceptual loss using pre-trained VGG features"""
        
        real_features = feature_extractor(real_images)
        generated_features = feature_extractor(generated_images)
        
        return tf.reduce_mean(tf.square(real_features - generated_features))


class CycleGANTrainer:
    """Comprehensive CycleGAN training pipeline"""
    
    def __init__(self, config: CycleGANConfig):
        self.config = config
        
        # Build models
        self.gen_AB = CycleGenerator.build_generator(config)  # A -> B
        self.gen_BA = CycleGenerator.build_generator(config)  # B -> A
        self.disc_A = CycleDiscriminator.build_discriminator(config)
        self.disc_B = CycleDiscriminator.build_discriminator(config)
        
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
        self.loss_fn = CycleLoss()
        
        # Image buffers for training stability
        self.fake_A_buffer = ImageBuffer(config.buffer_size)
        self.fake_B_buffer = ImageBuffer(config.buffer_size)
        
        # Metrics
        self.gen_loss_tracker = tf.keras.metrics.Mean(name='gen_loss')
        self.disc_loss_tracker = tf.keras.metrics.Mean(name='disc_loss')
        self.cycle_loss_tracker = tf.keras.metrics.Mean(name='cycle_loss')
        self.identity_loss_tracker = tf.keras.metrics.Mean(name='identity_loss')
    
    @tf.function
    def train_step(self, real_A: tf.Tensor, real_B: tf.Tensor) -> Dict[str, tf.Tensor]:
        """Single training step for CycleGAN"""
        
        with tf.GradientTape(persistent=True) as tape:
            # Generate fake images
            fake_B = self.gen_AB(real_A, training=True)
            fake_A = self.gen_BA(real_B, training=True)
            
            # Cycle reconstruction
            reconstructed_A = self.gen_BA(fake_B, training=True)
            reconstructed_B = self.gen_AB(fake_A, training=True)
            
            # Identity mapping (optional)
            if self.config.use_identity_loss:
                identity_A = self.gen_BA(real_A, training=True)
                identity_B = self.gen_AB(real_B, training=True)
            
            # Discriminator predictions
            disc_real_A = self.disc_A(real_A, training=True)
            disc_real_B = self.disc_B(real_B, training=True)
            disc_fake_A = self.disc_A(fake_A, training=True)
            disc_fake_B = self.disc_B(fake_B, training=True)
            
            # Generator losses
            # Adversarial losses
            gen_AB_loss = self.loss_fn.adversarial_loss(
                disc_fake_B, is_real=True, use_lsgan=self.config.use_lsgan
            )
            gen_BA_loss = self.loss_fn.adversarial_loss(
                disc_fake_A, is_real=True, use_lsgan=self.config.use_lsgan
            )
            
            # Cycle consistency losses
            cycle_A_loss = self.loss_fn.cycle_consistency_loss(real_A, reconstructed_A)
            cycle_B_loss = self.loss_fn.cycle_consistency_loss(real_B, reconstructed_B)
            total_cycle_loss = cycle_A_loss + cycle_B_loss
            
            # Identity losses (optional)
            total_identity_loss = 0.0
            if self.config.use_identity_loss:
                identity_A_loss = self.loss_fn.identity_loss(real_A, identity_A)
                identity_B_loss = self.loss_fn.identity_loss(real_B, identity_B)
                total_identity_loss = identity_A_loss + identity_B_loss
            
            # Total generator loss
            total_gen_loss = (gen_AB_loss + gen_BA_loss + 
                            self.config.cycle_loss_weight * total_cycle_loss +
                            self.config.identity_loss_weight * total_identity_loss)
            
            # Discriminator losses
            disc_A_real_loss = self.loss_fn.adversarial_loss(
                disc_real_A, is_real=True, use_lsgan=self.config.use_lsgan
            )
            disc_A_fake_loss = self.loss_fn.adversarial_loss(
                disc_fake_A, is_real=False, use_lsgan=self.config.use_lsgan
            )
            disc_A_loss = (disc_A_real_loss + disc_A_fake_loss) * 0.5
            
            disc_B_real_loss = self.loss_fn.adversarial_loss(
                disc_real_B, is_real=True, use_lsgan=self.config.use_lsgan
            )
            disc_B_fake_loss = self.loss_fn.adversarial_loss(
                disc_fake_B, is_real=False, use_lsgan=self.config.use_lsgan
            )
            disc_B_loss = (disc_B_real_loss + disc_B_fake_loss) * 0.5
            
            total_disc_loss = disc_A_loss + disc_B_loss
        
        # Update generators
        gen_vars = self.gen_AB.trainable_variables + self.gen_BA.trainable_variables
        gen_grads = tape.gradient(total_gen_loss, gen_vars)
        self.gen_optimizer.apply_gradients(zip(gen_grads, gen_vars))
        
        # Update discriminators
        disc_A_grads = tape.gradient(disc_A_loss, self.disc_A.trainable_variables)
        disc_B_grads = tape.gradient(disc_B_loss, self.disc_B.trainable_variables)
        
        self.disc_optimizer.apply_gradients(
            zip(disc_A_grads, self.disc_A.trainable_variables)
        )
        self.disc_optimizer.apply_gradients(
            zip(disc_B_grads, self.disc_B.trainable_variables)
        )
        
        # Update metrics
        self.gen_loss_tracker.update_state(total_gen_loss)
        self.disc_loss_tracker.update_state(total_disc_loss)
        self.cycle_loss_tracker.update_state(total_cycle_loss)
        
        if self.config.use_identity_loss:
            self.identity_loss_tracker.update_state(total_identity_loss)
        
        return {
            'gen_loss': self.gen_loss_tracker.result(),
            'disc_loss': self.disc_loss_tracker.result(),
            'cycle_loss': self.cycle_loss_tracker.result(),
            'identity_loss': self.identity_loss_tracker.result()
        }
    
    def train(self, dataset_A: tf.data.Dataset, dataset_B: tf.data.Dataset, 
              epochs: int) -> Dict[str, List[float]]:
        """Train the CycleGAN"""
        
        history = {
            'gen_loss': [], 'disc_loss': [], 
            'cycle_loss': [], 'identity_loss': []
        }
        
        logger.info("Starting CycleGAN training...")
        
        # Combine datasets
        dataset = tf.data.Dataset.zip((dataset_A, dataset_B))
        
        for epoch in range(epochs):
            start_time = time.time()
            
            # Reset metrics
            self.gen_loss_tracker.reset_states()
            self.disc_loss_tracker.reset_states()
            self.cycle_loss_tracker.reset_states()
            self.identity_loss_tracker.reset_states()
            
            # Training loop
            for batch_idx, (real_A, real_B) in enumerate(dataset):
                metrics = self.train_step(real_A, real_B)
                
                if batch_idx % 20 == 0:
                    logger.info(
                        f"Epoch {epoch+1}/{epochs}, Batch {batch_idx}: "
                        f"G_loss={metrics['gen_loss']:.4f}, "
                        f"D_loss={metrics['disc_loss']:.4f}, "
                        f"Cycle_loss={metrics['cycle_loss']:.4f}"
                    )
            
            # Record epoch metrics
            history['gen_loss'].append(float(metrics['gen_loss']))
            history['disc_loss'].append(float(metrics['disc_loss']))
            history['cycle_loss'].append(float(metrics['cycle_loss']))
            history['identity_loss'].append(float(metrics['identity_loss']))
            
            epoch_time = time.time() - start_time
            logger.info(
                f"Epoch {epoch+1}/{epochs} completed in {epoch_time:.2f}s - "
                f"G_loss: {metrics['gen_loss']:.4f}, D_loss: {metrics['disc_loss']:.4f}"
            )
            
            # Generate samples
            if (epoch + 1) % 10 == 0:
                self.generate_samples(epoch + 1, dataset_A, dataset_B)
        
        return history
    
    def generate_samples(self, epoch: int, dataset_A: tf.data.Dataset, 
                        dataset_B: tf.data.Dataset, num_samples: int = 4):
        """Generate sample translations"""
        
        # Get sample images
        sample_A = next(iter(dataset_A.take(num_samples)))
        sample_B = next(iter(dataset_B.take(num_samples)))
        
        # Generate translations
        fake_B = self.gen_AB(sample_A, training=False)
        fake_A = self.gen_BA(sample_B, training=False)
        
        # Cycle reconstructions
        reconstructed_A = self.gen_BA(fake_B, training=False)
        reconstructed_B = self.gen_AB(fake_A, training=False)
        
        # Convert from [-1, 1] to [0, 1]
        sample_A = (sample_A + 1) / 2.0
        sample_B = (sample_B + 1) / 2.0
        fake_A = (fake_A + 1) / 2.0
        fake_B = (fake_B + 1) / 2.0
        reconstructed_A = (reconstructed_A + 1) / 2.0
        reconstructed_B = (reconstructed_B + 1) / 2.0
        
        # Create visualization
        fig, axes = plt.subplots(2, 6, figsize=(18, 6))
        
        for i in range(min(num_samples, 4)):
            if i < len(sample_A):
                # Domain A cycle: A -> B -> A
                axes[0, 0].imshow(sample_A[i])
                axes[0, 0].set_title(f'Real A', fontweight='bold')
                axes[0, 0].axis('off')
                
                axes[0, 1].imshow(fake_B[i])
                axes[0, 1].set_title(f'Fake B', fontweight='bold')
                axes[0, 1].axis('off')
                
                axes[0, 2].imshow(reconstructed_A[i])
                axes[0, 2].set_title(f'Reconstructed A', fontweight='bold')
                axes[0, 2].axis('off')
            
            if i < len(sample_B):
                # Domain B cycle: B -> A -> B
                axes[1, 0].imshow(sample_B[i])
                axes[1, 0].set_title(f'Real B', fontweight='bold')
                axes[1, 0].axis('off')
                
                axes[1, 1].imshow(fake_A[i])
                axes[1, 1].set_title(f'Fake A', fontweight='bold')
                axes[1, 1].axis('off')
                
                axes[1, 2].imshow(reconstructed_B[i])
                axes[1, 2].set_title(f'Reconstructed B', fontweight='bold')
                axes[1, 2].axis('off')
        
        plt.suptitle(f'CycleGAN Translations - Epoch {epoch}', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig(f'cyclegan_samples_epoch_{epoch}.png', dpi=150, bbox_inches='tight')
        plt.show()


def create_synthetic_paired_datasets(num_samples: int = 1000,
                                    image_size: int = 256,
                                    channels: int = 3) -> Tuple[tf.data.Dataset, tf.data.Dataset]:
    """Create synthetic paired datasets for CycleGAN training"""
    
    def create_domain_A_image(i: int) -> np.ndarray:
        """Create domain A style images (geometric patterns)"""
        img = np.zeros((image_size, image_size, channels), dtype=np.float32)
        
        # Create geometric patterns
        center = (image_size // 2, image_size // 2)
        
        # Concentric circles
        for r in range(20, image_size // 2, 25):
            y, x = np.ogrid[:image_size, :image_size]
            mask = ((x - center[0])**2 + (y - center[1])**2 <= r**2) & \
                   ((x - center[0])**2 + (y - center[1])**2 > (r-10)**2)
            
            color = np.random.rand(3) * 0.8 + 0.2
            img[mask] = color
        
        # Add some noise
        img += np.random.normal(0, 0.05, img.shape)
        
        return np.clip(img, 0, 1)
    
    def create_domain_B_image(i: int) -> np.ndarray:
        """Create domain B style images (natural textures)"""
        img = np.random.rand(image_size, image_size, channels) * 0.3
        
        # Add structured patterns
        for _ in range(10):
            x_center = np.random.randint(0, image_size)
            y_center = np.random.randint(0, image_size)
            radius = np.random.randint(10, 50)
            
            y, x = np.ogrid[:image_size, :image_size]
            mask = (x - x_center)**2 + (y - y_center)**2 <= radius**2
            
            color = np.random.rand(3) * 0.7 + 0.3
            img[mask] = color
        
        # Smooth the image
        for c in range(channels):
            img[:, :, c] = cv2.GaussianBlur(img[:, :, c], (5, 5), 1.0)
        
        return np.clip(img, 0, 1)
    
    # Generate datasets
    images_A = []
    images_B = []
    
    for i in range(num_samples):
        img_A = create_domain_A_image(i)
        img_B = create_domain_B_image(i)
        
        # Normalize to [-1, 1] for GAN training
        img_A = (img_A * 2.0) - 1.0
        img_B = (img_B * 2.0) - 1.0
        
        images_A.append(img_A.astype(np.float32))
        images_B.append(img_B.astype(np.float32))
    
    # Convert to datasets
    dataset_A = tf.data.Dataset.from_tensor_slices(np.array(images_A))
    dataset_B = tf.data.Dataset.from_tensor_slices(np.array(images_B))
    
    return dataset_A, dataset_B


def main():
    """Execute comprehensive CycleGAN training and analysis"""
    print("=== Comprehensive CycleGAN Implementation Suite ===\\n")
    
    # Configuration
    config = CycleGANConfig(
        image_size=256,
        channels=3,
        batch_size=4,  # Reduced for demo
        epochs=20,     # Reduced for demo
        generator_lr=2e-4,
        discriminator_lr=2e-4,
        cycle_loss_weight=10.0,
        identity_loss_weight=5.0,
        use_identity_loss=True,
        use_lsgan=True,
        buffer_size=20,
        use_attention=True,
        use_spectral_norm=True
    )
    
    # Create synthetic datasets
    logger.info("Creating synthetic paired datasets...")
    dataset_A, dataset_B = create_synthetic_paired_datasets(
        num_samples=200,  # Reduced for demo
        image_size=config.image_size,
        channels=config.channels
    )
    
    # Prepare datasets
    dataset_A = dataset_A.shuffle(100).batch(config.batch_size).prefetch(tf.data.AUTOTUNE)
    dataset_B = dataset_B.shuffle(100).batch(config.batch_size).prefetch(tf.data.AUTOTUNE)
    
    # Initialize trainer
    trainer = CycleGANTrainer(config)
    
    logger.info("Models created:")
    logger.info(f"Generator A->B parameters: {trainer.gen_AB.count_params():,}")
    logger.info(f"Generator B->A parameters: {trainer.gen_BA.count_params():,}")
    logger.info(f"Discriminator A parameters: {trainer.disc_A.count_params():,}")
    logger.info(f"Discriminator B parameters: {trainer.disc_B.count_params():,}")
    
    # Train the CycleGAN
    logger.info("\\n=== Training CycleGAN ===")
    history = trainer.train(dataset_A, dataset_B, config.epochs)
    
    # Generate final samples
    logger.info("\\n=== Final Sample Generation ===")
    trainer.generate_samples(config.epochs, dataset_A, dataset_B)
    
    # Plot training curves
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    epochs_range = range(1, len(history['gen_loss']) + 1)
    
    # Loss curves
    axes[0, 0].plot(epochs_range, history['gen_loss'], 'b-', label='Generator Loss', linewidth=2)
    axes[0, 0].plot(epochs_range, history['disc_loss'], 'r-', label='Discriminator Loss', linewidth=2)
    axes[0, 0].set_title('Adversarial Losses', fontsize=14, fontweight='bold')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Cycle and identity losses
    axes[0, 1].plot(epochs_range, history['cycle_loss'], 'g-', label='Cycle Loss', linewidth=2)
    if config.use_identity_loss:
        axes[0, 1].plot(epochs_range, history['identity_loss'], 'orange', label='Identity Loss', linewidth=2)
    axes[0, 1].set_title('Consistency Losses', fontsize=14, fontweight='bold')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Loss')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Total loss
    total_loss = np.array(history['gen_loss']) + config.cycle_loss_weight * np.array(history['cycle_loss'])
    if config.use_identity_loss:
        total_loss += config.identity_loss_weight * np.array(history['identity_loss'])
        
    axes[1, 0].plot(epochs_range, total_loss, 'purple', linewidth=2)
    axes[1, 0].set_title('Total Generator Loss', fontsize=14, fontweight='bold')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Loss')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Loss components breakdown
    axes[1, 1].plot(epochs_range, history['gen_loss'], 'b-', label='Adversarial', linewidth=2)
    cycle_weighted = config.cycle_loss_weight * np.array(history['cycle_loss'])
    axes[1, 1].plot(epochs_range, cycle_weighted, 'g-', label=f'Cycle (×{config.cycle_loss_weight})', linewidth=2)
    
    if config.use_identity_loss:
        identity_weighted = config.identity_loss_weight * np.array(history['identity_loss'])
        axes[1, 1].plot(epochs_range, identity_weighted, 'orange', 
                       label=f'Identity (×{config.identity_loss_weight})', linewidth=2)
    
    axes[1, 1].set_title('Weighted Loss Components', fontsize=14, fontweight='bold')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Weighted Loss')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    # Model summaries
    logger.info("\\n=== Model Architectures ===")
    logger.info("\\nGenerator A->B Summary:")
    trainer.gen_AB.summary(line_length=120)
    
    logger.info("\\nDiscriminator A Summary:")
    trainer.disc_A.summary(line_length=120)
    
    logger.info("\\n=== Training Configuration ===")
    logger.info(f"Image size: {config.image_size}x{config.image_size}")
    logger.info(f"Batch size: {config.batch_size}")
    logger.info(f"Cycle loss weight: {config.cycle_loss_weight}")
    logger.info(f"Identity loss weight: {config.identity_loss_weight}")
    logger.info(f"Use LSGAN: {config.use_lsgan}")
    logger.info(f"Use attention: {config.use_attention}")
    logger.info(f"Use spectral normalization: {config.use_spectral_norm}")


if __name__ == "__main__":
    main()