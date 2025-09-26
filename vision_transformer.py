#!/usr/bin/env python3
"""
Advanced Vision Transformer Implementation Suite
Implements Vision Transformers with modern enhancements and variants
"""

import tensorflow as tf
from tensorflow.keras import layers, Model, optimizers, losses, callbacks
import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple, List, Optional, Union, Dict, Any, Callable
from dataclasses import dataclass
import logging
import math
from pathlib import Path
import seaborn as sns

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


@dataclass
class ViTConfig:
    """Configuration for Vision Transformer models"""
    image_size: int = 224
    patch_size: int = 16
    num_patches: int = None  # Will be calculated
    projection_dim: int = 768
    num_heads: int = 12
    num_layers: int = 12
    mlp_head_units: List[int] = None  # Will be set to [3072, 768]
    num_classes: int = 1000
    dropout_rate: float = 0.1
    attention_dropout: float = 0.1
    layer_norm_eps: float = 1e-6
    use_bias: bool = True
    
    def __post_init__(self):
        if self.num_patches is None:
            self.num_patches = (self.image_size // self.patch_size) ** 2
        if self.mlp_head_units is None:
            self.mlp_head_units = [self.projection_dim * 4, self.projection_dim]


class PatchEmbedding(layers.Layer):
    """Convert image patches to embedding vectors"""
    
    def __init__(self, config: ViTConfig, **kwargs):
        super().__init__(**kwargs)
        self.config = config
        self.patch_size = config.patch_size
        self.projection_dim = config.projection_dim
        self.num_patches = config.num_patches
        
        # Patch extraction and linear projection
        self.projection = layers.Conv2D(
            filters=self.projection_dim,
            kernel_size=self.patch_size,
            strides=self.patch_size,
            padding='valid',
            name='patch_projection'
        )
        
        # Class token
        self.cls_token = self.add_weight(
            shape=(1, 1, self.projection_dim),
            initializer='zeros',
            trainable=True,
            name='cls_token'
        )
        
        # Positional embeddings
        self.position_embedding = layers.Embedding(
            input_dim=self.num_patches + 1,  # +1 for cls token
            output_dim=self.projection_dim,
            name='position_embedding'
        )
    
    def call(self, inputs, training=None):
        batch_size = tf.shape(inputs)[0]
        
        # Extract patches and project
        patches = self.projection(inputs)  # (B, H/P, W/P, D)
        patches = layers.Reshape((self.num_patches, self.projection_dim))(patches)
        
        # Add class token
        cls_tokens = tf.tile(self.cls_token, [batch_size, 1, 1])
        patches = tf.concat([cls_tokens, patches], axis=1)
        
        # Add positional embeddings
        positions = tf.range(start=0, limit=self.num_patches + 1, delta=1)
        position_embeddings = self.position_embedding(positions)
        patches = patches + position_embeddings
        
        return patches
    
    def get_config(self):
        config = super().get_config()
        config.update({
            "patch_size": self.patch_size,
            "projection_dim": self.projection_dim,
            "num_patches": self.num_patches,
        })
        return config


class MultiHeadSelfAttention(layers.Layer):
    """Multi-head self-attention mechanism"""
    
    def __init__(self, config: ViTConfig, **kwargs):
        super().__init__(**kwargs)
        self.config = config
        self.num_heads = config.num_heads
        self.projection_dim = config.projection_dim
        self.head_dim = self.projection_dim // self.num_heads
        self.scale = self.head_dim ** -0.5
        
        # Linear projections for Q, K, V
        self.query_dense = layers.Dense(
            self.projection_dim, use_bias=config.use_bias, name='query'
        )
        self.key_dense = layers.Dense(
            self.projection_dim, use_bias=config.use_bias, name='key'
        )
        self.value_dense = layers.Dense(
            self.projection_dim, use_bias=config.use_bias, name='value'
        )
        
        # Output projection
        self.combine_heads = layers.Dense(
            self.projection_dim, use_bias=config.use_bias, name='output'
        )
        
        # Dropout
        self.dropout = layers.Dropout(config.attention_dropout)
    
    def call(self, inputs, training=None):
        batch_size = tf.shape(inputs)[0]
        sequence_length = tf.shape(inputs)[1]
        
        # Linear projections
        query = self.query_dense(inputs)  # (B, S, D)
        key = self.key_dense(inputs)
        value = self.value_dense(inputs)
        
        # Reshape for multi-head attention
        def reshape_for_attention(tensor):
            return tf.transpose(
                tf.reshape(tensor, (batch_size, sequence_length, self.num_heads, self.head_dim)),
                perm=[0, 2, 1, 3]  # (B, H, S, D/H)
            )
        
        query = reshape_for_attention(query)
        key = reshape_for_attention(key)
        value = reshape_for_attention(value)
        
        # Scaled dot-product attention
        attention_scores = tf.matmul(query, key, transpose_b=True) * self.scale
        attention_weights = tf.nn.softmax(attention_scores, axis=-1)
        attention_weights = self.dropout(attention_weights, training=training)
        
        # Apply attention to values
        attention_output = tf.matmul(attention_weights, value)  # (B, H, S, D/H)
        
        # Reshape back
        attention_output = tf.transpose(attention_output, perm=[0, 2, 1, 3])
        attention_output = tf.reshape(
            attention_output, (batch_size, sequence_length, self.projection_dim)
        )
        
        # Final linear projection
        output = self.combine_heads(attention_output)
        
        return output, attention_weights
    
    def get_config(self):
        config = super().get_config()
        config.update({
            "num_heads": self.num_heads,
            "projection_dim": self.projection_dim,
        })
        return config


class TransformerBlock(layers.Layer):
    """Transformer encoder block with self-attention and MLP"""
    
    def __init__(self, config: ViTConfig, **kwargs):
        super().__init__(**kwargs)
        self.config = config
        
        # Multi-head self-attention
        self.attention = MultiHeadSelfAttention(config)
        
        # Layer normalization
        self.layernorm1 = layers.LayerNormalization(
            epsilon=config.layer_norm_eps, name='ln1'
        )
        self.layernorm2 = layers.LayerNormalization(
            epsilon=config.layer_norm_eps, name='ln2'
        )
        
        # MLP
        self.mlp = tf.keras.Sequential([
            layers.Dense(config.mlp_head_units[0], activation='gelu', name='mlp_dense1'),
            layers.Dropout(config.dropout_rate),
            layers.Dense(config.mlp_head_units[1], name='mlp_dense2'),
            layers.Dropout(config.dropout_rate),
        ], name='mlp')
    
    def call(self, inputs, training=None):
        # Layer norm + self-attention + residual connection
        norm1 = self.layernorm1(inputs)
        attention_output, attention_weights = self.attention(norm1, training=training)
        x = inputs + attention_output
        
        # Layer norm + MLP + residual connection
        norm2 = self.layernorm2(x)
        mlp_output = self.mlp(norm2, training=training)
        output = x + mlp_output
        
        return output, attention_weights
    
    def get_config(self):
        config = super().get_config()
        config.update({
            "config": self.config.__dict__,
        })
        return config


class VisionTransformer(Model):
    """Complete Vision Transformer model"""
    
    def __init__(self, config: ViTConfig, **kwargs):
        super().__init__(**kwargs)
        self.config = config
        
        # Patch embedding
        self.patch_embedding = PatchEmbedding(config)
        
        # Transformer blocks
        self.transformer_blocks = [
            TransformerBlock(config, name=f'transformer_block_{i}')
            for i in range(config.num_layers)
        ]
        
        # Final layer norm
        self.layer_norm = layers.LayerNormalization(
            epsilon=config.layer_norm_eps, name='final_ln'
        )
        
        # Classification head
        self.dropout = layers.Dropout(config.dropout_rate)
        self.classifier = layers.Dense(
            config.num_classes, name='classifier'
        )
    
    def call(self, inputs, training=None, return_attention_weights=False):
        # Patch embedding
        x = self.patch_embedding(inputs, training=training)
        
        # Transformer blocks
        attention_weights = []
        for block in self.transformer_blocks:
            x, att_weights = block(x, training=training)
            if return_attention_weights:
                attention_weights.append(att_weights)
        
        # Final layer norm
        x = self.layer_norm(x)
        
        # Classification (use cls token)
        cls_token = x[:, 0]
        cls_token = self.dropout(cls_token, training=training)
        logits = self.classifier(cls_token)
        
        if return_attention_weights:
            return logits, attention_weights
        return logits
    
    def get_config(self):
        return {"config": self.config.__dict__}


class ViTVariants:
    """Different Vision Transformer variants"""
    
    @staticmethod
    def build_vit_tiny() -> ViTConfig:
        """ViT-Tiny configuration"""
        return ViTConfig(
            image_size=224,
            patch_size=16,
            projection_dim=192,
            num_heads=3,
            num_layers=12,
            num_classes=1000,
        )
    
    @staticmethod
    def build_vit_small() -> ViTConfig:
        """ViT-Small configuration"""
        return ViTConfig(
            image_size=224,
            patch_size=16,
            projection_dim=384,
            num_heads=6,
            num_layers=12,
            num_classes=1000,
        )
    
    @staticmethod
    def build_vit_base() -> ViTConfig:
        """ViT-Base configuration"""
        return ViTConfig(
            image_size=224,
            patch_size=16,
            projection_dim=768,
            num_heads=12,
            num_layers=12,
            num_classes=1000,
        )
    
    @staticmethod
    def build_vit_large() -> ViTConfig:
        """ViT-Large configuration"""
        return ViTConfig(
            image_size=224,
            patch_size=16,
            projection_dim=1024,
            num_heads=16,
            num_layers=24,
            num_classes=1000,
        )
    
    @staticmethod
    def build_deit_small() -> ViTConfig:
        """DeiT-Small configuration with distillation"""
        return ViTConfig(
            image_size=224,
            patch_size=16,
            projection_dim=384,
            num_heads=6,
            num_layers=12,
            num_classes=1000,
            dropout_rate=0.0,  # DeiT uses no dropout
        )


class AttentionAnalyzer:
    """Analyze and visualize attention patterns"""
    
    def __init__(self, model: VisionTransformer):
        self.model = model
        self.config = model.config
    
    def get_attention_maps(self, images: np.ndarray, 
                          layer_idx: Optional[int] = None) -> np.ndarray:
        """Extract attention maps from specified layer"""
        
        # Forward pass with attention weights
        logits, attention_weights = self.model(
            images, training=False, return_attention_weights=True
        )
        
        if layer_idx is None:
            layer_idx = -1  # Last layer
        
        # Get attention weights for specified layer
        # Shape: (batch, num_heads, seq_len, seq_len)
        att_weights = attention_weights[layer_idx]
        
        # Focus on attention to CLS token (first position)
        cls_attention = att_weights[:, :, 0, 1:]  # Exclude self-attention
        
        # Average across heads
        avg_attention = tf.reduce_mean(cls_attention, axis=1)  # (batch, num_patches)
        
        return avg_attention.numpy()
    
    def visualize_attention(self, image: np.ndarray, 
                          attention_map: np.ndarray,
                          layer_idx: int = -1):
        """Visualize attention map overlaid on image"""
        
        # Reshape attention map to 2D grid
        grid_size = int(math.sqrt(len(attention_map)))
        attention_2d = attention_map.reshape(grid_size, grid_size)
        
        # Upsample attention map to image size
        attention_upsampled = tf.image.resize(
            attention_2d[..., np.newaxis],
            (self.config.image_size, self.config.image_size),
            method='bilinear'
        ).numpy().squeeze()
        
        # Normalize for visualization
        attention_upsampled = (attention_upsampled - attention_upsampled.min()) / (
            attention_upsampled.max() - attention_upsampled.min()
        )
        
        # Create visualization
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # Original image
        axes[0].imshow(image)
        axes[0].set_title('Original Image')
        axes[0].axis('off')
        
        # Attention map
        im = axes[1].imshow(attention_upsampled, cmap='hot')
        axes[1].set_title(f'Attention Map\\n(Layer {layer_idx})')
        axes[1].axis('off')
        plt.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)
        
        # Overlay
        overlay = image * 0.7 + plt.cm.hot(attention_upsampled)[..., :3] * 0.3
        axes[2].imshow(overlay)
        axes[2].set_title('Attention Overlay')
        axes[2].axis('off')
        
        plt.tight_layout()
        plt.show()
    
    def attention_rollout(self, images: np.ndarray) -> np.ndarray:
        """Compute attention rollout across all layers"""
        
        # Get all attention weights
        logits, attention_weights = self.model(
            images, training=False, return_attention_weights=True
        )
        
        batch_size = images.shape[0]
        num_tokens = self.config.num_patches + 1
        
        # Initialize with identity
        rollout = np.eye(num_tokens)[np.newaxis, np.newaxis, ...]  # (1, 1, S, S)
        rollout = np.tile(rollout, (batch_size, 1, 1, 1))
        
        for layer_att in attention_weights:
            # Average attention across heads
            avg_att = tf.reduce_mean(layer_att, axis=1).numpy()  # (B, S, S)
            
            # Add residual connection
            avg_att = avg_att + np.eye(num_tokens)[np.newaxis, ...]
            
            # Normalize
            avg_att = avg_att / avg_att.sum(axis=-1, keepdims=True)
            
            # Matrix multiply for rollout
            rollout = np.matmul(rollout, avg_att[:, np.newaxis, ...])
        
        # Extract attention to patches from CLS token
        rollout_cls = rollout[:, 0, 0, 1:]  # (batch, num_patches)
        
        return rollout_cls


class ViTTrainer:
    """Training pipeline for Vision Transformer"""
    
    def __init__(self, config: ViTConfig):
        self.config = config
        self.model = None
        self.history = None
    
    def build_model(self, variant: str = 'base') -> VisionTransformer:
        """Build ViT model with specified variant"""
        
        variant_configs = {
            'tiny': ViTVariants.build_vit_tiny(),
            'small': ViTVariants.build_vit_small(),
            'base': ViTVariants.build_vit_base(),
            'large': ViTVariants.build_vit_large(),
            'deit_small': ViTVariants.build_deit_small(),
        }
        
        if variant in variant_configs:
            config = variant_configs[variant]
        else:
            config = self.config
        
        # Update number of classes if different
        config.num_classes = self.config.num_classes
        
        self.model = VisionTransformer(config)
        return self.model
    
    def compile_model(self, learning_rate: float = 1e-4,
                     use_mixed_precision: bool = False):
        """Compile model with optimizer and loss"""
        
        if use_mixed_precision:
            tf.keras.mixed_precision.set_global_policy('mixed_float16')
        
        # Optimizer with warmup schedule
        def lr_schedule(epoch):
            if epoch < 10:  # Warmup
                return learning_rate * epoch / 10
            else:
                return learning_rate * 0.95 ** (epoch - 10)
        
        optimizer = optimizers.AdamW(
            learning_rate=learning_rate,
            weight_decay=0.05,
            clipnorm=1.0
        )
        
        self.model.compile(
            optimizer=optimizer,
            loss=losses.SparseCategoricalCrossentropy(from_logits=True),
            metrics=['accuracy', 'top_k_categorical_accuracy']
        )
    
    def create_callbacks(self, checkpoint_path: str = 'best_vit.h5') -> List:
        """Create training callbacks"""
        
        return [
            callbacks.EarlyStopping(
                monitor='val_accuracy', patience=10, restore_best_weights=True
            ),
            callbacks.ReduceLROnPlateau(
                monitor='val_loss', patience=5, factor=0.5, min_lr=1e-7
            ),
            callbacks.ModelCheckpoint(
                checkpoint_path, save_best_only=True, monitor='val_accuracy', mode='max'
            ),
            callbacks.LearningRateScheduler(
                lambda epoch: self.config.learning_rate * 0.95 ** epoch
            )
        ]
    
    def train(self, train_data, validation_data, epochs: int = 100):
        """Train the Vision Transformer"""
        
        callbacks_list = self.create_callbacks()
        
        self.history = self.model.fit(
            train_data,
            validation_data=validation_data,
            epochs=epochs,
            callbacks=callbacks_list,
            verbose=1
        )
        
        return self.history


class ViTVisualizer:
    """Visualization utilities for Vision Transformer"""
    
    @staticmethod
    def plot_patch_embeddings(model: VisionTransformer, image: np.ndarray):
        """Visualize patch embeddings"""
        
        # Get patch embeddings
        patch_embed_layer = model.patch_embedding
        patches = patch_embed_layer(image[np.newaxis, ...])
        
        # Remove CLS token
        patch_embeddings = patches[0, 1:].numpy()
        
        # Reshape to spatial grid
        grid_size = int(math.sqrt(len(patch_embeddings)))
        
        # Visualize first few dimensions
        fig, axes = plt.subplots(2, 4, figsize=(16, 8))
        axes = axes.flatten()
        
        for i in range(8):
            # Extract i-th dimension
            dim_values = patch_embeddings[:, i].reshape(grid_size, grid_size)
            
            im = axes[i].imshow(dim_values, cmap='viridis')
            axes[i].set_title(f'Embedding Dim {i}')
            axes[i].axis('off')
            plt.colorbar(im, ax=axes[i], fraction=0.046, pad=0.04)
        
        plt.tight_layout()
        plt.show()
    
    @staticmethod
    def plot_training_curves(history):
        """Plot training curves"""
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Training loss
        axes[0, 0].plot(history.history['loss'], label='Training Loss')
        axes[0, 0].plot(history.history['val_loss'], label='Validation Loss')
        axes[0, 0].set_title('Model Loss')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Training accuracy
        axes[0, 1].plot(history.history['accuracy'], label='Training Accuracy')
        axes[0, 1].plot(history.history['val_accuracy'], label='Validation Accuracy')
        axes[0, 1].set_title('Model Accuracy')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Accuracy')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # Top-5 accuracy
        if 'top_k_categorical_accuracy' in history.history:
            axes[1, 0].plot(history.history['top_k_categorical_accuracy'], 
                           label='Training Top-5')
            axes[1, 0].plot(history.history['val_top_k_categorical_accuracy'], 
                           label='Validation Top-5')
            axes[1, 0].set_title('Top-5 Accuracy')
            axes[1, 0].set_xlabel('Epoch')
            axes[1, 0].set_ylabel('Accuracy')
            axes[1, 0].legend()
            axes[1, 0].grid(True, alpha=0.3)
        
        # Learning rate
        if 'lr' in history.history:
            axes[1, 1].plot(history.history['lr'])
            axes[1, 1].set_title('Learning Rate')
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].set_ylabel('LR')
            axes[1, 1].set_yscale('log')
            axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    @staticmethod
    def compare_model_sizes(variants: List[str]):
        """Compare model sizes for different ViT variants"""
        
        configs = {
            'Tiny': ViTVariants.build_vit_tiny(),
            'Small': ViTVariants.build_vit_small(), 
            'Base': ViTVariants.build_vit_base(),
            'Large': ViTVariants.build_vit_large(),
        }
        
        # Calculate parameters for each variant
        model_info = []
        
        for name, config in configs.items():
            if name.lower().replace('-', '_') in [v.lower().replace('-', '_') for v in variants]:
                # Rough parameter calculation
                patch_embed_params = config.projection_dim * 3 * config.patch_size ** 2
                pos_embed_params = config.projection_dim * (config.num_patches + 1)
                
                # Per transformer block
                att_params = 4 * config.projection_dim ** 2  # Q, K, V, output
                mlp_params = 2 * config.projection_dim * config.mlp_head_units[0]
                block_params = att_params + mlp_params + 2 * config.projection_dim  # LayerNorms
                
                transformer_params = config.num_layers * block_params
                classifier_params = config.projection_dim * config.num_classes
                
                total_params = (patch_embed_params + pos_embed_params + 
                              transformer_params + classifier_params)
                
                model_info.append({
                    'variant': name,
                    'parameters': total_params / 1e6,  # In millions
                    'projection_dim': config.projection_dim,
                    'num_heads': config.num_heads,
                    'num_layers': config.num_layers
                })
        
        # Create comparison plot
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Parameter count
        variants_list = [info['variant'] for info in model_info]
        params = [info['parameters'] for info in model_info]
        
        bars = ax1.bar(variants_list, params, color=plt.cm.viridis(np.linspace(0, 1, len(variants_list))))
        ax1.set_title('Model Size Comparison')
        ax1.set_ylabel('Parameters (Millions)')
        ax1.tick_params(axis='x', rotation=45)
        
        # Add value labels on bars
        for bar, param in zip(bars, params):
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
                    f'{param:.1f}M', ha='center', va='bottom')
        
        # Model configuration comparison
        configs_df = {
            'Variant': variants_list,
            'Projection Dim': [info['projection_dim'] for info in model_info],
            'Heads': [info['num_heads'] for info in model_info],
            'Layers': [info['num_layers'] for info in model_info]
        }
        
        x = np.arange(len(variants_list))
        width = 0.25
        
        ax2.bar(x - width, configs_df['Projection Dim'], width, label='Projection Dim', alpha=0.8)
        ax2.bar(x, [h * 50 for h in configs_df['Heads']], width, label='Heads (×50)', alpha=0.8)
        ax2.bar(x + width, [l * 30 for l in configs_df['Layers']], width, label='Layers (×30)', alpha=0.8)
        
        ax2.set_title('Architecture Configuration')
        ax2.set_xticks(x)
        ax2.set_xticklabels(variants_list)
        ax2.legend()
        ax2.tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.show()


def create_synthetic_image_data(num_samples: int = 1000, 
                              image_size: int = 224,
                              num_classes: int = 10) -> Tuple[np.ndarray, np.ndarray]:
    """Create synthetic image classification data"""
    
    # Generate random images with some structure
    images = []
    labels = []
    
    for i in range(num_samples):
        # Create structured synthetic image
        img = np.random.rand(image_size, image_size, 3)
        
        # Add some geometric patterns based on class
        class_id = i % num_classes
        
        if class_id < 3:  # Circles
            center = (image_size // 2, image_size // 2)
            radius = 30 + class_id * 10
            y, x = np.ogrid[:image_size, :image_size]
            mask = (x - center[0])**2 + (y - center[1])**2 <= radius**2
            img[mask] = [1, 0, 0]  # Red circle
        
        elif class_id < 6:  # Rectangles
            size = 40 + (class_id - 3) * 15
            start = (image_size - size) // 2
            img[start:start+size, start:start+size] = [0, 1, 0]  # Green rectangle
        
        else:  # Random patterns
            img = np.random.rand(image_size, image_size, 3) * 0.5 + 0.5
        
        images.append(img)
        labels.append(class_id)
    
    return np.array(images, dtype=np.float32), np.array(labels, dtype=np.int32)


def main():
    """Execute comprehensive Vision Transformer analysis"""
    print("=== Advanced Vision Transformer Implementation Suite ===\\n")
    
    # Configuration
    config = ViTConfig(
        image_size=224,
        patch_size=16,
        projection_dim=384,  # Smaller for demo
        num_heads=6,
        num_layers=6,        # Reduced for demo
        num_classes=10,
        dropout_rate=0.1,
        attention_dropout=0.1
    )
    
    # Create synthetic dataset
    logger.info("Creating synthetic image dataset...")
    train_images, train_labels = create_synthetic_image_data(800, config.image_size, config.num_classes)
    val_images, val_labels = create_synthetic_image_data(200, config.image_size, config.num_classes)
    
    # Create tf.data datasets
    train_dataset = tf.data.Dataset.from_tensor_slices((train_images, train_labels))
    train_dataset = train_dataset.batch(16).prefetch(tf.data.AUTOTUNE)
    
    val_dataset = tf.data.Dataset.from_tensor_slices((val_images, val_labels))
    val_dataset = val_dataset.batch(16).prefetch(tf.data.AUTOTUNE)
    
    # Initialize trainer
    trainer = ViTTrainer(config)
    
    # Test different ViT variants
    variants_to_test = ['tiny', 'small']  # Reduced for demo
    results = {}
    
    for variant in variants_to_test:
        logger.info(f"\\n=== Building ViT-{variant.upper()} ===")
        
        # Build model
        model = trainer.build_model(variant)
        trainer.compile_model(learning_rate=1e-4)
        
        logger.info(f"Model parameters: {model.count_params():,}")
        
        # Train for a few epochs (demo)
        logger.info(f"Training ViT-{variant}...")
        model.fit(train_dataset, validation_data=val_dataset, epochs=2, verbose=0)
        
        # Test predictions
        sample_predictions = model(val_images[:4], training=False)
        
        results[variant] = {
            'model': model,
            'params': model.count_params(),
            'config': model.config,
            'predictions': sample_predictions
        }
    
    # Attention analysis
    logger.info("\\n=== Analyzing Attention Patterns ===")
    
    sample_model = results['small']['model']
    analyzer = AttentionAnalyzer(sample_model)
    
    # Get attention maps
    sample_images = val_images[:2]
    attention_maps = analyzer.get_attention_maps(sample_images, layer_idx=-1)
    
    # Visualize attention for first image
    logger.info("Generating attention visualizations...")
    analyzer.visualize_attention(sample_images[0], attention_maps[0], layer_idx=-1)
    
    # Visualizations
    logger.info("\\n=== Generating Visualizations ===")
    
    visualizer = ViTVisualizer()
    
    # Model size comparison
    visualizer.compare_model_sizes(['tiny', 'small', 'base', 'large'])
    
    # Patch embeddings
    visualizer.plot_patch_embeddings(sample_model, sample_images[0])
    
    # Print comprehensive comparison
    logger.info("\\n=== Vision Transformer Comparison ===")
    for variant, result in results.items():
        config = result['config']
        logger.info(f"\\nViT-{variant.upper()}:")
        logger.info(f"  Parameters: {result['params']:,}")
        logger.info(f"  Projection dim: {config.projection_dim}")
        logger.info(f"  Number of heads: {config.num_heads}")
        logger.info(f"  Number of layers: {config.num_layers}")
        logger.info(f"  Patch size: {config.patch_size}")
        logger.info(f"  Number of patches: {config.num_patches}")


if __name__ == "__main__":
    main()