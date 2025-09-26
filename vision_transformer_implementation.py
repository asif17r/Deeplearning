#!/usr/bin/env python3
"""
Vision Transformer Implementation Suite
Advanced implementation of Vision Transformers with multiple architectural variants
"""

import tensorflow as tf
from tensorflow.keras import layers, Model, optimizers, losses, callbacks
import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple, List, Optional, Union, Dict, Any, Callable
from dataclasses import dataclass
import logging
import math
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import seaborn as sns
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


@dataclass
class VisionTransformerConfig:
    """Configuration for Vision Transformer models"""
    image_size: int = 224
    patch_size: int = 16
    num_classes: int = 1000
    embed_dim: int = 768
    depth: int = 12
    num_heads: int = 12
    mlp_ratio: float = 4.0
    dropout_rate: float = 0.1
    attention_dropout: float = 0.1
    drop_path_rate: float = 0.1
    layer_norm_eps: float = 1e-6
    use_cls_token: bool = True
    use_distillation: bool = False
    
    def __post_init__(self):
        self.num_patches = (self.image_size // self.patch_size) ** 2


class MultiHeadSelfAttention(layers.Layer):
    """Enhanced Multi-Head Self-Attention with relative position encoding"""
    
    def __init__(self, embed_dim: int, num_heads: int, 
                 dropout: float = 0.1, use_bias: bool = True, **kwargs):
        super().__init__(**kwargs)
        
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"
        
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.dropout = dropout
        
        # Linear projections for Q, K, V
        self.qkv_projection = layers.Dense(embed_dim * 3, use_bias=use_bias)
        self.output_projection = layers.Dense(embed_dim, use_bias=use_bias)
        
        # Dropout layers
        self.attention_dropout = layers.Dropout(dropout)
        self.output_dropout = layers.Dropout(dropout)
        
    def build(self, input_shape):
        super().build(input_shape)
        
        # Relative position encoding
        seq_len = input_shape[-2]
        self.relative_position_bias = self.add_weight(
            name="relative_position_bias",
            shape=(2 * seq_len - 1, self.num_heads),
            initializer="zeros",
            trainable=True
        )
        
        # Position indices for relative position bias
        coords = tf.range(seq_len)
        coords_matrix = tf.meshgrid(coords, coords, indexing='ij')
        coords_flatten = tf.stack(coords_matrix, axis=0)
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]
        relative_coords = tf.transpose(relative_coords, perm=[1, 2, 0])
        relative_coords = tf.cast(relative_coords, tf.int32)
        
        # Shift to make coordinates start from 0
        relative_coords += seq_len - 1
        self.relative_position_index = relative_coords[..., 0]
        
    def call(self, inputs, mask=None, training=None):
        batch_size = tf.shape(inputs)[0]
        seq_len = tf.shape(inputs)[1]
        
        # Generate Q, K, V
        qkv = self.qkv_projection(inputs)
        qkv = tf.reshape(qkv, (batch_size, seq_len, 3, self.num_heads, self.head_dim))
        qkv = tf.transpose(qkv, perm=[2, 0, 3, 1, 4])
        
        query, key, value = tf.unstack(qkv, axis=0)
        
        # Scaled dot-product attention
        attention_scores = tf.matmul(query, key, transpose_b=True) * self.scale
        
        # Add relative position bias
        relative_position_bias = tf.gather(self.relative_position_bias, 
                                         tf.reshape(self.relative_position_index, [-1]))
        relative_position_bias = tf.reshape(relative_position_bias, 
                                          [seq_len, seq_len, self.num_heads])
        relative_position_bias = tf.transpose(relative_position_bias, perm=[2, 0, 1])
        attention_scores += relative_position_bias[None, :, :, :]
        
        # Apply mask if provided
        if mask is not None:
            mask = tf.cast(mask, tf.float32)
            mask = mask[:, None, None, :]
            attention_scores += (1.0 - mask) * -1e9
        
        # Softmax and dropout
        attention_weights = tf.nn.softmax(attention_scores, axis=-1)
        attention_weights = self.attention_dropout(attention_weights, training=training)
        
        # Apply attention to values
        attention_output = tf.matmul(attention_weights, value)
        attention_output = tf.transpose(attention_output, perm=[0, 2, 1, 3])
        attention_output = tf.reshape(attention_output, 
                                    (batch_size, seq_len, self.embed_dim))
        
        # Final projection and dropout
        output = self.output_projection(attention_output)
        output = self.output_dropout(output, training=training)
        
        return output
    
    def get_config(self):
        config = super().get_config()
        config.update({
            "embed_dim": self.embed_dim,
            "num_heads": self.num_heads,
            "dropout": self.dropout
        })
        return config


class TransformerMLP(layers.Layer):
    """Enhanced MLP block with GELU activation and dropout"""
    
    def __init__(self, embed_dim: int, mlp_ratio: float = 4.0, 
                 dropout: float = 0.1, **kwargs):
        super().__init__(**kwargs)
        
        self.embed_dim = embed_dim
        self.hidden_dim = int(embed_dim * mlp_ratio)
        self.mlp_ratio = mlp_ratio
        self.dropout_rate = dropout
        
        # MLP layers
        self.dense1 = layers.Dense(self.hidden_dim, activation='gelu')
        self.dense2 = layers.Dense(embed_dim)
        self.dropout = layers.Dropout(dropout)
        
    def call(self, inputs, training=None):
        x = self.dense1(inputs)
        x = self.dropout(x, training=training)
        x = self.dense2(x)
        x = self.dropout(x, training=training)
        return x
    
    def get_config(self):
        config = super().get_config()
        config.update({
            "embed_dim": self.embed_dim,
            "mlp_ratio": self.mlp_ratio,
            "dropout": self.dropout_rate
        })
        return config


class StochasticDepth(layers.Layer):
    """Stochastic Depth for regularization"""
    
    def __init__(self, drop_rate: float = 0.1, **kwargs):
        super().__init__(**kwargs)
        self.drop_rate = drop_rate
        
    def call(self, inputs, training=None):
        if not training:
            return inputs
            
        keep_rate = 1.0 - self.drop_rate
        shape = [tf.shape(inputs)[0]] + [1] * (len(inputs.shape) - 1)
        random_tensor = keep_rate + tf.random.uniform(shape)
        random_tensor = tf.floor(random_tensor)
        
        return (inputs / keep_rate) * random_tensor
    
    def get_config(self):
        config = super().get_config()
        config.update({"drop_rate": self.drop_rate})
        return config


class TransformerBlock(layers.Layer):
    """Enhanced Transformer Block with Layer Normalization and residual connections"""
    
    def __init__(self, embed_dim: int, num_heads: int, mlp_ratio: float = 4.0,
                 dropout: float = 0.1, attention_dropout: float = 0.1, 
                 drop_path: float = 0.1, layer_norm_eps: float = 1e-6, **kwargs):
        super().__init__(**kwargs)
        
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.mlp_ratio = mlp_ratio
        self.dropout = dropout
        self.attention_dropout = attention_dropout
        self.drop_path = drop_path
        
        # Layer normalization
        self.layer_norm1 = layers.LayerNormalization(epsilon=layer_norm_eps)
        self.layer_norm2 = layers.LayerNormalization(epsilon=layer_norm_eps)
        
        # Multi-head attention
        self.attention = MultiHeadSelfAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=attention_dropout
        )
        
        # MLP block
        self.mlp = TransformerMLP(
            embed_dim=embed_dim,
            mlp_ratio=mlp_ratio,
            dropout=dropout
        )
        
        # Stochastic depth
        self.drop_path_layer = StochasticDepth(drop_path) if drop_path > 0 else None
        
    def call(self, inputs, training=None):
        # Multi-head self-attention with residual connection
        x = self.layer_norm1(inputs)
        attention_output = self.attention(x, training=training)
        
        if self.drop_path_layer:
            attention_output = self.drop_path_layer(attention_output, training=training)
        
        x = inputs + attention_output
        
        # MLP with residual connection
        mlp_input = self.layer_norm2(x)
        mlp_output = self.mlp(mlp_input, training=training)
        
        if self.drop_path_layer:
            mlp_output = self.drop_path_layer(mlp_output, training=training)
            
        output = x + mlp_output
        
        return output
    
    def get_config(self):
        config = super().get_config()
        config.update({
            "embed_dim": self.embed_dim,
            "num_heads": self.num_heads,
            "mlp_ratio": self.mlp_ratio,
            "dropout": self.dropout,
            "attention_dropout": self.attention_dropout,
            "drop_path": self.drop_path
        })
        return config


class PatchEmbedding(layers.Layer):
    """Enhanced patch embedding with flexible patch extraction"""
    
    def __init__(self, image_size: int, patch_size: int, embed_dim: int,
                 channels: int = 3, **kwargs):
        super().__init__(**kwargs)
        
        self.image_size = image_size
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.channels = channels
        
        # Calculate number of patches
        self.num_patches = (image_size // patch_size) ** 2
        self.patches_per_dim = image_size // patch_size
        
        # Patch extraction via convolution
        self.patch_extraction = layers.Conv2D(
            filters=embed_dim,
            kernel_size=patch_size,
            strides=patch_size,
            padding='valid',
            name='patch_embedding'
        )
        
        # Flatten patches
        self.flatten = layers.Reshape((self.num_patches, embed_dim))
        
    def call(self, inputs):
        # Extract patches
        patches = self.patch_extraction(inputs)
        
        # Flatten to sequence
        patch_embeddings = self.flatten(patches)
        
        return patch_embeddings
    
    def get_config(self):
        config = super().get_config()
        config.update({
            "image_size": self.image_size,
            "patch_size": self.patch_size,
            "embed_dim": self.embed_dim,
            "channels": self.channels
        })
        return config


class PositionalEmbedding(layers.Layer):
    """Learnable positional embeddings"""
    
    def __init__(self, sequence_length: int, embed_dim: int, **kwargs):
        super().__init__(**kwargs)
        self.sequence_length = sequence_length
        self.embed_dim = embed_dim
        
    def build(self, input_shape):
        self.position_embeddings = self.add_weight(
            name="position_embeddings",
            shape=(self.sequence_length, self.embed_dim),
            initializer="random_normal",
            trainable=True
        )
        super().build(input_shape)
        
    def call(self, inputs):
        return inputs + self.position_embeddings
    
    def get_config(self):
        config = super().get_config()
        config.update({
            "sequence_length": self.sequence_length,
            "embed_dim": self.embed_dim
        })
        return config


class VisionTransformerArchitectures:
    """Collection of Vision Transformer architectural variants"""
    
    @staticmethod
    def build_standard_vit(config: VisionTransformerConfig, 
                          channels: int = 3) -> Model:
        """Build standard Vision Transformer"""
        
        inputs = layers.Input(shape=(config.image_size, config.image_size, channels))
        
        # Patch embedding
        patch_embed = PatchEmbedding(
            image_size=config.image_size,
            patch_size=config.patch_size,
            embed_dim=config.embed_dim,
            channels=channels
        )(inputs)
        
        # Add CLS token if specified
        if config.use_cls_token:
            batch_size = tf.shape(inputs)[0]
            cls_token = tf.Variable(
                tf.zeros((1, 1, config.embed_dim)),
                trainable=True,
                name="cls_token"
            )
            cls_tokens = tf.tile(cls_token, [batch_size, 1, 1])
            patch_embed = tf.concat([cls_tokens, patch_embed], axis=1)
            sequence_length = config.num_patches + 1
        else:
            sequence_length = config.num_patches
        
        # Positional embedding
        x = PositionalEmbedding(sequence_length, config.embed_dim)(patch_embed)
        
        # Dropout
        x = layers.Dropout(config.dropout_rate)(x)
        
        # Transformer blocks with varying drop path rates
        drop_path_rates = np.linspace(0, config.drop_path_rate, config.depth)
        
        for i in range(config.depth):
            x = TransformerBlock(
                embed_dim=config.embed_dim,
                num_heads=config.num_heads,
                mlp_ratio=config.mlp_ratio,
                dropout=config.dropout_rate,
                attention_dropout=config.attention_dropout,
                drop_path=drop_path_rates[i],
                layer_norm_eps=config.layer_norm_eps
            )(x)
        
        # Final layer normalization
        x = layers.LayerNormalization(epsilon=config.layer_norm_eps)(x)
        
        # Classification head
        if config.use_cls_token:
            # Use CLS token for classification
            cls_output = x[:, 0]
        else:
            # Global average pooling
            cls_output = layers.GlobalAveragePooling1D()(x)
        
        # Final classification layer
        outputs = layers.Dense(config.num_classes, name='classification_head')(cls_output)
        
        model = Model(inputs, outputs, name='VisionTransformer')
        return model
    
    @staticmethod
    def build_deit(config: VisionTransformerConfig, channels: int = 3) -> Model:
        """Build DeiT (Data-efficient image Transformers)"""
        
        inputs = layers.Input(shape=(config.image_size, config.image_size, channels))
        
        # Patch embedding
        patch_embed = PatchEmbedding(
            image_size=config.image_size,
            patch_size=config.patch_size,
            embed_dim=config.embed_dim,
            channels=channels
        )(inputs)
        
        # Add CLS and distillation tokens
        batch_size = tf.shape(inputs)[0]
        cls_token = tf.Variable(
            tf.zeros((1, 1, config.embed_dim)),
            trainable=True,
            name="cls_token"
        )
        dist_token = tf.Variable(
            tf.zeros((1, 1, config.embed_dim)),
            trainable=True,
            name="dist_token"
        )
        
        cls_tokens = tf.tile(cls_token, [batch_size, 1, 1])
        dist_tokens = tf.tile(dist_token, [batch_size, 1, 1])
        
        x = tf.concat([cls_tokens, dist_tokens, patch_embed], axis=1)
        sequence_length = config.num_patches + 2
        
        # Positional embedding
        x = PositionalEmbedding(sequence_length, config.embed_dim)(x)
        x = layers.Dropout(config.dropout_rate)(x)
        
        # Transformer blocks
        drop_path_rates = np.linspace(0, config.drop_path_rate, config.depth)
        
        for i in range(config.depth):
            x = TransformerBlock(
                embed_dim=config.embed_dim,
                num_heads=config.num_heads,
                mlp_ratio=config.mlp_ratio,
                dropout=config.dropout_rate,
                attention_dropout=config.attention_dropout,
                drop_path=drop_path_rates[i]
            )(x)
        
        # Final layer normalization
        x = layers.LayerNormalization(epsilon=config.layer_norm_eps)(x)
        
        # Dual classification heads
        cls_output = x[:, 0]
        dist_output = x[:, 1]
        
        # Classification outputs
        cls_logits = layers.Dense(config.num_classes, name='cls_head')(cls_output)
        
        if config.use_distillation:
            dist_logits = layers.Dense(config.num_classes, name='dist_head')(dist_output)
            outputs = [cls_logits, dist_logits]
        else:
            outputs = cls_logits
        
        model = Model(inputs, outputs, name='DeiT')
        return model
    
    @staticmethod
    def build_swin_transformer_block(x, dim: int, num_heads: int, 
                                   window_size: int = 7, shift_size: int = 0):
        """Swin Transformer block with shifted window attention"""
        
        # Window partitioning function
        def window_partition(x, window_size):
            B, H, W, C = tf.shape(x)[0], tf.shape(x)[1], tf.shape(x)[2], tf.shape(x)[3]
            x = tf.reshape(x, [B, H // window_size, window_size, 
                              W // window_size, window_size, C])
            windows = tf.transpose(x, [0, 1, 3, 2, 4, 5])
            windows = tf.reshape(windows, [-1, window_size, window_size, C])
            return windows
        
        # Window merging function  
        def window_reverse(windows, window_size, H, W):
            B = tf.shape(windows)[0] // (H * W // window_size // window_size)
            x = tf.reshape(windows, [B, H // window_size, W // window_size,
                                    window_size, window_size, -1])
            x = tf.transpose(x, [0, 1, 3, 2, 4, 5])
            x = tf.reshape(x, [B, H, W, -1])
            return x
        
        # Layer normalization and attention
        shortcut = x
        x = layers.LayerNormalization()(x)
        
        # Cyclic shift for shifted window attention
        if shift_size > 0:
            x = tf.roll(x, shift=[-shift_size, -shift_size], axis=[1, 2])
        
        # Window partition
        H, W = tf.shape(x)[1], tf.shape(x)[2]
        x_windows = window_partition(x, window_size)
        x_windows = tf.reshape(x_windows, [-1, window_size * window_size, dim])
        
        # Multi-head self attention within windows
        attention_layer = MultiHeadSelfAttention(dim, num_heads)
        attn_windows = attention_layer(x_windows)
        
        # Merge windows
        attn_windows = tf.reshape(attn_windows, [-1, window_size, window_size, dim])
        shifted_x = window_reverse(attn_windows, window_size, H, W)
        
        # Reverse cyclic shift
        if shift_size > 0:
            x = tf.roll(shifted_x, shift=[shift_size, shift_size], axis=[1, 2])
        else:
            x = shifted_x
        
        # Residual connection
        x = shortcut + layers.Dropout(0.1)(x)
        
        # MLP block
        shortcut = x
        x = layers.LayerNormalization()(x)
        
        # Flatten for MLP
        original_shape = tf.shape(x)
        x = tf.reshape(x, [-1, dim])
        
        mlp = TransformerMLP(dim, mlp_ratio=4.0)
        x = mlp(x)
        
        # Reshape back
        x = tf.reshape(x, original_shape)
        x = shortcut + layers.Dropout(0.1)(x)
        
        return x
    
    @staticmethod
    def build_hybrid_vit(config: VisionTransformerConfig, channels: int = 3) -> Model:
        """Build Hybrid Vision Transformer with CNN backbone"""
        
        inputs = layers.Input(shape=(config.image_size, config.image_size, channels))
        
        # CNN feature extractor backbone
        x = layers.Conv2D(64, 7, strides=2, padding='same')(inputs)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU()(x)
        x = layers.MaxPooling2D(3, strides=2, padding='same')(x)
        
        # ResNet-like blocks
        for filters in [64, 128, 256]:
            shortcut = x
            
            # Adjust shortcut dimensions if needed
            if x.shape[-1] != filters:
                shortcut = layers.Conv2D(filters, 1)(shortcut)
                shortcut = layers.BatchNormalization()(shortcut)
            
            x = layers.Conv2D(filters, 3, padding='same')(x)
            x = layers.BatchNormalization()(x)
            x = layers.ReLU()(x)
            
            x = layers.Conv2D(filters, 3, padding='same')(x)
            x = layers.BatchNormalization()(x)
            
            x = layers.Add()([x, shortcut])
            x = layers.ReLU()(x)
        
        # Convert feature map to patch embeddings
        feature_map_size = x.shape[1]
        patch_size = config.patch_size
        
        # Adaptive pooling to match patch grid
        if feature_map_size != config.image_size // config.patch_size:
            target_size = config.image_size // config.patch_size
            x = tf.image.resize(x, [target_size, target_size])
        
        # Linear projection to embedding dimension
        x = layers.Conv2D(config.embed_dim, 1)(x)
        
        # Reshape to sequence
        batch_size = tf.shape(x)[0]
        seq_len = tf.shape(x)[1] * tf.shape(x)[2]
        x = tf.reshape(x, [batch_size, seq_len, config.embed_dim])
        
        # Add CLS token
        if config.use_cls_token:
            cls_token = tf.Variable(
                tf.zeros((1, 1, config.embed_dim)),
                trainable=True,
                name="cls_token"
            )
            cls_tokens = tf.tile(cls_token, [batch_size, 1, 1])
            x = tf.concat([cls_tokens, x], axis=1)
            sequence_length = seq_len + 1
        else:
            sequence_length = seq_len
        
        # Positional embedding
        x = PositionalEmbedding(sequence_length, config.embed_dim)(x)
        x = layers.Dropout(config.dropout_rate)(x)
        
        # Transformer blocks
        drop_path_rates = np.linspace(0, config.drop_path_rate, config.depth)
        
        for i in range(config.depth):
            x = TransformerBlock(
                embed_dim=config.embed_dim,
                num_heads=config.num_heads,
                mlp_ratio=config.mlp_ratio,
                dropout=config.dropout_rate,
                attention_dropout=config.attention_dropout,
                drop_path=drop_path_rates[i]
            )(x)
        
        # Final layer normalization
        x = layers.LayerNormalization(epsilon=config.layer_norm_eps)(x)
        
        # Classification head
        if config.use_cls_token:
            cls_output = x[:, 0]
        else:
            cls_output = layers.GlobalAveragePooling1D()(x)
        
        outputs = layers.Dense(config.num_classes, name='classification_head')(cls_output)
        
        model = Model(inputs, outputs, name='HybridVisionTransformer')
        return model


class VisionTransformerTrainer:
    """Advanced training pipeline for Vision Transformers"""
    
    def __init__(self, model: Model, config: VisionTransformerConfig):
        self.model = model
        self.config = config
        self.history = None
        
    def compile_model(self, learning_rate: float = 1e-3, 
                     weight_decay: float = 0.05, use_mixed_precision: bool = False):
        """Compile model with advanced optimization"""
        
        if use_mixed_precision:
            tf.keras.mixed_precision.set_global_policy('mixed_float16')
        
        # AdamW optimizer with weight decay
        optimizer = optimizers.AdamW(
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            beta_1=0.9,
            beta_2=0.999,
            epsilon=1e-8
        )
        
        if use_mixed_precision:
            optimizer = tf.keras.mixed_precision.LossScaleOptimizer(optimizer)
        
        # Compile model
        loss = losses.SparseCategoricalCrossentropy(from_logits=True)
        metrics = ['accuracy', 'top_k_categorical_accuracy']
        
        self.model.compile(
            optimizer=optimizer,
            loss=loss,
            metrics=metrics
        )
        
        logger.info("Model compiled with AdamW optimizer and mixed precision")
    
    def create_learning_rate_schedule(self, initial_lr: float, 
                                    warmup_epochs: int = 10, 
                                    decay_epochs: int = 30):
        """Create cosine annealing with warmup schedule"""
        
        def lr_schedule(epoch):
            if epoch < warmup_epochs:
                # Warmup
                return initial_lr * (epoch + 1) / warmup_epochs
            else:
                # Cosine annealing
                progress = (epoch - warmup_epochs) / (decay_epochs - warmup_epochs)
                progress = min(progress, 1.0)
                return initial_lr * 0.5 * (1 + math.cos(math.pi * progress))
        
        return callbacks.LearningRateScheduler(lr_schedule, verbose=1)
    
    def train(self, train_dataset: tf.data.Dataset, 
              val_dataset: tf.data.Dataset, epochs: int = 100,
              initial_lr: float = 1e-3, warmup_epochs: int = 10):
        """Train Vision Transformer with advanced techniques"""
        
        # Create callbacks
        callbacks_list = [
            # Learning rate scheduling
            self.create_learning_rate_schedule(initial_lr, warmup_epochs, epochs),
            
            # Early stopping
            callbacks.EarlyStopping(
                monitor='val_accuracy',
                patience=20,
                restore_best_weights=True,
                verbose=1
            ),
            
            # Model checkpointing
            callbacks.ModelCheckpoint(
                filepath='best_vit_model.h5',
                monitor='val_accuracy',
                save_best_only=True,
                verbose=1
            ),
            
            # Reduce LR on plateau
            callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=10,
                min_lr=1e-7,
                verbose=1
            )
        ]
        
        logger.info(f"Starting training for {epochs} epochs...")
        
        # Train model
        self.history = self.model.fit(
            train_dataset,
            validation_data=val_dataset,
            epochs=epochs,
            callbacks=callbacks_list,
            verbose=1
        )
        
        logger.info("Training completed successfully")
        return self.history
    
    def evaluate(self, test_dataset: tf.data.Dataset) -> Dict[str, float]:
        """Comprehensive model evaluation"""
        
        logger.info("Evaluating model performance...")
        
        # Basic evaluation
        test_loss, test_accuracy, test_top5_acc = self.model.evaluate(
            test_dataset, verbose=0
        )
        
        # Detailed predictions for additional metrics
        predictions = []
        true_labels = []
        
        for batch_x, batch_y in test_dataset:
            batch_pred = self.model.predict(batch_x, verbose=0)
            predictions.extend(np.argmax(batch_pred, axis=1))
            true_labels.extend(batch_y.numpy())
        
        predictions = np.array(predictions)
        true_labels = np.array(true_labels)
        
        # Calculate detailed metrics
        precision, recall, f1, _ = precision_recall_fscore_support(
            true_labels, predictions, average='macro'
        )
        
        results = {
            'test_loss': test_loss,
            'test_accuracy': test_accuracy,
            'test_top5_accuracy': test_top5_acc,
            'precision': precision,
            'recall': recall,
            'f1_score': f1
        }
        
        logger.info(f"Test Accuracy: {test_accuracy:.4f}")
        logger.info(f"Test Top-5 Accuracy: {test_top5_acc:.4f}")
        logger.info(f"F1 Score: {f1:.4f}")
        
        return results
    
    def visualize_attention_maps(self, sample_images: np.ndarray, 
                               layer_name: str = None, head_idx: int = 0):
        """Visualize attention patterns"""
        
        if layer_name is None:
            # Find the last transformer block
            attention_layers = [layer for layer in self.model.layers 
                              if 'transformer_block' in layer.name]
            if attention_layers:
                layer_name = attention_layers[-1].name
        
        # Create attention model
        attention_model = Model(
            inputs=self.model.input,
            outputs=self.model.get_layer(layer_name).output
        )
        
        # Get attention weights
        attention_output = attention_model(sample_images)
        
        # Visualize attention patterns
        fig, axes = plt.subplots(2, 4, figsize=(16, 8))
        
        for i in range(min(8, len(sample_images))):
            row = i // 4
            col = i % 4
            
            # Original image
            if i < 4:
                axes[0, col].imshow(sample_images[i])
                axes[0, col].set_title(f'Original Image {i+1}')
                axes[0, col].axis('off')
            
            # Attention visualization (simplified)
            if i >= 4:
                attention_weights = attention_output[i-4]
                if self.config.use_cls_token:
                    cls_attention = attention_weights[0, 1:]  # Skip CLS token
                else:
                    cls_attention = tf.reduce_mean(attention_weights, axis=0)
                
                # Reshape to spatial dimensions
                grid_size = int(np.sqrt(len(cls_attention)))
                attention_map = tf.reshape(cls_attention, [grid_size, grid_size])
                attention_map = tf.image.resize(
                    attention_map[..., None], 
                    [self.config.image_size, self.config.image_size]
                )
                
                axes[1, col].imshow(attention_map.numpy().squeeze(), cmap='hot')
                axes[1, col].set_title(f'Attention Map {i-3}')
                axes[1, col].axis('off')
        
        plt.tight_layout()
        plt.show()
    
    def plot_training_curves(self):
        """Plot training history"""
        
        if self.history is None:
            logger.warning("No training history available")
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Training accuracy
        axes[0, 0].plot(self.history.history['accuracy'], label='Training', linewidth=2)
        if 'val_accuracy' in self.history.history:
            axes[0, 0].plot(self.history.history['val_accuracy'], 
                           label='Validation', linewidth=2)
        axes[0, 0].set_title('Model Accuracy', fontsize=14, fontweight='bold')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Training loss
        axes[0, 1].plot(self.history.history['loss'], label='Training', linewidth=2)
        if 'val_loss' in self.history.history:
            axes[0, 1].plot(self.history.history['val_loss'], 
                           label='Validation', linewidth=2)
        axes[0, 1].set_title('Model Loss', fontsize=14, fontweight='bold')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # Top-5 accuracy
        if 'top_k_categorical_accuracy' in self.history.history:
            axes[1, 0].plot(self.history.history['top_k_categorical_accuracy'], 
                           label='Training Top-5', linewidth=2)
        if 'val_top_k_categorical_accuracy' in self.history.history:
            axes[1, 0].plot(self.history.history['val_top_k_categorical_accuracy'], 
                           label='Validation Top-5', linewidth=2)
        axes[1, 0].set_title('Top-5 Accuracy', fontsize=14, fontweight='bold')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Top-5 Accuracy')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # Learning rate
        if 'lr' in self.history.history:
            axes[1, 1].plot(self.history.history['lr'], linewidth=2, color='red')
            axes[1, 1].set_title('Learning Rate Schedule', fontsize=14, fontweight='bold')
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].set_ylabel('Learning Rate')
            axes[1, 1].set_yscale('log')
            axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()


def create_synthetic_image_dataset(num_samples: int = 5000, 
                                 image_size: int = 224, 
                                 num_classes: int = 10) -> Tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset]:
    """Create synthetic image classification dataset for ViT training"""
    
    images = []
    labels = []
    
    for i in range(num_samples):
        label = i % num_classes
        
        # Create base image
        img = np.zeros((image_size, image_size, 3))
        
        # Add class-specific patterns
        if label == 0:  # Geometric shapes
            center = image_size // 2
            radius = image_size // 6
            y, x = np.ogrid[:image_size, :image_size]
            mask = (x - center)**2 + (y - center)**2 <= radius**2
            img[mask] = [1.0, 0.2, 0.2]
            
        elif label == 1:  # Texture patterns
            for y in range(0, image_size, 20):
                for x in range(0, image_size, 20):
                    if (y//20 + x//20) % 2 == 0:
                        img[y:y+20, x:x+20] = [0.2, 1.0, 0.2]
                        
        elif label == 2:  # Gradient patterns
            for i in range(image_size):
                img[i, :, :] = [i/image_size, 0.5, 1.0 - i/image_size]
                
        elif label == 3:  # Random noise patterns
            img = np.random.rand(image_size, image_size, 3)
            img[:, :, 0] *= 0.8  # Red channel
            
        elif label == 4:  # Concentric patterns
            center = image_size // 2
            y, x = np.ogrid[:image_size, :image_size]
            distance = np.sqrt((x - center)**2 + (y - center)**2)
            img[:, :, 0] = np.sin(distance / 10) * 0.5 + 0.5
            img[:, :, 1] = np.cos(distance / 10) * 0.5 + 0.5
            img[:, :, 2] = np.sin(distance / 5) * 0.5 + 0.5
            
        else:  # Mixed patterns
            # Combination of previous patterns
            base = np.random.rand(image_size, image_size, 3) * 0.3
            
            # Add some structure
            for y in range(0, image_size, 30):
                base[y:y+10] = [0.7, 0.3, 0.9]
            
            img = base
        
        # Normalize and add noise
        img = np.clip(img + np.random.normal(0, 0.1, img.shape), 0, 1)
        
        images.append(img.astype(np.float32))
        labels.append(label)
    
    images = np.array(images)
    labels = np.array(labels)
    
    # Split dataset
    train_split = int(0.7 * num_samples)
    val_split = int(0.85 * num_samples)
    
    train_dataset = tf.data.Dataset.from_tensor_slices((
        images[:train_split], labels[:train_split]
    )).batch(32).prefetch(tf.data.AUTOTUNE)
    
    val_dataset = tf.data.Dataset.from_tensor_slices((
        images[train_split:val_split], labels[train_split:val_split]
    )).batch(32).prefetch(tf.data.AUTOTUNE)
    
    test_dataset = tf.data.Dataset.from_tensor_slices((
        images[val_split:], labels[val_split:]
    )).batch(32).prefetch(tf.data.AUTOTUNE)
    
    return train_dataset, val_dataset, test_dataset


def main():
    """Execute comprehensive Vision Transformer experiments"""
    print("=== Vision Transformer Implementation Suite ===\\n")
    
    # Configuration
    config = VisionTransformerConfig(
        image_size=128,  # Reduced for demo
        patch_size=16,
        num_classes=10,
        embed_dim=256,   # Reduced for demo
        depth=6,         # Reduced for demo
        num_heads=8,     # Reduced for demo
        mlp_ratio=4.0,
        dropout_rate=0.1,
        attention_dropout=0.1,
        drop_path_rate=0.1,
        use_cls_token=True,
        use_distillation=False
    )
    
    logger.info(f"ViT Configuration: {config}")
    
    # Create synthetic dataset
    logger.info("Creating synthetic image dataset...")
    train_dataset, val_dataset, test_dataset = create_synthetic_image_dataset(
        num_samples=2000,  # Reduced for demo
        image_size=config.image_size,
        num_classes=config.num_classes
    )
    
    # Build different ViT architectures
    logger.info("\\n=== Building Vision Transformer Variants ===")
    
    architectures = {
        'Standard ViT': VisionTransformerArchitectures.build_standard_vit(config),
        'DeiT': VisionTransformerArchitectures.build_deit(config),
        'Hybrid ViT': VisionTransformerArchitectures.build_hybrid_vit(config)
    }
    
    results = {}
    
    # Train and evaluate each architecture
    for name, model in architectures.items():
        logger.info(f"\\n=== Training {name} ===")
        
        # Create trainer
        trainer = VisionTransformerTrainer(model, config)
        
        # Compile model
        trainer.compile_model(learning_rate=1e-3, weight_decay=0.05)
        
        # Train model (reduced epochs for demo)
        history = trainer.train(
            train_dataset, val_dataset, 
            epochs=10,  # Reduced for demo
            initial_lr=1e-3, 
            warmup_epochs=2
        )
        
        # Evaluate
        evaluation_results = trainer.evaluate(test_dataset)
        results[name] = evaluation_results
        
        # Plot training curves
        trainer.plot_training_curves()
        
        logger.info(f"{name} Results:")
        for metric, value in evaluation_results.items():
            logger.info(f"  {metric}: {value:.4f}")
    
    # Compare results
    logger.info("\\n=== Architecture Comparison ===")
    comparison_df = []
    
    for name, metrics in results.items():
        comparison_df.append({
            'Architecture': name,
            'Test Accuracy': metrics['test_accuracy'],
            'Test Loss': metrics['test_loss'],
            'F1 Score': metrics['f1_score'],
            'Top-5 Accuracy': metrics['test_top5_accuracy'],
            'Parameters': architectures[name].count_params()
        })
    
    import pandas as pd
    df = pd.DataFrame(comparison_df)
    df = df.sort_values('Test Accuracy', ascending=False)
    
    print("\\nArchitecture Comparison:")
    print(df.to_string(index=False, float_format='%.4f'))
    
    # Visualize comparison
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    # Accuracy comparison
    names = df['Architecture'].tolist()
    accuracies = df['Test Accuracy'].tolist()
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c']
    
    bars = axes[0].bar(names, accuracies, color=colors, alpha=0.8)
    axes[0].set_title('Test Accuracy Comparison', fontsize=14, fontweight='bold')
    axes[0].set_ylabel('Accuracy')
    axes[0].tick_params(axis='x', rotation=45)
    axes[0].grid(True, alpha=0.3)
    
    for bar, acc in zip(bars, accuracies):
        axes[0].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.005,
                    f'{acc:.3f}', ha='center', va='bottom', fontweight='bold')
    
    # Parameter comparison
    params = [p/1e6 for p in df['Parameters'].tolist()]
    
    bars = axes[1].bar(names, params, color=colors, alpha=0.8)
    axes[1].set_title('Model Complexity', fontsize=14, fontweight='bold')
    axes[1].set_ylabel('Parameters (Millions)')
    axes[1].tick_params(axis='x', rotation=45)
    axes[1].grid(True, alpha=0.3)
    
    for bar, param in zip(bars, params):
        axes[1].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.1,
                    f'{param:.2f}M', ha='center', va='bottom', fontweight='bold')
    
    # Efficiency score
    efficiency = [acc / (param + 0.1) for acc, param in zip(accuracies, params)]
    
    bars = axes[2].bar(names, efficiency, color=colors, alpha=0.8)
    axes[2].set_title('Efficiency Score (Acc/Params)', fontsize=14, fontweight='bold')
    axes[2].set_ylabel('Efficiency Score')
    axes[2].tick_params(axis='x', rotation=45)
    axes[2].grid(True, alpha=0.3)
    
    for bar, eff in zip(bars, efficiency):
        axes[2].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.01,
                    f'{eff:.3f}', ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.show()
    
    # Architecture insights
    logger.info("\\n=== Vision Transformer Insights ===")
    
    best_model = df.iloc[0]
    logger.info(f"\\nBest performing architecture: {best_model['Architecture']}")
    logger.info(f"Test accuracy: {best_model['Test Accuracy']:.4f}")
    
    print("\\n=== Key Findings ===")
    print("1. Vision Transformers excel at learning global dependencies")
    print("2. Self-attention enables flexible spatial reasoning")
    print("3. Patch-based processing scales well with image resolution")
    print("4. Positional embeddings are crucial for spatial understanding")
    print("5. Hybrid models combine CNN inductive bias with transformer flexibility")
    
    print("\\n=== Architecture Recommendations ===")
    print("• Standard ViT: Best for large-scale datasets with sufficient data")
    print("• DeiT: Excellent for data-efficient training with knowledge distillation")
    print("• Hybrid ViT: Combines CNN features with transformer processing")
    print("• Consider patch size based on image resolution and detail requirements")
    print("• Adjust model depth and width based on computational constraints")


if __name__ == "__main__":
    main()