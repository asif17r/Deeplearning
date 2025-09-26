#!/usr/bin/env python3
"""
Advanced Semantic Segmentation Suite
Implements U-Net and variants for pixel-wise classification tasks
"""

import tensorflow as tf
from tensorflow.keras import layers, Model, optimizers, losses, callbacks
import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple, List, Optional, Union, Dict, Any, Callable
from dataclasses import dataclass
import logging
import cv2
from pathlib import Path
from sklearn.metrics import jaccard_score, f1_score
import seaborn as sns

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


@dataclass
class SegmentationConfig:
    """Configuration for segmentation models"""
    input_size: int = 256
    num_classes: int = 2  # Including background
    batch_size: int = 16
    epochs: int = 100
    learning_rate: float = 1e-4
    dropout_rate: float = 0.2
    use_batch_norm: bool = True
    use_attention: bool = False
    deep_supervision: bool = False


class AdvancedLossFunctions:
    """Collection of advanced loss functions for segmentation"""
    
    @staticmethod
    def dice_loss(y_true: tf.Tensor, y_pred: tf.Tensor, 
                 smooth: float = 1e-7) -> tf.Tensor:
        """Dice loss for segmentation"""
        
        # Flatten tensors
        y_true_flat = tf.reshape(y_true, [-1])
        y_pred_flat = tf.reshape(y_pred, [-1])
        
        # Calculate intersection and union
        intersection = tf.reduce_sum(y_true_flat * y_pred_flat)
        union = tf.reduce_sum(y_true_flat) + tf.reduce_sum(y_pred_flat)
        
        # Dice coefficient
        dice = (2.0 * intersection + smooth) / (union + smooth)
        
        return 1.0 - dice
    
    @staticmethod
    def focal_loss(y_true: tf.Tensor, y_pred: tf.Tensor,
                  alpha: float = 0.8, gamma: float = 2.0) -> tf.Tensor:
        """Focal loss for handling class imbalance"""
        
        # Convert to probabilities if needed
        if len(y_pred.shape) > len(y_true.shape):
            y_pred = tf.nn.softmax(y_pred, axis=-1)
        
        # Calculate cross entropy
        ce_loss = tf.nn.sparse_softmax_cross_entropy_with_logits(
            labels=tf.cast(y_true, tf.int32),
            logits=y_pred if len(y_pred.shape) > len(y_true.shape) else y_pred
        )
        
        # Calculate focal weight
        p_t = tf.exp(-ce_loss)
        focal_weight = alpha * tf.pow(1 - p_t, gamma)
        
        return focal_weight * ce_loss
    
    @staticmethod
    def tversky_loss(y_true: tf.Tensor, y_pred: tf.Tensor,
                    alpha: float = 0.5, beta: float = 0.5,
                    smooth: float = 1e-7) -> tf.Tensor:
        """Tversky loss - generalization of Dice loss"""
        
        # Flatten tensors
        y_true_flat = tf.reshape(y_true, [-1])
        y_pred_flat = tf.reshape(y_pred, [-1])
        
        # True positives, false positives, false negatives
        tp = tf.reduce_sum(y_true_flat * y_pred_flat)
        fp = tf.reduce_sum((1 - y_true_flat) * y_pred_flat)
        fn = tf.reduce_sum(y_true_flat * (1 - y_pred_flat))
        
        # Tversky index
        tversky = (tp + smooth) / (tp + alpha * fp + beta * fn + smooth)
        
        return 1.0 - tversky
    
    @staticmethod
    def combined_loss(y_true: tf.Tensor, y_pred: tf.Tensor,
                     dice_weight: float = 0.5, 
                     focal_weight: float = 0.5) -> tf.Tensor:
        """Combined Dice and Focal loss"""
        
        dice = AdvancedLossFunctions.dice_loss(y_true, y_pred)
        focal = AdvancedLossFunctions.focal_loss(y_true, y_pred)
        
        return dice_weight * dice + focal_weight * focal


class AttentionMechanisms:
    """Attention mechanisms for segmentation networks"""
    
    @staticmethod
    def attention_gate(gate_signal: tf.Tensor, skip_connection: tf.Tensor,
                      inter_channels: int) -> tf.Tensor:
        """Attention gate for U-Net++"""
        
        # Ensure compatible dimensions
        gate_conv = layers.Conv2D(inter_channels, 1, strides=1, padding='same')(gate_signal)
        skip_conv = layers.Conv2D(inter_channels, 1, strides=1, padding='same')(skip_connection)
        
        # Resize gate to match skip connection
        gate_shape = tf.shape(gate_signal)
        skip_shape = tf.shape(skip_connection)
        
        if gate_shape[1] != skip_shape[1] or gate_shape[2] != skip_shape[2]:
            gate_conv = layers.UpSampling2D(
                size=(skip_shape[1] // gate_shape[1], skip_shape[2] // gate_shape[2])
            )(gate_conv)
        
        # Add gate and skip features
        add_layer = layers.Add()([gate_conv, skip_conv])
        relu_layer = layers.ReLU()(add_layer)
        
        # Generate attention coefficients
        attention_conv = layers.Conv2D(1, 1, padding='same')(relu_layer)
        attention_sigmoid = layers.Activation('sigmoid')(attention_conv)
        
        # Apply attention to skip connection
        attended_features = layers.Multiply()([skip_connection, attention_sigmoid])
        
        return attended_features
    
    @staticmethod
    def channel_attention(inputs: tf.Tensor, reduction_ratio: int = 16) -> tf.Tensor:
        """Channel attention mechanism"""
        
        channels = inputs.shape[-1]
        
        # Global average pooling
        gap = layers.GlobalAveragePooling2D()(inputs)
        
        # Fully connected layers
        fc1 = layers.Dense(channels // reduction_ratio, activation='relu')(gap)
        fc2 = layers.Dense(channels, activation='sigmoid')(fc1)
        
        # Reshape for multiplication
        attention = layers.Reshape((1, 1, channels))(fc2)
        
        # Apply attention
        attended = layers.Multiply()([inputs, attention])
        
        return attended
    
    @staticmethod
    def spatial_attention(inputs: tf.Tensor) -> tf.Tensor:
        """Spatial attention mechanism"""
        
        # Average and max pooling along channel dimension
        avg_pool = tf.reduce_mean(inputs, axis=-1, keepdims=True)
        max_pool = tf.reduce_max(inputs, axis=-1, keepdims=True)
        
        # Concatenate
        concat = layers.Concatenate(axis=-1)([avg_pool, max_pool])
        
        # Convolution to generate attention map
        attention = layers.Conv2D(1, 7, padding='same', activation='sigmoid')(concat)
        
        # Apply attention
        attended = layers.Multiply()([inputs, attention])
        
        return attended


class SegmentationArchitectures:
    """Collection of segmentation architectures"""
    
    @staticmethod
    def conv_block(inputs: tf.Tensor, filters: int, config: SegmentationConfig,
                  name_prefix: str = "") -> tf.Tensor:
        """Convolutional block with batch normalization and dropout"""
        
        x = layers.Conv2D(
            filters, 3, activation='relu', padding='same',
            kernel_initializer='he_normal', name=f'{name_prefix}_conv1'
        )(inputs)
        
        if config.use_batch_norm:
            x = layers.BatchNormalization(name=f'{name_prefix}_bn1')(x)
        
        x = layers.Conv2D(
            filters, 3, activation='relu', padding='same',
            kernel_initializer='he_normal', name=f'{name_prefix}_conv2'
        )(x)
        
        if config.use_batch_norm:
            x = layers.BatchNormalization(name=f'{name_prefix}_bn2')(x)
        
        if config.dropout_rate > 0:
            x = layers.Dropout(config.dropout_rate, name=f'{name_prefix}_dropout')(x)
        
        return x
    
    @classmethod
    def build_unet(cls, config: SegmentationConfig) -> Model:
        """Build standard U-Net architecture"""
        
        inputs = layers.Input((config.input_size, config.input_size, 3))
        
        # Encoder (contracting path)
        conv1 = cls.conv_block(inputs, 64, config, 'enc1')
        pool1 = layers.MaxPooling2D(2)(conv1)
        
        conv2 = cls.conv_block(pool1, 128, config, 'enc2')
        pool2 = layers.MaxPooling2D(2)(conv2)
        
        conv3 = cls.conv_block(pool2, 256, config, 'enc3')
        pool3 = layers.MaxPooling2D(2)(conv3)
        
        conv4 = cls.conv_block(pool3, 512, config, 'enc4')
        pool4 = layers.MaxPooling2D(2)(conv4)
        
        # Bottleneck
        conv5 = cls.conv_block(pool4, 1024, config, 'bottleneck')
        
        # Decoder (expanding path)
        up6 = layers.UpSampling2D(2)(conv5)
        up6 = layers.Conv2D(512, 2, activation='relu', padding='same', 
                           kernel_initializer='he_normal')(up6)
        merge6 = layers.Concatenate()([conv4, up6])
        conv6 = cls.conv_block(merge6, 512, config, 'dec4')
        
        up7 = layers.UpSampling2D(2)(conv6)
        up7 = layers.Conv2D(256, 2, activation='relu', padding='same',
                           kernel_initializer='he_normal')(up7)
        merge7 = layers.Concatenate()([conv3, up7])
        conv7 = cls.conv_block(merge7, 256, config, 'dec3')
        
        up8 = layers.UpSampling2D(2)(conv7)
        up8 = layers.Conv2D(128, 2, activation='relu', padding='same',
                           kernel_initializer='he_normal')(up8)
        merge8 = layers.Concatenate()([conv2, up8])
        conv8 = cls.conv_block(merge8, 128, config, 'dec2')
        
        up9 = layers.UpSampling2D(2)(conv8)
        up9 = layers.Conv2D(64, 2, activation='relu', padding='same',
                           kernel_initializer='he_normal')(up9)
        merge9 = layers.Concatenate()([conv1, up9])
        conv9 = cls.conv_block(merge9, 64, config, 'dec1')
        
        # Output layer
        outputs = layers.Conv2D(config.num_classes, 1, 
                              activation='softmax' if config.num_classes > 1 else 'sigmoid',
                              name='output')(conv9)
        
        model = Model(inputs=inputs, outputs=outputs, name='UNet')
        
        return model
    
    @classmethod
    def build_attention_unet(cls, config: SegmentationConfig) -> Model:
        """Build U-Net with attention gates"""
        
        inputs = layers.Input((config.input_size, config.input_size, 3))
        
        # Encoder
        conv1 = cls.conv_block(inputs, 64, config, 'enc1')
        pool1 = layers.MaxPooling2D(2)(conv1)
        
        conv2 = cls.conv_block(pool1, 128, config, 'enc2')
        pool2 = layers.MaxPooling2D(2)(conv2)
        
        conv3 = cls.conv_block(pool2, 256, config, 'enc3')
        pool3 = layers.MaxPooling2D(2)(conv3)
        
        conv4 = cls.conv_block(pool3, 512, config, 'enc4')
        pool4 = layers.MaxPooling2D(2)(conv4)
        
        # Bottleneck
        conv5 = cls.conv_block(pool4, 1024, config, 'bottleneck')
        
        # Decoder with attention
        up6 = layers.UpSampling2D(2)(conv5)
        up6 = layers.Conv2D(512, 2, activation='relu', padding='same',
                           kernel_initializer='he_normal')(up6)
        
        # Attention gate
        att4 = AttentionMechanisms.attention_gate(conv5, conv4, 256)
        merge6 = layers.Concatenate()([att4, up6])
        conv6 = cls.conv_block(merge6, 512, config, 'dec4')
        
        up7 = layers.UpSampling2D(2)(conv6)
        up7 = layers.Conv2D(256, 2, activation='relu', padding='same',
                           kernel_initializer='he_normal')(up7)
        
        att3 = AttentionMechanisms.attention_gate(conv6, conv3, 128)
        merge7 = layers.Concatenate()([att3, up7])
        conv7 = cls.conv_block(merge7, 256, config, 'dec3')
        
        up8 = layers.UpSampling2D(2)(conv7)
        up8 = layers.Conv2D(128, 2, activation='relu', padding='same',
                           kernel_initializer='he_normal')(up8)
        
        att2 = AttentionMechanisms.attention_gate(conv7, conv2, 64)
        merge8 = layers.Concatenate()([att2, up8])
        conv8 = cls.conv_block(merge8, 128, config, 'dec2')
        
        up9 = layers.UpSampling2D(2)(conv8)
        up9 = layers.Conv2D(64, 2, activation='relu', padding='same',
                           kernel_initializer='he_normal')(up9)
        
        att1 = AttentionMechanisms.attention_gate(conv8, conv1, 32)
        merge9 = layers.Concatenate()([att1, up9])
        conv9 = cls.conv_block(merge9, 64, config, 'dec1')
        
        # Output
        outputs = layers.Conv2D(config.num_classes, 1,
                              activation='softmax' if config.num_classes > 1 else 'sigmoid',
                              name='output')(conv9)
        
        model = Model(inputs=inputs, outputs=outputs, name='AttentionUNet')
        
        return model
    
    @classmethod
    def build_res_unet(cls, config: SegmentationConfig) -> Model:
        """Build Residual U-Net"""
        
        def res_conv_block(inputs, filters, name_prefix):
            """Residual convolutional block"""
            
            # First path
            x = layers.Conv2D(filters, 3, padding='same', 
                             kernel_initializer='he_normal',
                             name=f'{name_prefix}_conv1')(inputs)
            if config.use_batch_norm:
                x = layers.BatchNormalization(name=f'{name_prefix}_bn1')(x)
            x = layers.ReLU(name=f'{name_prefix}_relu1')(x)
            
            x = layers.Conv2D(filters, 3, padding='same',
                             kernel_initializer='he_normal',
                             name=f'{name_prefix}_conv2')(x)
            if config.use_batch_norm:
                x = layers.BatchNormalization(name=f'{name_prefix}_bn2')(x)
            
            # Skip connection
            if inputs.shape[-1] != filters:
                shortcut = layers.Conv2D(filters, 1, padding='same',
                                       kernel_initializer='he_normal',
                                       name=f'{name_prefix}_shortcut')(inputs)
            else:
                shortcut = inputs
            
            # Add and activate
            x = layers.Add(name=f'{name_prefix}_add')([x, shortcut])
            x = layers.ReLU(name=f'{name_prefix}_relu2')(x)
            
            if config.dropout_rate > 0:
                x = layers.Dropout(config.dropout_rate, 
                                 name=f'{name_prefix}_dropout')(x)
            
            return x
        
        inputs = layers.Input((config.input_size, config.input_size, 3))
        
        # Initial convolution
        x = layers.Conv2D(64, 7, strides=1, padding='same',
                         kernel_initializer='he_normal')(inputs)
        if config.use_batch_norm:
            x = layers.BatchNormalization()(x)
        x = layers.ReLU()(x)
        
        # Encoder
        conv1 = res_conv_block(x, 64, 'enc1')
        pool1 = layers.MaxPooling2D(2)(conv1)
        
        conv2 = res_conv_block(pool1, 128, 'enc2')
        pool2 = layers.MaxPooling2D(2)(conv2)
        
        conv3 = res_conv_block(pool2, 256, 'enc3')
        pool3 = layers.MaxPooling2D(2)(conv3)
        
        conv4 = res_conv_block(pool3, 512, 'enc4')
        pool4 = layers.MaxPooling2D(2)(conv4)
        
        # Bottleneck
        conv5 = res_conv_block(pool4, 1024, 'bottleneck')
        
        # Decoder
        up6 = layers.UpSampling2D(2)(conv5)
        up6 = layers.Conv2D(512, 2, activation='relu', padding='same',
                           kernel_initializer='he_normal')(up6)
        merge6 = layers.Concatenate()([conv4, up6])
        conv6 = res_conv_block(merge6, 512, 'dec4')
        
        up7 = layers.UpSampling2D(2)(conv6)
        up7 = layers.Conv2D(256, 2, activation='relu', padding='same',
                           kernel_initializer='he_normal')(up7)
        merge7 = layers.Concatenate()([conv3, up7])
        conv7 = res_conv_block(merge7, 256, 'dec3')
        
        up8 = layers.UpSampling2D(2)(conv7)
        up8 = layers.Conv2D(128, 2, activation='relu', padding='same',
                           kernel_initializer='he_normal')(up8)
        merge8 = layers.Concatenate()([conv2, up8])
        conv8 = res_conv_block(merge8, 128, 'dec2')
        
        up9 = layers.UpSampling2D(2)(conv8)
        up9 = layers.Conv2D(64, 2, activation='relu', padding='same',
                           kernel_initializer='he_normal')(up9)
        merge9 = layers.Concatenate()([conv1, up9])
        conv9 = res_conv_block(merge9, 64, 'dec1')
        
        # Output
        outputs = layers.Conv2D(config.num_classes, 1,
                              activation='softmax' if config.num_classes > 1 else 'sigmoid',
                              name='output')(conv9)
        
        model = Model(inputs=inputs, outputs=outputs, name='ResUNet')
        
        return model


class SegmentationMetrics:
    """Evaluation metrics for segmentation"""
    
    @staticmethod
    def iou_score(y_true: tf.Tensor, y_pred: tf.Tensor, 
                 smooth: float = 1e-7) -> tf.Tensor:
        """Intersection over Union (IoU) metric"""
        
        # Flatten tensors
        y_true_flat = tf.reshape(y_true, [-1])
        y_pred_flat = tf.reshape(y_pred, [-1])
        
        # Calculate intersection and union
        intersection = tf.reduce_sum(y_true_flat * y_pred_flat)
        union = tf.reduce_sum(y_true_flat) + tf.reduce_sum(y_pred_flat) - intersection
        
        # IoU
        iou = (intersection + smooth) / (union + smooth)
        
        return iou
    
    @staticmethod
    def dice_coefficient(y_true: tf.Tensor, y_pred: tf.Tensor,
                        smooth: float = 1e-7) -> tf.Tensor:
        """Dice coefficient metric"""
        
        y_true_flat = tf.reshape(y_true, [-1])
        y_pred_flat = tf.reshape(y_pred, [-1])
        
        intersection = tf.reduce_sum(y_true_flat * y_pred_flat)
        union = tf.reduce_sum(y_true_flat) + tf.reduce_sum(y_pred_flat)
        
        dice = (2.0 * intersection + smooth) / (union + smooth)
        
        return dice
    
    @staticmethod
    def pixel_accuracy(y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
        """Pixel accuracy metric"""
        
        # Convert predictions to binary
        y_pred_binary = tf.cast(y_pred > 0.5, tf.float32)
        
        # Calculate accuracy
        correct_pixels = tf.cast(tf.equal(y_true, y_pred_binary), tf.float32)
        accuracy = tf.reduce_mean(correct_pixels)
        
        return accuracy


class SegmentationTrainer:
    """Training pipeline for segmentation models"""
    
    def __init__(self, config: SegmentationConfig):
        self.config = config
        self.model = None
        self.history = None
    
    def build_model(self, architecture: str = 'unet') -> Model:
        """Build segmentation model"""
        
        if architecture == 'unet':
            self.model = SegmentationArchitectures.build_unet(self.config)
        elif architecture == 'attention_unet':
            self.model = SegmentationArchitectures.build_attention_unet(self.config)
        elif architecture == 'res_unet':
            self.model = SegmentationArchitectures.build_res_unet(self.config)
        else:
            raise ValueError(f"Unknown architecture: {architecture}")
        
        return self.model
    
    def compile_model(self, loss_function: str = 'combined'):
        """Compile model with optimizer, loss, and metrics"""
        
        # Choose loss function
        if loss_function == 'dice':
            loss_fn = AdvancedLossFunctions.dice_loss
        elif loss_function == 'focal':
            loss_fn = AdvancedLossFunctions.focal_loss
        elif loss_function == 'tversky':
            loss_fn = AdvancedLossFunctions.tversky_loss
        elif loss_function == 'combined':
            loss_fn = AdvancedLossFunctions.combined_loss
        else:
            loss_fn = 'sparse_categorical_crossentropy'
        
        # Compile model
        self.model.compile(
            optimizer=optimizers.Adam(learning_rate=self.config.learning_rate),
            loss=loss_fn,
            metrics=[
                SegmentationMetrics.iou_score,
                SegmentationMetrics.dice_coefficient,
                SegmentationMetrics.pixel_accuracy
            ]
        )
    
    def create_callbacks(self) -> List[callbacks.Callback]:
        """Create training callbacks"""
        
        return [
            callbacks.EarlyStopping(
                monitor='val_loss', patience=15, restore_best_weights=True
            ),
            callbacks.ReduceLROnPlateau(
                monitor='val_loss', patience=8, factor=0.5, min_lr=1e-7
            ),
            callbacks.ModelCheckpoint(
                'best_segmentation_model.h5',
                save_best_only=True, monitor='val_iou_score', mode='max'
            )
        ]
    
    def train(self, train_data, validation_data) -> tf.keras.callbacks.History:
        """Train the segmentation model"""
        
        callbacks_list = self.create_callbacks()
        
        self.history = self.model.fit(
            train_data,
            validation_data=validation_data,
            epochs=self.config.epochs,
            batch_size=self.config.batch_size,
            callbacks=callbacks_list,
            verbose=1
        )
        
        return self.history


class SegmentationVisualizer:
    """Visualization utilities for segmentation results"""
    
    def __init__(self, class_names: Optional[List[str]] = None):
        self.class_names = class_names or ['Background', 'Foreground']
        self.colors = plt.cm.Set1(np.linspace(0, 1, len(self.class_names)))
    
    def plot_segmentation_results(self, images: np.ndarray, 
                                masks: np.ndarray, 
                                predictions: np.ndarray,
                                num_samples: int = 4):
        """Plot segmentation results"""
        
        fig, axes = plt.subplots(num_samples, 3, figsize=(12, 4 * num_samples))
        
        for i in range(min(num_samples, len(images))):
            # Original image
            axes[i, 0].imshow(images[i])
            axes[i, 0].set_title('Original Image')
            axes[i, 0].axis('off')
            
            # Ground truth mask
            if len(masks.shape) > 3:
                mask_viz = np.argmax(masks[i], axis=-1)
            else:
                mask_viz = masks[i]
                
            axes[i, 1].imshow(mask_viz, cmap='gray')
            axes[i, 1].set_title('Ground Truth')
            axes[i, 1].axis('off')
            
            # Prediction
            if len(predictions.shape) > 3:
                pred_viz = np.argmax(predictions[i], axis=-1)
            else:
                pred_viz = (predictions[i] > 0.5).astype(int)
                
            axes[i, 2].imshow(pred_viz, cmap='gray')
            axes[i, 2].set_title('Prediction')
            axes[i, 2].axis('off')
        
        plt.tight_layout()
        plt.show()
    
    def plot_overlay_results(self, images: np.ndarray,
                           predictions: np.ndarray,
                           num_samples: int = 4,
                           alpha: float = 0.3):
        """Plot predictions overlaid on original images"""
        
        fig, axes = plt.subplots(2, num_samples, figsize=(4 * num_samples, 8))
        
        for i in range(min(num_samples, len(images))):
            # Original image
            axes[0, i].imshow(images[i])
            axes[0, i].set_title(f'Original {i+1}')
            axes[0, i].axis('off')
            
            # Overlay
            overlay = images[i].copy()
            
            if len(predictions.shape) > 3:
                pred_mask = np.argmax(predictions[i], axis=-1)
            else:
                pred_mask = (predictions[i] > 0.5).astype(int)
            
            # Create colored overlay
            colored_mask = np.zeros_like(overlay)
            for class_id in range(1, len(self.class_names)):  # Skip background
                mask = pred_mask == class_id
                colored_mask[mask] = self.colors[class_id][:3]
            
            # Blend with original image
            blended = overlay * (1 - alpha) + colored_mask * alpha
            
            axes[1, i].imshow(blended)
            axes[1, i].set_title(f'Overlay {i+1}')
            axes[1, i].axis('off')
        
        plt.tight_layout()
        plt.show()
    
    def plot_training_curves(self, history: tf.keras.callbacks.History):
        """Plot training curves"""
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Loss
        axes[0, 0].plot(history.history['loss'], label='Training Loss')
        if 'val_loss' in history.history:
            axes[0, 0].plot(history.history['val_loss'], label='Validation Loss')
        axes[0, 0].set_title('Model Loss')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # IoU Score
        axes[0, 1].plot(history.history['iou_score'], label='Training IoU')
        if 'val_iou_score' in history.history:
            axes[0, 1].plot(history.history['val_iou_score'], label='Validation IoU')
        axes[0, 1].set_title('IoU Score')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('IoU')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # Dice Coefficient
        axes[1, 0].plot(history.history['dice_coefficient'], label='Training Dice')
        if 'val_dice_coefficient' in history.history:
            axes[1, 0].plot(history.history['val_dice_coefficient'], label='Validation Dice')
        axes[1, 0].set_title('Dice Coefficient')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Dice')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # Pixel Accuracy
        axes[1, 1].plot(history.history['pixel_accuracy'], label='Training Accuracy')
        if 'val_pixel_accuracy' in history.history:
            axes[1, 1].plot(history.history['val_pixel_accuracy'], label='Validation Accuracy')
        axes[1, 1].set_title('Pixel Accuracy')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Accuracy')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()


def create_synthetic_segmentation_data(num_samples: int, 
                                     image_size: int = 256,
                                     num_classes: int = 2) -> Tuple[np.ndarray, np.ndarray]:
    """Create synthetic segmentation data for demonstration"""
    
    images = []
    masks = []
    
    for _ in range(num_samples):
        # Create random image
        image = np.random.rand(image_size, image_size, 3)
        
        # Create simple geometric mask
        mask = np.zeros((image_size, image_size), dtype=np.int32)
        
        # Add random circles and rectangles
        num_objects = np.random.randint(1, 4)
        
        for obj_id in range(1, min(num_objects + 1, num_classes)):
            if np.random.rand() > 0.5:  # Circle
                center = (np.random.randint(50, image_size - 50),
                         np.random.randint(50, image_size - 50))
                radius = np.random.randint(20, 50)
                cv2.circle(mask, center, radius, obj_id, -1)
            else:  # Rectangle
                pt1 = (np.random.randint(0, image_size // 2),
                      np.random.randint(0, image_size // 2))
                pt2 = (np.random.randint(image_size // 2, image_size),
                      np.random.randint(image_size // 2, image_size))
                cv2.rectangle(mask, pt1, pt2, obj_id, -1)
        
        images.append(image)
        masks.append(mask)
    
    return np.array(images, dtype=np.float32), np.array(masks, dtype=np.int32)


def main():
    """Execute comprehensive segmentation analysis"""
    print("=== Advanced Semantic Segmentation Suite ===\\n")
    
    # Configuration
    config = SegmentationConfig(
        input_size=256,
        num_classes=3,  # Background + 2 object classes
        batch_size=8,   # Reduced for demo
        epochs=20,      # Reduced for demo
        learning_rate=1e-4,
        dropout_rate=0.2,
        use_batch_norm=True,
        use_attention=False
    )
    
    # Create synthetic dataset
    logger.info("Creating synthetic segmentation dataset...")
    train_images, train_masks = create_synthetic_segmentation_data(200, config.input_size, config.num_classes)
    val_images, val_masks = create_synthetic_segmentation_data(50, config.input_size, config.num_classes)
    
    # Convert to one-hot encoding for multi-class
    train_masks_onehot = tf.keras.utils.to_categorical(train_masks, config.num_classes)
    val_masks_onehot = tf.keras.utils.to_categorical(val_masks, config.num_classes)
    
    # Create tf.data datasets
    train_dataset = tf.data.Dataset.from_tensor_slices((train_images, train_masks_onehot))
    train_dataset = train_dataset.batch(config.batch_size).prefetch(tf.data.AUTOTUNE)
    
    val_dataset = tf.data.Dataset.from_tensor_slices((val_images, val_masks_onehot))
    val_dataset = val_dataset.batch(config.batch_size).prefetch(tf.data.AUTOTUNE)
    
    # Test different architectures
    architectures = ['unet', 'attention_unet', 'res_unet']
    results = {}
    
    for arch in architectures:
        logger.info(f"\\n=== Training {arch.upper()} ===")
        
        # Initialize trainer
        trainer = SegmentationTrainer(config)
        
        # Build and compile model
        model = trainer.build_model(arch)
        trainer.compile_model('combined')
        
        logger.info(f"Model parameters: {model.count_params():,}")
        
        # Train model (simplified for demo - just one epoch)
        logger.info(f"Training {arch}...")
        model.fit(train_dataset, validation_data=val_dataset, epochs=1, verbose=0)
        
        # Make predictions
        predictions = model.predict(val_images[:4], verbose=0)
        
        # Store results
        results[arch] = {
            'model': model,
            'predictions': predictions
        }
    
    # Visualizations
    logger.info("\\n=== Generating Visualizations ===")
    
    visualizer = SegmentationVisualizer(['Background', 'Object1', 'Object2'])
    
    # Show results for each architecture
    for arch, result in results.items():
        logger.info(f"\\nVisualizing {arch} results...")
        visualizer.plot_segmentation_results(
            val_images[:4], 
            val_masks_onehot[:4], 
            result['predictions'],
            num_samples=4
        )
        
        visualizer.plot_overlay_results(
            val_images[:4],
            result['predictions'],
            num_samples=4
        )
    
    # Print architecture comparison
    logger.info("\\n=== Architecture Comparison ===")
    for arch, result in results.items():
        model = result['model']
        logger.info(f"\\n{arch.upper()}:")
        logger.info(f"  Parameters: {model.count_params():,}")
        logger.info(f"  Layers: {len(model.layers)}")
        logger.info(f"  Memory usage: ~{model.count_params() * 4 / 1024**2:.1f} MB")


if __name__ == "__main__":
    main()