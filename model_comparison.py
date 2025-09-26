#!/usr/bin/env python3
"""
Comprehensive Model Comparison Suite
Advanced framework for comparing and benchmarking machine learning models
"""

import tensorflow as tf
from tensorflow.keras import layers, Model, optimizers, losses, callbacks
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Tuple, List, Optional, Union, Dict, Any, Callable
from dataclasses import dataclass
import logging
import time
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import cross_val_score
import pandas as pd
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


@dataclass
class ModelConfig:
    """Configuration for model comparison"""
    image_size: int = 32
    num_classes: int = 10
    channels: int = 3
    batch_size: int = 128
    epochs: int = 50
    learning_rate: float = 1e-3
    use_augmentation: bool = True
    validation_split: float = 0.2


class ModelArchitectures:
    """Collection of different model architectures for comparison"""
    
    @staticmethod
    def build_simple_cnn(config: ModelConfig) -> Model:
        """Build simple CNN baseline"""
        
        inputs = layers.Input(shape=(config.image_size, config.image_size, config.channels))
        
        # Simple CNN layers
        x = layers.Conv2D(32, 3, activation='relu', padding='same')(inputs)
        x = layers.MaxPooling2D(2)(x)
        x = layers.Conv2D(64, 3, activation='relu', padding='same')(x)
        x = layers.MaxPooling2D(2)(x)
        x = layers.Conv2D(128, 3, activation='relu', padding='same')(x)
        x = layers.MaxPooling2D(2)(x)
        
        # Classification head
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dropout(0.5)(x)
        outputs = layers.Dense(config.num_classes, activation='softmax')(x)
        
        model = Model(inputs, outputs, name='SimpleCNN')
        return model
    
    @staticmethod
    def build_resnet_block(x, filters: int, strides: int = 1, use_bias: bool = False):
        """ResNet block with residual connections"""
        
        shortcut = x
        
        # First conv block
        x = layers.Conv2D(filters, 3, strides=strides, padding='same', use_bias=use_bias)(x)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU()(x)
        
        # Second conv block
        x = layers.Conv2D(filters, 3, padding='same', use_bias=use_bias)(x)
        x = layers.BatchNormalization()(x)
        
        # Adjust shortcut if needed
        if strides != 1 or shortcut.shape[-1] != filters:
            shortcut = layers.Conv2D(filters, 1, strides=strides, use_bias=use_bias)(shortcut)
            shortcut = layers.BatchNormalization()(shortcut)
        
        # Add residual connection
        x = layers.Add()([x, shortcut])
        x = layers.ReLU()(x)
        
        return x
    
    @staticmethod
    def build_resnet(config: ModelConfig) -> Model:
        """Build ResNet architecture"""
        
        inputs = layers.Input(shape=(config.image_size, config.image_size, config.channels))
        
        # Initial conv
        x = layers.Conv2D(64, 7, strides=2, padding='same', use_bias=False)(inputs)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU()(x)
        x = layers.MaxPooling2D(3, strides=2, padding='same')(x)
        
        # ResNet blocks
        x = ModelArchitectures.build_resnet_block(x, 64)
        x = ModelArchitectures.build_resnet_block(x, 64)
        
        x = ModelArchitectures.build_resnet_block(x, 128, strides=2)
        x = ModelArchitectures.build_resnet_block(x, 128)
        
        x = ModelArchitectures.build_resnet_block(x, 256, strides=2)
        x = ModelArchitectures.build_resnet_block(x, 256)
        
        # Classification head
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dropout(0.5)(x)
        outputs = layers.Dense(config.num_classes, activation='softmax')(x)
        
        model = Model(inputs, outputs, name='ResNet')
        return model
    
    @staticmethod
    def build_densenet_block(x, growth_rate: int = 32, num_layers: int = 4):
        """DenseNet block with dense connections"""
        
        concat_features = [x]
        
        for i in range(num_layers):
            # Bottleneck layer
            x = layers.BatchNormalization()(x)
            x = layers.ReLU()(x)
            x = layers.Conv2D(4 * growth_rate, 1, use_bias=False)(x)
            
            # 3x3 convolution
            x = layers.BatchNormalization()(x)
            x = layers.ReLU()(x)
            x = layers.Conv2D(growth_rate, 3, padding='same', use_bias=False)(x)
            
            concat_features.append(x)
            x = layers.Concatenate()(concat_features)
        
        return x
    
    @staticmethod
    def build_densenet(config: ModelConfig) -> Model:
        """Build DenseNet architecture"""
        
        inputs = layers.Input(shape=(config.image_size, config.image_size, config.channels))
        
        # Initial conv
        x = layers.Conv2D(64, 7, strides=2, padding='same', use_bias=False)(inputs)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU()(x)
        x = layers.MaxPooling2D(3, strides=2, padding='same')(x)
        
        # Dense blocks
        x = ModelArchitectures.build_densenet_block(x, growth_rate=32, num_layers=6)
        
        # Transition layer
        x = layers.BatchNormalization()(x)
        x = layers.ReLU()(x)
        x = layers.Conv2D(128, 1, use_bias=False)(x)
        x = layers.AveragePooling2D(2, strides=2)(x)
        
        x = ModelArchitectures.build_densenet_block(x, growth_rate=32, num_layers=6)
        
        # Final layers
        x = layers.BatchNormalization()(x)
        x = layers.ReLU()(x)
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dropout(0.5)(x)
        outputs = layers.Dense(config.num_classes, activation='softmax')(x)
        
        model = Model(inputs, outputs, name='DenseNet')
        return model
    
    @staticmethod
    def build_mobilenet_block(x, filters: int, strides: int = 1, expansion: int = 6):
        """MobileNetV2 inverted residual block"""
        
        input_filters = x.shape[-1]
        shortcut = x
        
        # Expansion phase
        if expansion != 1:
            x = layers.Conv2D(input_filters * expansion, 1, use_bias=False)(x)
            x = layers.BatchNormalization()(x)
            x = layers.ReLU(6)(x)
        
        # Depthwise convolution
        x = layers.DepthwiseConv2D(3, strides=strides, padding='same', use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU(6)(x)
        
        # Projection phase
        x = layers.Conv2D(filters, 1, use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        
        # Skip connection
        if strides == 1 and input_filters == filters:
            x = layers.Add()([shortcut, x])
        
        return x
    
    @staticmethod
    def build_mobilenet(config: ModelConfig) -> Model:
        """Build MobileNetV2 architecture"""
        
        inputs = layers.Input(shape=(config.image_size, config.image_size, config.channels))
        
        # Initial layer
        x = layers.Conv2D(32, 3, strides=2, padding='same', use_bias=False)(inputs)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU(6)(x)
        
        # Mobile blocks
        block_configs = [
            # (filters, strides, expansion, repeats)
            (16, 1, 1, 1),
            (24, 2, 6, 2),
            (32, 2, 6, 3),
            (64, 2, 6, 4),
            (96, 1, 6, 3),
            (160, 2, 6, 3),
        ]
        
        for filters, strides, expansion, repeats in block_configs:
            for i in range(repeats):
                stride = strides if i == 0 else 1
                x = ModelArchitectures.build_mobilenet_block(x, filters, stride, expansion)
        
        # Final layers
        x = layers.Conv2D(320, 1, use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU(6)(x)
        
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dropout(0.3)(x)
        outputs = layers.Dense(config.num_classes, activation='softmax')(x)
        
        model = Model(inputs, outputs, name='MobileNet')
        return model
    
    @staticmethod
    def build_efficientnet_block(x, filters: int, strides: int = 1, 
                                expansion: int = 6, squeeze_ratio: int = 4):
        """EfficientNet MBConv block with SE attention"""
        
        input_filters = x.shape[-1]
        shortcut = x
        
        # Expansion phase
        if expansion != 1:
            x = layers.Conv2D(input_filters * expansion, 1, use_bias=False)(x)
            x = layers.BatchNormalization()(x)
            x = tf.nn.swish(x)
        
        # Depthwise convolution
        x = layers.DepthwiseConv2D(3, strides=strides, padding='same', use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = tf.nn.swish(x)
        
        # Squeeze and Excitation
        se_filters = max(1, input_filters // squeeze_ratio)
        se = layers.GlobalAveragePooling2D()(x)
        se = layers.Reshape((1, 1, x.shape[-1]))(se)
        se = layers.Conv2D(se_filters, 1, activation='relu')(se)
        se = layers.Conv2D(x.shape[-1], 1, activation='sigmoid')(se)
        x = layers.Multiply()([x, se])
        
        # Output projection
        x = layers.Conv2D(filters, 1, use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        
        # Skip connection
        if strides == 1 and input_filters == filters:
            x = layers.Add()([shortcut, x])
        
        return x
    
    @staticmethod
    def build_efficientnet(config: ModelConfig) -> Model:
        """Build EfficientNet architecture"""
        
        inputs = layers.Input(shape=(config.image_size, config.image_size, config.channels))
        
        # Stem
        x = layers.Conv2D(32, 3, strides=2, padding='same', use_bias=False)(inputs)
        x = layers.BatchNormalization()(x)
        x = tf.nn.swish(x)
        
        # Efficient blocks
        block_configs = [
            # (filters, strides, expansion, repeats)
            (16, 1, 1, 1),
            (24, 2, 6, 2),
            (40, 2, 6, 2),
            (80, 2, 6, 3),
            (112, 1, 6, 3),
            (192, 2, 6, 4),
        ]
        
        for filters, strides, expansion, repeats in block_configs:
            for i in range(repeats):
                stride = strides if i == 0 else 1
                x = ModelArchitectures.build_efficientnet_block(x, filters, stride, expansion)
        
        # Head
        x = layers.Conv2D(320, 1, use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = tf.nn.swish(x)
        
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dropout(0.4)(x)
        outputs = layers.Dense(config.num_classes, activation='softmax')(x)
        
        model = Model(inputs, outputs, name='EfficientNet')
        return model


class ModelComparator:
    """Comprehensive model comparison framework"""
    
    def __init__(self, config: ModelConfig):
        self.config = config
        self.models = {}
        self.histories = {}
        self.results = {}
        self.training_times = {}
        self.model_sizes = {}
    
    def register_model(self, name: str, model: Model):
        """Register a model for comparison"""
        self.models[name] = model
        self.model_sizes[name] = model.count_params()
        logger.info(f"Registered {name} with {model.count_params():,} parameters")
    
    def compile_models(self):
        """Compile all registered models with consistent settings"""
        for name, model in self.models.items():
            model.compile(
                optimizer=optimizers.Adam(learning_rate=self.config.learning_rate),
                loss='sparse_categorical_crossentropy',
                metrics=['accuracy', 'top_k_categorical_accuracy']
            )
            logger.info(f"Compiled {name}")
    
    def train_model(self, name: str, train_data: tf.data.Dataset, 
                   val_data: tf.data.Dataset) -> Dict[str, Any]:
        """Train a single model and record metrics"""
        
        model = self.models[name]
        logger.info(f"Training {name}...")
        
        # Callbacks
        early_stopping = callbacks.EarlyStopping(
            monitor='val_accuracy', patience=10, restore_best_weights=True
        )
        lr_scheduler = callbacks.ReduceLROnPlateau(
            monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6
        )
        
        # Record training time
        start_time = time.time()
        
        # Train model
        history = model.fit(
            train_data,
            validation_data=val_data,
            epochs=self.config.epochs,
            callbacks=[early_stopping, lr_scheduler],
            verbose=0
        )
        
        training_time = time.time() - start_time
        self.training_times[name] = training_time
        
        # Store history
        self.histories[name] = history.history
        
        logger.info(f"Completed training {name} in {training_time:.2f} seconds")
        
        return history.history
    
    def evaluate_model(self, name: str, test_data: tf.data.Dataset) -> Dict[str, float]:
        """Evaluate a single model on test data"""
        
        model = self.models[name]
        logger.info(f"Evaluating {name}...")
        
        # Basic evaluation
        test_loss, test_accuracy, test_top5_acc = model.evaluate(test_data, verbose=0)
        
        # Detailed predictions for additional metrics
        predictions = []
        true_labels = []
        
        for batch_x, batch_y in test_data:
            batch_pred = model.predict(batch_x, verbose=0)
            predictions.extend(np.argmax(batch_pred, axis=1))
            true_labels.extend(batch_y.numpy())
        
        predictions = np.array(predictions)
        true_labels = np.array(true_labels)
        
        # Calculate additional metrics
        per_class_accuracy = []
        for class_idx in range(self.config.num_classes):
            class_mask = true_labels == class_idx
            if np.sum(class_mask) > 0:
                class_acc = np.mean(predictions[class_mask] == true_labels[class_mask])
                per_class_accuracy.append(class_acc)
            else:
                per_class_accuracy.append(0.0)
        
        # Inference time measurement
        start_time = time.time()
        sample_batch = next(iter(test_data.take(1)))
        _ = model.predict(sample_batch[0], verbose=0)
        inference_time = (time.time() - start_time) / len(sample_batch[0])
        
        results = {
            'test_loss': test_loss,
            'test_accuracy': test_accuracy,
            'test_top5_accuracy': test_top5_acc,
            'mean_per_class_accuracy': np.mean(per_class_accuracy),
            'std_per_class_accuracy': np.std(per_class_accuracy),
            'inference_time_per_sample': inference_time,
            'parameters': self.model_sizes[name],
            'training_time': self.training_times[name]
        }
        
        self.results[name] = results
        
        logger.info(f"{name} - Accuracy: {test_accuracy:.4f}, Loss: {test_loss:.4f}")
        
        return results
    
    def train_and_evaluate_all(self, train_data: tf.data.Dataset, 
                              val_data: tf.data.Dataset, 
                              test_data: tf.data.Dataset) -> Dict[str, Dict[str, float]]:
        """Train and evaluate all registered models"""
        
        logger.info("Starting comprehensive model comparison...")
        
        # Compile all models
        self.compile_models()
        
        # Train all models
        for name in self.models.keys():
            self.train_model(name, train_data, val_data)
        
        # Evaluate all models
        for name in self.models.keys():
            self.evaluate_model(name, test_data)
        
        return self.results
    
    def generate_comparison_report(self) -> pd.DataFrame:
        """Generate comprehensive comparison report"""
        
        if not self.results:
            logger.warning("No results available. Please run train_and_evaluate_all first.")
            return pd.DataFrame()
        
        # Create comparison DataFrame
        comparison_data = []
        
        for name, metrics in self.results.items():
            row = {
                'Model': name,
                'Test Accuracy': metrics['test_accuracy'],
                'Test Loss': metrics['test_loss'],
                'Top-5 Accuracy': metrics['test_top5_accuracy'],
                'Per-Class Acc (Mean)': metrics['mean_per_class_accuracy'],
                'Per-Class Acc (Std)': metrics['std_per_class_accuracy'],
                'Parameters (M)': metrics['parameters'] / 1e6,
                'Training Time (s)': metrics['training_time'],
                'Inference Time (ms)': metrics['inference_time_per_sample'] * 1000,
                'Efficiency Score': metrics['test_accuracy'] / (metrics['parameters'] / 1e6)
            }
            comparison_data.append(row)
        
        df = pd.DataFrame(comparison_data)
        df = df.sort_values('Test Accuracy', ascending=False)
        
        return df
    
    def plot_comparison_results(self):
        """Create comprehensive visualization of comparison results"""
        
        if not self.results:
            logger.warning("No results to plot. Please run evaluation first.")
            return
        
        # Create subplots
        fig, axes = plt.subplots(2, 3, figsize=(20, 12))
        
        model_names = list(self.results.keys())
        
        # 1. Accuracy Comparison
        accuracies = [self.results[name]['test_accuracy'] for name in model_names]
        colors = plt.cm.Set3(np.linspace(0, 1, len(model_names)))
        
        bars = axes[0, 0].bar(model_names, accuracies, color=colors, alpha=0.8)
        axes[0, 0].set_title('Test Accuracy Comparison', fontsize=14, fontweight='bold')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].tick_params(axis='x', rotation=45)
        axes[0, 0].grid(True, alpha=0.3)
        
        # Add value labels
        for bar, acc in zip(bars, accuracies):
            axes[0, 0].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.005,
                           f'{acc:.3f}', ha='center', va='bottom', fontweight='bold')
        
        # 2. Model Complexity
        param_counts = [self.results[name]['parameters'] / 1e6 for name in model_names]
        
        bars = axes[0, 1].bar(model_names, param_counts, color=colors, alpha=0.8)
        axes[0, 1].set_title('Model Complexity (Parameters)', fontsize=14, fontweight='bold')
        axes[0, 1].set_ylabel('Parameters (Millions)')
        axes[0, 1].tick_params(axis='x', rotation=45)
        axes[0, 1].grid(True, alpha=0.3)
        
        for bar, params in zip(bars, param_counts):
            axes[0, 1].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.1,
                           f'{params:.2f}M', ha='center', va='bottom', fontweight='bold')
        
        # 3. Training Time
        training_times = [self.results[name]['training_time'] / 60 for name in model_names]  # Convert to minutes
        
        bars = axes[0, 2].bar(model_names, training_times, color=colors, alpha=0.8)
        axes[0, 2].set_title('Training Time', fontsize=14, fontweight='bold')
        axes[0, 2].set_ylabel('Time (minutes)')
        axes[0, 2].tick_params(axis='x', rotation=45)
        axes[0, 2].grid(True, alpha=0.3)
        
        for bar, time_min in zip(bars, training_times):
            axes[0, 2].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 1,
                           f'{time_min:.1f}m', ha='center', va='bottom', fontweight='bold')
        
        # 4. Accuracy vs Parameters Scatter
        axes[1, 0].scatter(param_counts, accuracies, c=colors, s=100, alpha=0.7)
        axes[1, 0].set_xlabel('Parameters (Millions)')
        axes[1, 0].set_ylabel('Test Accuracy')
        axes[1, 0].set_title('Accuracy vs Model Size', fontsize=14, fontweight='bold')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Add labels
        for i, name in enumerate(model_names):
            axes[1, 0].annotate(name, (param_counts[i], accuracies[i]), 
                               xytext=(5, 5), textcoords='offset points', fontsize=10)
        
        # 5. Efficiency Score (Accuracy/Parameters)
        efficiency_scores = [acc / (params + 0.1) for acc, params in zip(accuracies, param_counts)]
        
        bars = axes[1, 1].bar(model_names, efficiency_scores, color=colors, alpha=0.8)
        axes[1, 1].set_title('Efficiency Score (Acc/Params)', fontsize=14, fontweight='bold')
        axes[1, 1].set_ylabel('Efficiency Score')
        axes[1, 1].tick_params(axis='x', rotation=45)
        axes[1, 1].grid(True, alpha=0.3)
        
        for bar, eff in zip(bars, efficiency_scores):
            axes[1, 1].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.001,
                           f'{eff:.3f}', ha='center', va='bottom', fontweight='bold')
        
        # 6. Inference Time
        inference_times = [self.results[name]['inference_time_per_sample'] * 1000 for name in model_names]
        
        bars = axes[1, 2].bar(model_names, inference_times, color=colors, alpha=0.8)
        axes[1, 2].set_title('Inference Time per Sample', fontsize=14, fontweight='bold')
        axes[1, 2].set_ylabel('Time (milliseconds)')
        axes[1, 2].tick_params(axis='x', rotation=45)
        axes[1, 2].grid(True, alpha=0.3)
        
        for bar, inf_time in zip(bars, inference_times):
            axes[1, 2].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.1,
                           f'{inf_time:.2f}ms', ha='center', va='bottom', fontweight='bold')
        
        plt.tight_layout()
        plt.show()
    
    def plot_training_curves(self):
        """Plot training curves for all models"""
        
        if not self.histories:
            logger.warning("No training histories available.")
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Training accuracy
        for name, history in self.histories.items():
            epochs = range(1, len(history['accuracy']) + 1)
            axes[0, 0].plot(epochs, history['accuracy'], label=name, linewidth=2)
        
        axes[0, 0].set_title('Training Accuracy', fontsize=14, fontweight='bold')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Validation accuracy
        for name, history in self.histories.items():
            epochs = range(1, len(history['val_accuracy']) + 1)
            axes[0, 1].plot(epochs, history['val_accuracy'], label=name, linewidth=2)
        
        axes[0, 1].set_title('Validation Accuracy', fontsize=14, fontweight='bold')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Accuracy')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # Training loss
        for name, history in self.histories.items():
            epochs = range(1, len(history['loss']) + 1)
            axes[1, 0].plot(epochs, history['loss'], label=name, linewidth=2)
        
        axes[1, 0].set_title('Training Loss', fontsize=14, fontweight='bold')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Loss')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # Validation loss
        for name, history in self.histories.items():
            epochs = range(1, len(history['val_loss']) + 1)
            axes[1, 1].plot(epochs, history['val_loss'], label=name, linewidth=2)
        
        axes[1, 1].set_title('Validation Loss', fontsize=14, fontweight='bold')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Loss')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()


def create_synthetic_classification_dataset(num_samples: int = 10000, 
                                          image_size: int = 32, 
                                          num_classes: int = 10,
                                          channels: int = 3) -> Tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset]:
    """Create synthetic classification dataset for model comparison"""
    
    # Generate synthetic images with class-specific patterns
    images = []
    labels = []
    
    for i in range(num_samples):
        label = i % num_classes
        
        # Create base image with noise
        img = np.random.rand(image_size, image_size, channels) * 0.3
        
        # Add class-specific patterns
        if label == 0:  # Circles
            center = (image_size // 2, image_size // 2)
            radius = image_size // 4
            y, x = np.ogrid[:image_size, :image_size]
            mask = (x - center[0])**2 + (y - center[1])**2 <= radius**2
            img[mask] = [1.0, 0.2, 0.2]  # Red
            
        elif label == 1:  # Squares
            start, end = image_size // 4, 3 * image_size // 4
            img[start:end, start:end] = [0.2, 1.0, 0.2]  # Green
            
        elif label == 2:  # Triangles
            for y in range(image_size):
                for x in range(image_size):
                    if abs(x - image_size // 2) <= (image_size // 2 - y // 2):
                        img[y, x] = [0.2, 0.2, 1.0]  # Blue
                        
        elif label == 3:  # Horizontal lines
            for y in range(0, image_size, 6):
                img[y:y+2] = [1.0, 1.0, 0.2]  # Yellow
                
        elif label == 4:  # Vertical lines
            for x in range(0, image_size, 6):
                img[:, x:x+2] = [1.0, 0.2, 1.0]  # Magenta
                
        elif label == 5:  # Diagonal pattern
            for i in range(image_size):
                for j in range(image_size):
                    if (i + j) % 8 < 3:
                        img[i, j] = [0.2, 1.0, 1.0]  # Cyan
                        
        elif label == 6:  # Cross pattern
            mid = image_size // 2
            img[mid-3:mid+3, :] = [1.0, 0.5, 0.2]  # Orange
            img[:, mid-3:mid+3] = [1.0, 0.5, 0.2]
            
        elif label == 7:  # Checkerboard
            for y in range(0, image_size, 8):
                for x in range(0, image_size, 8):
                    if (y//8 + x//8) % 2 == 0:
                        img[y:y+8, x:x+8] = [0.8, 0.8, 0.8]  # Gray
                        
        elif label == 8:  # Concentric circles
            center = (image_size // 2, image_size // 2)
            y, x = np.ogrid[:image_size, :image_size]
            for r in range(4, image_size // 2, 6):
                mask = ((x - center[0])**2 + (y - center[1])**2 <= r**2) & \
                       ((x - center[0])**2 + (y - center[1])**2 > (r-3)**2)
                img[mask] = [0.5, 0.2, 0.8]  # Purple
                
        else:  # Random texture
            img = np.random.rand(image_size, image_size, channels)
        
        # Add noise
        img += np.random.normal(0, 0.1, img.shape)
        img = np.clip(img, 0, 1)
        
        images.append(img.astype(np.float32))
        labels.append(label)
    
    # Convert to arrays
    images = np.array(images)
    labels = np.array(labels)
    
    # Split into train/val/test
    train_split = int(0.7 * num_samples)
    val_split = int(0.85 * num_samples)
    
    train_dataset = tf.data.Dataset.from_tensor_slices((
        images[:train_split], labels[:train_split]
    )).batch(128).prefetch(tf.data.AUTOTUNE)
    
    val_dataset = tf.data.Dataset.from_tensor_slices((
        images[train_split:val_split], labels[train_split:val_split]
    )).batch(128).prefetch(tf.data.AUTOTUNE)
    
    test_dataset = tf.data.Dataset.from_tensor_slices((
        images[val_split:], labels[val_split:]
    )).batch(128).prefetch(tf.data.AUTOTUNE)
    
    return train_dataset, val_dataset, test_dataset


def main():
    """Execute comprehensive model comparison experiment"""
    print("=== Comprehensive Model Comparison Suite ===\\n")
    
    # Configuration
    config = ModelConfig(
        image_size=32,
        num_classes=10,
        channels=3,
        batch_size=64,  # Reduced for demo
        epochs=15,      # Reduced for demo
        learning_rate=1e-3,
        use_augmentation=False,  # Simplified for demo
        validation_split=0.2
    )
    
    # Create synthetic dataset
    logger.info("Creating synthetic classification dataset...")
    train_dataset, val_dataset, test_dataset = create_synthetic_classification_dataset(
        num_samples=3000,  # Reduced for demo
        image_size=config.image_size,
        num_classes=config.num_classes,
        channels=config.channels
    )
    
    # Initialize comparator
    comparator = ModelComparator(config)
    
    # Register models for comparison
    logger.info("Building and registering models...")
    
    models_to_compare = {
        'SimpleCNN': ModelArchitectures.build_simple_cnn(config),
        'ResNet': ModelArchitectures.build_resnet(config),
        'DenseNet': ModelArchitectures.build_densenet(config),
        'MobileNet': ModelArchitectures.build_mobilenet(config),
        'EfficientNet': ModelArchitectures.build_efficientnet(config)
    }
    
    # Register all models
    for name, model in models_to_compare.items():
        comparator.register_model(name, model)
    
    # Run comprehensive comparison
    logger.info("\\n=== Running Comprehensive Model Comparison ===")
    results = comparator.train_and_evaluate_all(train_dataset, val_dataset, test_dataset)
    
    # Generate comparison report
    comparison_df = comparator.generate_comparison_report()
    
    # Display results
    logger.info("\\n=== Model Comparison Results ===")
    print("\\nComparison Summary:")
    print(comparison_df.to_string(index=False, float_format='%.4f'))
    
    # Visualize results
    logger.info("\\n=== Generating Visualizations ===")
    comparator.plot_comparison_results()
    comparator.plot_training_curves()
    
    # Detailed analysis
    logger.info("\\n=== Detailed Analysis ===")
    
    best_accuracy = comparison_df.iloc[0]
    logger.info(f"\\nBest Accuracy: {best_accuracy['Model']} ({best_accuracy['Test Accuracy']:.4f})")
    
    most_efficient = comparison_df.loc[comparison_df['Efficiency Score'].idxmax()]
    logger.info(f"Most Efficient: {most_efficient['Model']} (Score: {most_efficient['Efficiency Score']:.4f})")
    
    fastest_training = comparison_df.loc[comparison_df['Training Time (s)'].idxmin()]
    logger.info(f"Fastest Training: {fastest_training['Model']} ({fastest_training['Training Time (s)']:.1f}s)")
    
    fastest_inference = comparison_df.loc[comparison_df['Inference Time (ms)'].idxmin()]
    logger.info(f"Fastest Inference: {fastest_inference['Model']} ({fastest_inference['Inference Time (ms)']:.2f}ms)")
    
    # Architecture summaries
    logger.info("\\n=== Architecture Summaries ===")
    for name, model in models_to_compare.items():
        logger.info(f"\\n{name} Summary:")
        model.summary(line_length=100, print_fn=logger.info)
    
    # Recommendations
    logger.info("\\n=== Recommendations ===")
    
    print("\\n1. ACCURACY LEADER:")
    print(f"   {best_accuracy['Model']} achieved the highest accuracy of {best_accuracy['Test Accuracy']:.4f}")
    
    print("\\n2. EFFICIENCY CHAMPION:")
    print(f"   {most_efficient['Model']} offers the best accuracy-to-parameter ratio")
    
    print("\\n3. SPEED OPTIMIZATION:")
    print(f"   Training: {fastest_training['Model']} trains fastest")
    print(f"   Inference: {fastest_inference['Model']} has lowest inference latency")
    
    print("\\n4. PRACTICAL CONSIDERATIONS:")
    print("   - For mobile deployment: Consider MobileNet or EfficientNet")
    print("   - For high accuracy: ResNet or DenseNet are strong choices")
    print("   - For balanced performance: EfficientNet provides good trade-offs")
    print("   - For rapid prototyping: SimpleCNN offers quick iteration")


if __name__ == "__main__":
    main()