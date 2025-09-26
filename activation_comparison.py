#!/usr/bin/env python3
"""
Neural Architecture Performance Analysis Suite
Evaluates different activation functions across multiple pre-trained architectures
"""

import tensorflow as tf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from time import perf_counter
from typing import List, Tuple, Dict, Any
from dataclasses import dataclass

# Architecture imports
from tensorflow.keras.applications import (
    VGG16, ResNet50, ResNet101, NASNetMobile, EfficientNetV2B0,
    DenseNet121, InceptionV3, Xception, MobileNetV2, ResNet152V2
)
from tensorflow.keras.models import Model
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import to_categorical


@dataclass
class ModelConfig:
    """Configuration for model evaluation"""
    name: str
    constructor: Any
    input_size: Tuple[int, int] = (224, 224)
    preprocess_fn: str = 'resnet'


class DataPreprocessor:
    """Handles data loading and preprocessing operations"""
    
    def __init__(self, class_subset_size: int = 20):
        self.class_count = class_subset_size
        self.label_remapping = {}
        
    def load_and_filter_cifar100(self) -> Tuple[np.ndarray, ...]:
        """Load CIFAR-100 and filter to subset of classes"""
        (x_train_raw, y_train_raw), (x_test_raw, y_test_raw) = tf.keras.datasets.cifar100.load_data(label_mode='fine')
        
        target_classes = list(range(self.class_count))
        
        # Filter training data
        train_mask = np.isin(y_train_raw, target_classes).flatten()
        x_train_filtered = x_train_raw[train_mask]
        y_train_filtered = y_train_raw[train_mask]
        
        # Filter test data  
        test_mask = np.isin(y_test_raw, target_classes).flatten()
        x_test_filtered = x_test_raw[test_mask]
        y_test_filtered = y_test_raw[test_mask]
        
        # Remap labels to sequential range
        self.label_remapping = {original: new for new, original in enumerate(target_classes)}
        y_train_remapped = np.vectorize(self.label_remapping.get)(y_train_filtered)
        y_test_remapped = np.vectorize(self.label_remapping.get)(y_test_filtered)
        
        return x_train_filtered, y_train_remapped, x_test_filtered, y_test_remapped
    
    def visualize_samples(self, images: np.ndarray, labels: np.ndarray, count: int = 9):
        """Display sample images with labels"""
        plt.figure(figsize=(10, 6))
        for idx in range(min(count, len(images))):
            plt.subplot(3, 3, idx + 1)
            plt.imshow(images[idx])
            plt.title(f'Class: {labels[idx]}')
            plt.axis('off')
        plt.tight_layout()
        plt.show()


class ImageProcessor:
    """Handles image preprocessing for different architectures"""
    
    @staticmethod
    def apply_augmentation(image: tf.Tensor) -> tf.Tensor:
        """Apply data augmentation during training"""
        image = tf.image.random_flip_left_right(image)
        image = tf.image.random_brightness(image, max_delta=0.1)
        image = tf.image.random_contrast(image, lower=0.9, upper=1.1)
        return image
    
    @staticmethod
    def resize_and_preprocess(image: tf.Tensor, label: tf.Tensor, 
                            model_config: ModelConfig, is_training: bool = False) -> Tuple[tf.Tensor, tf.Tensor]:
        """Resize and preprocess images based on model requirements"""
        
        # Resize based on model requirements
        image = tf.image.resize(image, model_config.input_size)
        
        # Apply augmentation if training
        if is_training:
            image = ImageProcessor.apply_augmentation(image)
        
        # Model-specific preprocessing
        if model_config.name in ['InceptionV3', 'Xception']:
            image = tf.keras.applications.inception_v3.preprocess_input(image)
        elif model_config.name == 'EfficientNetV2B0':
            image = tf.keras.applications.efficientnet_v2.preprocess_input(image)
        elif model_config.name == 'NASNetMobile':
            image = tf.keras.applications.nasnet.preprocess_input(image)
        elif model_config.name == 'MobileNetV2':
            image = tf.keras.applications.mobilenet_v2.preprocess_input(image)
        elif model_config.name == 'DenseNet121':
            image = tf.keras.applications.densenet.preprocess_input(image)
        elif model_config.name == 'VGG16':
            image = tf.keras.applications.vgg16.preprocess_input(image)
        elif model_config.name == 'ResNet152V2':
            image = tf.keras.applications.resnet_v2.preprocess_input(image)
        else:
            image = tf.keras.applications.resnet50.preprocess_input(image)
            
        return image, label


class ArchitectureEvaluator:
    """Evaluates different architectures with various activation functions"""
    
    def __init__(self, num_classes: int, batch_size: int = 32):
        self.num_classes = num_classes
        self.batch_size = batch_size
        self.evaluation_results = []
        
        # Define model configurations
        self.model_configs = [
            ModelConfig('VGG16', VGG16),
            ModelConfig('ResNet50', ResNet50),
            ModelConfig('ResNet152V2', ResNet152V2),
            ModelConfig('NASNetMobile', NASNetMobile),
            ModelConfig('EfficientNetV2B0', EfficientNetV2B0),
            ModelConfig('MobileNetV2', MobileNetV2),
            ModelConfig('DenseNet121', DenseNet121),
            ModelConfig('InceptionV3', InceptionV3, input_size=(299, 299)),
            ModelConfig('Xception', Xception, input_size=(299, 299)),
            ModelConfig('ResNet101', ResNet101),
        ]
        
        self.activation_variants = ["softmax", "relu", "tanh", "sigmoid"]
    
    def build_transfer_model(self, config: ModelConfig, activation: str) -> Model:
        """Construct transfer learning model with specified activation"""
        input_shape = (*config.input_size, 3)
        
        # Load pre-trained base
        base_architecture = config.constructor(
            weights='imagenet', 
            include_top=False, 
            input_shape=input_shape
        )
        base_architecture.trainable = False
        
        # Add classification head
        features = base_architecture.output
        pooled = GlobalAveragePooling2D()(features)
        hidden = Dense(128, activation='relu')(pooled)
        regularized = Dropout(0.3)(hidden)
        predictions = Dense(self.num_classes, activation=activation, dtype='float32')(regularized)
        
        model = Model(inputs=base_architecture.input, outputs=predictions)
        return model
    
    def prepare_datasets(self, x_train: np.ndarray, y_train: np.ndarray, 
                        x_test: np.ndarray, y_test: np.ndarray, 
                        config: ModelConfig) -> Tuple[tf.data.Dataset, tf.data.Dataset]:
        """Prepare training and validation datasets"""
        
        # Convert to categorical
        y_train_cat = to_categorical(y_train, self.num_classes)
        y_test_cat = to_categorical(y_test, self.num_classes)
        
        # Create datasets
        train_ds = tf.data.Dataset.from_tensor_slices((x_train, y_train_cat))
        test_ds = tf.data.Dataset.from_tensor_slices((x_test, y_test_cat))
        
        # Apply preprocessing
        train_ds = train_ds.map(
            lambda img, lbl: ImageProcessor.resize_and_preprocess(img, lbl, config, is_training=True),
            num_parallel_calls=tf.data.AUTOTUNE
        )
        test_ds = test_ds.map(
            lambda img, lbl: ImageProcessor.resize_and_preprocess(img, lbl, config, is_training=False),
            num_parallel_calls=tf.data.AUTOTUNE
        )
        
        # Batch and optimize
        train_ds = train_ds.shuffle(1000).batch(self.batch_size).prefetch(tf.data.AUTOTUNE)
        test_ds = test_ds.batch(self.batch_size).prefetch(tf.data.AUTOTUNE)
        
        return train_ds, test_ds
    
    def run_evaluation_suite(self, x_train: np.ndarray, y_train: np.ndarray, 
                           x_test: np.ndarray, y_test: np.ndarray, 
                           epochs: int = 5) -> List[Tuple]:
        """Execute comprehensive evaluation across all configurations"""
        
        start_time = perf_counter()
        
        for config in self.model_configs:
            for activation_fn in self.activation_variants:
                print(f"\n=== Evaluating {config.name} with {activation_fn} activation ===")
                
                # Prepare data pipelines
                train_pipeline, test_pipeline = self.prepare_datasets(
                    x_train, y_train, x_test, y_test, config
                )
                
                # Build and compile model
                model = self.build_transfer_model(config, activation_fn)
                model.compile(
                    optimizer=Adam(learning_rate=0.005),
                    loss='categorical_crossentropy',
                    metrics=['accuracy']
                )
                
                # Train model
                history = model.fit(
                    train_pipeline,
                    epochs=epochs,
                    validation_data=test_pipeline,
                    verbose=1
                )
                
                # Evaluate performance
                test_loss, test_accuracy = model.evaluate(test_pipeline, verbose=0)
                self.evaluation_results.append((config.name, activation_fn, test_accuracy, test_loss))
                
                print(f"Final accuracy: {test_accuracy:.4f}, Loss: {test_loss:.4f}")
        
        elapsed_time = perf_counter() - start_time
        print(f"\nTotal evaluation time: {elapsed_time:.2f} seconds")
        
        return self.evaluation_results


class ResultsVisualizer:
    """Generates visualizations for evaluation results"""
    
    @staticmethod
    def plot_performance_comparison(results: List[Tuple], activation_functions: List[str]):
        """Create comparison plots for different activation functions"""
        
        # Convert to DataFrame for easier manipulation
        results_df = pd.DataFrame(results, columns=["Architecture", "Activation", "Accuracy", "Loss"])
        
        # Accuracy comparison
        plt.figure(figsize=(16, 7))
        for activation in activation_functions:
            subset = results_df[results_df["Activation"] == activation]
            plt.plot(subset["Architecture"], subset["Accuracy"], 
                    marker='o', linewidth=2, label=f"{activation.upper()}")
        
        plt.title('Architecture Performance: Activation Function Impact on Accuracy', fontsize=14, fontweight='bold')
        plt.xlabel('Neural Architecture', fontsize=12)
        plt.ylabel('Test Accuracy', fontsize=12)
        plt.xticks(rotation=45, ha='right')
        plt.legend(title="Activation Function", title_fontsize=10)
        plt.grid(True, axis='y', alpha=0.3)
        plt.tight_layout()
        plt.show()
        
        # Loss comparison
        plt.figure(figsize=(16, 7))
        for activation in activation_functions:
            subset = results_df[results_df["Activation"] == activation]
            plt.plot(subset["Architecture"], subset["Loss"], 
                    marker='s', linewidth=2, label=f"{activation.upper()}")
        
        plt.title('Architecture Performance: Activation Function Impact on Loss', fontsize=14, fontweight='bold')
        plt.xlabel('Neural Architecture', fontsize=12)
        plt.ylabel('Test Loss', fontsize=12)
        plt.xticks(rotation=45, ha='right')
        plt.legend(title="Activation Function", title_fontsize=10)
        plt.grid(True, axis='y', alpha=0.3)
        plt.tight_layout()
        plt.show()


def main():
    """Execute the complete activation function comparison suite"""
    
    print("=== Neural Architecture Activation Function Analysis ===\n")
    
    # Initialize components
    data_processor = DataPreprocessor(class_subset_size=20)
    
    # Load and prepare data
    print("Loading and preprocessing CIFAR-100 dataset...")
    x_train, y_train, x_test, y_test = data_processor.load_and_filter_cifar100()
    print(f"Training samples: {len(x_train)}, Test samples: {len(x_test)}")
    
    # Show sample images
    data_processor.visualize_samples(x_train, y_train)
    
    # Run evaluation suite
    evaluator = ArchitectureEvaluator(num_classes=20)
    results = evaluator.run_evaluation_suite(x_train, y_train, x_test, y_test, epochs=5)
    
    # Visualize results
    print("\nGenerating performance visualizations...")
    ResultsVisualizer.plot_performance_comparison(results, evaluator.activation_variants)
    
    # Print summary statistics
    results_df = pd.DataFrame(results, columns=["Architecture", "Activation", "Accuracy", "Loss"])
    print("\n=== Performance Summary ===")
    print(results_df.groupby('Activation')[['Accuracy', 'Loss']].agg(['mean', 'std']).round(4))


if __name__ == "__main__":
    main()