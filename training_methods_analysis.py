#!/usr/bin/env python3
"""
Neural Network Training Methodology Comparison
Analyzes custom gradient tape training vs high-level fit() method
"""

import tensorflow as tf
from tensorflow.keras import Input, Model, optimizers, losses, metrics
from tensorflow.keras.layers import Dense, Flatten, Dropout, BatchNormalization
from tensorflow.keras.datasets import mnist
from tensorflow.keras.utils import to_categorical
import matplotlib.pyplot as plt
import numpy as np
import time
from typing import List, Tuple, Dict, Any
from dataclasses import dataclass
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


@dataclass
class TrainingConfiguration:
    """Configuration for training experiments"""
    epochs: int = 5
    batch_size: int = 32
    learning_rate: float = 0.001
    validation_split: float = 0.2
    hidden_units: List[int] = None
    dropout_rate: float = 0.3
    
    def __post_init__(self):
        if self.hidden_units is None:
            self.hidden_units = [128, 64, 32]


class NetworkArchitecture:
    """Builds neural network architectures for comparison"""
    
    @staticmethod
    def create_dense_classifier(input_shape: Tuple[int, ...], 
                               num_classes: int, 
                               hidden_units: List[int] = [128, 64, 32],
                               dropout_rate: float = 0.3,
                               use_batch_norm: bool = True) -> Model:
        """Create deep dense neural network for classification"""
        
        inputs = Input(shape=input_shape, name="input_layer")
        x = Flatten(name="flatten_layer")(inputs)
        
        # Hidden layers with regularization
        for i, units in enumerate(hidden_units):
            x = Dense(units, activation='relu', name=f"dense_{i+1}")(x)
            
            if use_batch_norm:
                x = BatchNormalization(name=f"batch_norm_{i+1}")(x)
            
            if dropout_rate > 0:
                x = Dropout(dropout_rate, name=f"dropout_{i+1}")(x)
        
        # Output layer
        outputs = Dense(num_classes, activation='softmax', name="output_layer")(x)
        
        model = Model(inputs, outputs, name="DenseClassifier")
        logger.info(f"Built classifier with {len(hidden_units)} hidden layers")
        
        return model


class CustomTrainer:
    """Implements custom training loop using GradientTape"""
    
    def __init__(self, model: Model, optimizer: optimizers.Optimizer, loss_function: losses.Loss):
        self.model = model
        self.optimizer = optimizer
        self.loss_function = loss_function
        self.train_metrics = {
            'loss': metrics.Mean(name='train_loss'),
            'accuracy': metrics.CategoricalAccuracy(name='train_accuracy')
        }
        self.val_metrics = {
            'loss': metrics.Mean(name='val_loss'),
            'accuracy': metrics.CategoricalAccuracy(name='val_accuracy')
        }
    
    def reset_metrics(self):
        """Reset all metrics for new epoch"""
        for metric in self.train_metrics.values():
            metric.reset_state()
        for metric in self.val_metrics.values():
            metric.reset_state()
    
    @tf.function
    def training_step(self, batch_data: tf.Tensor, batch_labels: tf.Tensor) -> tf.Tensor:
        """Single training step with gradient computation"""
        with tf.GradientTape() as tape:
            predictions = self.model(batch_data, training=True)
            step_loss = self.loss_function(batch_labels, predictions)
        
        # Compute and apply gradients
        gradients = tape.gradient(step_loss, self.model.trainable_variables)
        self.optimizer.apply_gradients(zip(gradients, self.model.trainable_variables))
        
        # Update metrics
        self.train_metrics['loss'].update_state(step_loss)
        self.train_metrics['accuracy'].update_state(batch_labels, predictions)
        
        return step_loss
    
    @tf.function
    def validation_step(self, batch_data: tf.Tensor, batch_labels: tf.Tensor):
        """Single validation step"""
        predictions = self.model(batch_data, training=False)
        val_loss = self.loss_function(batch_labels, predictions)
        
        # Update validation metrics
        self.val_metrics['loss'].update_state(val_loss)
        self.val_metrics['accuracy'].update_state(batch_labels, predictions)
    
    def train_epoch(self, train_dataset: tf.data.Dataset, val_dataset: tf.data.Dataset = None) -> Dict[str, float]:
        """Train for one complete epoch"""
        self.reset_metrics()
        
        # Training loop
        for batch_images, batch_labels in train_dataset:
            self.training_step(batch_images, batch_labels)
        
        # Validation loop
        if val_dataset is not None:
            for batch_images, batch_labels in val_dataset:
                self.validation_step(batch_images, batch_labels)
        
        # Collect results
        results = {
            'train_loss': float(self.train_metrics['loss'].result()),
            'train_accuracy': float(self.train_metrics['accuracy'].result())
        }
        
        if val_dataset is not None:
            results.update({
                'val_loss': float(self.val_metrics['loss'].result()),
                'val_accuracy': float(self.val_metrics['accuracy'].result())
            })
        
        return results
    
    def train_complete(self, train_dataset: tf.data.Dataset, 
                      val_dataset: tf.data.Dataset = None, 
                      epochs: int = 5) -> Dict[str, List[float]]:
        """Complete training process"""
        
        history = {
            'train_loss': [],
            'train_accuracy': [],
            'val_loss': [],
            'val_accuracy': []
        }
        
        logger.info("Starting custom gradient tape training...")
        start_time = time.time()
        
        for epoch in range(epochs):
            epoch_results = self.train_epoch(train_dataset, val_dataset)
            
            # Store metrics
            history['train_loss'].append(epoch_results['train_loss'])
            history['train_accuracy'].append(epoch_results['train_accuracy'])
            
            if val_dataset is not None:
                history['val_loss'].append(epoch_results['val_loss'])
                history['val_accuracy'].append(epoch_results['val_accuracy'])
            
            # Log progress
            if val_dataset is not None:
                logger.info(f"Epoch {epoch+1}/{epochs} - "
                          f"Loss: {epoch_results['train_loss']:.4f}, "
                          f"Accuracy: {epoch_results['train_accuracy']:.4f}, "
                          f"Val Loss: {epoch_results['val_loss']:.4f}, "
                          f"Val Accuracy: {epoch_results['val_accuracy']:.4f}")
            else:
                logger.info(f"Epoch {epoch+1}/{epochs} - "
                          f"Loss: {epoch_results['train_loss']:.4f}, "
                          f"Accuracy: {epoch_results['train_accuracy']:.4f}")
        
        training_time = time.time() - start_time
        logger.info(f"Custom training completed in {training_time:.2f} seconds")
        
        return history


class BuiltInTrainer:
    """Uses Keras built-in fit() method for training"""
    
    def __init__(self, model: Model):
        self.model = model
    
    def train_complete(self, x_train: np.ndarray, y_train: np.ndarray,
                      x_val: np.ndarray = None, y_val: np.ndarray = None,
                      config: TrainingConfiguration = None) -> Dict[str, List[float]]:
        """Complete training using model.fit()"""
        
        if config is None:
            config = TrainingConfiguration()
        
        # Compile model
        self.model.compile(
            optimizer=optimizers.Adam(learning_rate=config.learning_rate),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        # Prepare validation data
        validation_data = (x_val, y_val) if x_val is not None and y_val is not None else None
        
        logger.info("Starting built-in fit() training...")
        start_time = time.time()
        
        # Train model
        training_history = self.model.fit(
            x_train, y_train,
            epochs=config.epochs,
            batch_size=config.batch_size,
            validation_data=validation_data,
            verbose=1
        )
        
        training_time = time.time() - start_time
        logger.info(f"Built-in training completed in {training_time:.2f} seconds")
        
        # Convert history to consistent format
        history = {
            'train_loss': training_history.history['loss'],
            'train_accuracy': training_history.history['accuracy']
        }
        
        if validation_data is not None:
            history.update({
                'val_loss': training_history.history['val_loss'],
                'val_accuracy': training_history.history['val_accuracy']
            })
        
        return history


class DataPreparation:
    """Handles dataset loading and preprocessing"""
    
    @staticmethod
    def load_mnist_data(normalize: bool = True) -> Tuple[np.ndarray, ...]:
        """Load and preprocess MNIST dataset"""
        (x_train, y_train), (x_test, y_test) = mnist.load_data()
        
        if normalize:
            x_train = x_train.astype('float32') / 255.0
            x_test = x_test.astype('float32') / 255.0
        
        # Convert labels to categorical
        y_train = to_categorical(y_train, 10)
        y_test = to_categorical(y_test, 10)
        
        logger.info(f"MNIST data loaded: Train {x_train.shape}, Test {x_test.shape}")
        return x_train, y_train, x_test, y_test
    
    @staticmethod
    def create_tf_dataset(x_data: np.ndarray, y_data: np.ndarray, 
                         batch_size: int = 32, shuffle: bool = True) -> tf.data.Dataset:
        """Create TensorFlow dataset from numpy arrays"""
        dataset = tf.data.Dataset.from_tensor_slices((x_data, y_data))
        
        if shuffle:
            dataset = dataset.shuffle(buffer_size=len(x_data))
        
        dataset = dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)
        return dataset


class ComparisonAnalyzer:
    """Analyzes and visualizes training method comparisons"""
    
    @staticmethod
    def plot_training_comparison(custom_history: Dict, builtin_history: Dict, 
                               config: TrainingConfiguration):
        """Generate comparison plots between training methods"""
        
        epochs = range(1, config.epochs + 1)
        
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
        
        # Loss comparison
        ax1.plot(epochs, custom_history['train_loss'], 'b-', label='Custom Training', linewidth=2)
        ax1.plot(epochs, builtin_history['train_loss'], 'r-', label='Built-in fit()', linewidth=2)
        ax1.set_title('Training Loss Comparison', fontsize=14, fontweight='bold')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Accuracy comparison
        ax2.plot(epochs, custom_history['train_accuracy'], 'b-', label='Custom Training', linewidth=2)
        ax2.plot(epochs, builtin_history['train_accuracy'], 'r-', label='Built-in fit()', linewidth=2)
        ax2.set_title('Training Accuracy Comparison', fontsize=14, fontweight='bold')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # Validation loss (if available)
        if 'val_loss' in custom_history and 'val_loss' in builtin_history:
            ax3.plot(epochs, custom_history['val_loss'], 'b--', label='Custom Validation', linewidth=2)
            ax3.plot(epochs, builtin_history['val_loss'], 'r--', label='Built-in Validation', linewidth=2)
            ax3.set_title('Validation Loss Comparison', fontsize=14, fontweight='bold')
        else:
            ax3.axis('off')
            ax3.text(0.5, 0.5, 'No Validation Data Available', ha='center', va='center', 
                    fontsize=12, transform=ax3.transAxes)
        
        # Validation accuracy (if available)
        if 'val_accuracy' in custom_history and 'val_accuracy' in builtin_history:
            ax4.plot(epochs, custom_history['val_accuracy'], 'b--', label='Custom Validation', linewidth=2)
            ax4.plot(epochs, builtin_history['val_accuracy'], 'r--', label='Built-in Validation', linewidth=2)
            ax4.set_title('Validation Accuracy Comparison', fontsize=14, fontweight='bold')
        else:
            ax4.axis('off')
            ax4.text(0.5, 0.5, 'No Validation Data Available', ha='center', va='center', 
                    fontsize=12, transform=ax4.transAxes)
        
        if 'val_loss' in custom_history:
            ax3.set_xlabel('Epoch')
            ax3.set_ylabel('Validation Loss')
            ax3.legend()
            ax3.grid(True, alpha=0.3)
            
            ax4.set_xlabel('Epoch')
            ax4.set_ylabel('Validation Accuracy')
            ax4.legend()
            ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    @staticmethod
    def print_performance_summary(custom_history: Dict, builtin_history: Dict):
        """Print numerical comparison summary"""
        logger.info("\\n=== Training Method Performance Summary ===")
        
        # Final metrics
        custom_final_loss = custom_history['train_loss'][-1]
        builtin_final_loss = builtin_history['train_loss'][-1]
        
        custom_final_acc = custom_history['train_accuracy'][-1]
        builtin_final_acc = builtin_history['train_accuracy'][-1]
        
        logger.info(f"Final Training Loss:")
        logger.info(f"  Custom GradientTape: {custom_final_loss:.6f}")
        logger.info(f"  Built-in fit():      {builtin_final_loss:.6f}")
        logger.info(f"  Difference:          {abs(custom_final_loss - builtin_final_loss):.6f}")
        
        logger.info(f"\\nFinal Training Accuracy:")
        logger.info(f"  Custom GradientTape: {custom_final_acc:.6f}")
        logger.info(f"  Built-in fit():      {builtin_final_acc:.6f}")
        logger.info(f"  Difference:          {abs(custom_final_acc - builtin_final_acc):.6f}")
        
        # Validation metrics if available
        if 'val_loss' in custom_history and 'val_loss' in builtin_history:
            custom_val_loss = custom_history['val_loss'][-1]
            builtin_val_loss = builtin_history['val_loss'][-1]
            
            custom_val_acc = custom_history['val_accuracy'][-1]
            builtin_val_acc = builtin_history['val_accuracy'][-1]
            
            logger.info(f"\\nFinal Validation Loss:")
            logger.info(f"  Custom GradientTape: {custom_val_loss:.6f}")
            logger.info(f"  Built-in fit():      {builtin_val_loss:.6f}")
            logger.info(f"  Difference:          {abs(custom_val_loss - builtin_val_loss):.6f}")
            
            logger.info(f"\\nFinal Validation Accuracy:")
            logger.info(f"  Custom GradientTape: {custom_val_acc:.6f}")
            logger.info(f"  Built-in fit():      {builtin_val_acc:.6f}")
            logger.info(f"  Difference:          {abs(custom_val_acc - builtin_val_acc):.6f}")


def main():
    """Execute comprehensive training methodology comparison"""
    print("=== Neural Network Training Methodology Comparison ===\\n")
    
    # Configuration
    config = TrainingConfiguration(
        epochs=5,
        batch_size=32,
        learning_rate=0.001,
        hidden_units=[128, 64, 32],
        dropout_rate=0.3
    )
    
    # Load and prepare data
    x_train, y_train, x_test, y_test = DataPreparation.load_mnist_data()
    
    # Create datasets for custom training
    train_dataset = DataPreparation.create_tf_dataset(x_train, y_train, config.batch_size)
    test_dataset = DataPreparation.create_tf_dataset(x_test, y_test, config.batch_size, shuffle=False)
    
    logger.info("=== Training with Custom GradientTape Implementation ===")
    
    # Custom training setup
    custom_model = NetworkArchitecture.create_dense_classifier(
        input_shape=(28, 28), 
        num_classes=10,
        hidden_units=config.hidden_units,
        dropout_rate=config.dropout_rate
    )
    
    optimizer = optimizers.Adam(learning_rate=config.learning_rate)
    loss_function = losses.CategoricalCrossentropy()
    
    custom_trainer = CustomTrainer(custom_model, optimizer, loss_function)
    custom_history = custom_trainer.train_complete(train_dataset, test_dataset, config.epochs)
    
    logger.info("\\n=== Training with Built-in fit() Method ===")
    
    # Built-in training setup
    builtin_model = NetworkArchitecture.create_dense_classifier(
        input_shape=(28, 28),
        num_classes=10, 
        hidden_units=config.hidden_units,
        dropout_rate=config.dropout_rate
    )
    
    builtin_trainer = BuiltInTrainer(builtin_model)
    builtin_history = builtin_trainer.train_complete(x_train, y_train, x_test, y_test, config)
    
    # Analysis and visualization
    logger.info("\\n=== Generating Comparison Analysis ===")
    ComparisonAnalyzer.plot_training_comparison(custom_history, builtin_history, config)
    ComparisonAnalyzer.print_performance_summary(custom_history, builtin_history)


if __name__ == "__main__":
    main()