#!/usr/bin/env python3
"""
Data Augmentation Impact Analysis
Compares model performance with and without data augmentation techniques
"""

import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, callbacks
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split
from typing import Tuple, Dict, List, Optional
from dataclasses import dataclass
import logging
import time
from pathlib import Path

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


@dataclass
class AugmentationConfig:
    """Configuration for data augmentation parameters"""
    rotation_range: float = 15.0
    width_shift_range: float = 0.1
    height_shift_range: float = 0.1
    horizontal_flip: bool = True
    zoom_range: float = 0.1
    fill_mode: str = 'nearest'
    brightness_range: Optional[Tuple[float, float]] = (0.8, 1.2)
    shear_range: float = 0.1


@dataclass
class ExperimentConfig:
    """Configuration for training experiments"""
    epochs: int = 15
    batch_size: int = 64
    learning_rate: float = 0.001
    validation_split: float = 0.2
    early_stopping_patience: int = 3
    reduce_lr_patience: int = 2


class DatasetManager:
    """Handles dataset loading and preprocessing"""
    
    @staticmethod
    def load_cifar10_data(normalize: bool = True) -> Tuple[np.ndarray, ...]:
        """Load and preprocess CIFAR-10 dataset"""
        (x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()
        
        if normalize:
            x_train = x_train.astype("float32") / 255.0
            x_test = x_test.astype("float32") / 255.0
        
        # Convert labels to categorical
        y_train = tf.keras.utils.to_categorical(y_train, 10)
        y_test = tf.keras.utils.to_categorical(y_test, 10)
        
        logger.info(f"CIFAR-10 loaded: Train {x_train.shape}, Test {x_test.shape}")
        return x_train, y_train, x_test, y_test
    
    @staticmethod
    def split_validation_data(x_train: np.ndarray, y_train: np.ndarray, 
                            validation_split: float = 0.2) -> Tuple[np.ndarray, ...]:
        """Split training data to create validation set"""
        x_train_split, x_val, y_train_split, y_val = train_test_split(
            x_train, y_train, 
            test_size=validation_split, 
            random_state=42,
            stratify=y_train
        )
        
        logger.info(f"Data split - Train: {x_train_split.shape}, Validation: {x_val.shape}")
        return x_train_split, x_val, y_train_split, y_val


class ModelArchitecture:
    """Builds CNN architectures for image classification"""
    
    @staticmethod
    def create_enhanced_cnn(input_shape: Tuple[int, int, int] = (32, 32, 3), 
                           num_classes: int = 10) -> models.Model:
        """Create enhanced CNN architecture with better regularization"""
        
        model = models.Sequential([
            # First convolutional block
            layers.Conv2D(32, (3, 3), activation='relu', padding='same', 
                         input_shape=input_shape, name='conv1'),
            layers.BatchNormalization(name='bn1'),
            layers.Conv2D(32, (3, 3), activation='relu', padding='same', name='conv2'),
            layers.MaxPooling2D((2, 2), name='pool1'),
            layers.Dropout(0.25, name='dropout1'),
            
            # Second convolutional block
            layers.Conv2D(64, (3, 3), activation='relu', padding='same', name='conv3'),
            layers.BatchNormalization(name='bn2'),
            layers.Conv2D(64, (3, 3), activation='relu', padding='same', name='conv4'),
            layers.MaxPooling2D((2, 2), name='pool2'),
            layers.Dropout(0.25, name='dropout2'),
            
            # Third convolutional block
            layers.Conv2D(128, (3, 3), activation='relu', padding='same', name='conv5'),
            layers.BatchNormalization(name='bn3'),
            layers.Conv2D(128, (3, 3), activation='relu', padding='same', name='conv6'),
            layers.GlobalAveragePooling2D(name='global_pool'),
            layers.Dropout(0.5, name='dropout3'),
            
            # Classification head
            layers.Dense(128, activation='relu', name='dense1'),
            layers.BatchNormalization(name='bn4'),
            layers.Dropout(0.5, name='dropout4'),
            layers.Dense(num_classes, activation='softmax', name='output')
        ])
        
        model.compile(
            optimizer=optimizers.Adam(learning_rate=0.001),
            loss='categorical_crossentropy',
            metrics=['accuracy', 'top_k_categorical_accuracy']
        )
        
        logger.info(f"Enhanced CNN model created with {model.count_params()} parameters")
        return model
    
    @staticmethod
    def create_simple_cnn(input_shape: Tuple[int, int, int] = (32, 32, 3),
                         num_classes: int = 10) -> models.Model:
        """Create simpler CNN for baseline comparison"""
        
        model = models.Sequential([
            layers.Conv2D(32, (3, 3), activation='relu', padding='same', input_shape=input_shape),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
            layers.GlobalAveragePooling2D(),
            layers.Dense(64, activation='relu'),
            layers.Dense(num_classes, activation='softmax')
        ])
        
        model.compile(
            optimizer=optimizers.Adam(learning_rate=0.001),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        logger.info(f"Simple CNN model created with {model.count_params()} parameters")
        return model


class AugmentationGenerator:
    """Creates different types of data augmentation generators"""
    
    def __init__(self, config: AugmentationConfig):
        self.config = config
    
    def create_standard_generator(self) -> ImageDataGenerator:
        """Create standard augmentation generator"""
        return ImageDataGenerator(
            rotation_range=self.config.rotation_range,
            width_shift_range=self.config.width_shift_range,
            height_shift_range=self.config.height_shift_range,
            horizontal_flip=self.config.horizontal_flip,
            zoom_range=self.config.zoom_range,
            fill_mode=self.config.fill_mode
        )
    
    def create_enhanced_generator(self) -> ImageDataGenerator:
        """Create enhanced augmentation generator with additional transforms"""
        return ImageDataGenerator(
            rotation_range=self.config.rotation_range,
            width_shift_range=self.config.width_shift_range,
            height_shift_range=self.config.height_shift_range,
            horizontal_flip=self.config.horizontal_flip,
            zoom_range=self.config.zoom_range,
            brightness_range=self.config.brightness_range,
            shear_range=self.config.shear_range,
            fill_mode=self.config.fill_mode
        )
    
    def create_minimal_generator(self) -> ImageDataGenerator:
        """Create minimal augmentation generator"""
        return ImageDataGenerator(
            horizontal_flip=True,
            rotation_range=5.0
        )
    
    def visualize_augmentations(self, sample_images: np.ndarray, num_samples: int = 4):
        """Visualize augmentation effects"""
        generator = self.create_enhanced_generator()
        
        fig, axes = plt.subplots(num_samples, 5, figsize=(15, 3 * num_samples))
        
        for i in range(num_samples):
            # Original image
            axes[i, 0].imshow(sample_images[i])
            axes[i, 0].set_title('Original')
            axes[i, 0].axis('off')
            
            # Generate augmented versions
            img_batch = sample_images[i:i+1]
            aug_iter = generator.flow(img_batch, batch_size=1)
            
            for j in range(1, 5):
                aug_img = next(aug_iter)[0]
                axes[i, j].imshow(aug_img)
                axes[i, j].set_title(f'Augmented {j}')
                axes[i, j].axis('off')
        
        plt.suptitle('Data Augmentation Examples', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.show()


class ModelTrainer:
    """Handles model training with different configurations"""
    
    def __init__(self, config: ExperimentConfig):
        self.config = config
        self.training_histories = {}
        self.training_times = {}
    
    def train_without_augmentation(self, model: models.Model, x_train: np.ndarray, 
                                 y_train: np.ndarray, x_val: np.ndarray, 
                                 y_val: np.ndarray) -> Dict:
        """Train model without data augmentation"""
        
        logger.info("Training model WITHOUT data augmentation...")
        
        # Callbacks
        callbacks_list = [
            callbacks.EarlyStopping(
                monitor='val_loss',
                patience=self.config.early_stopping_patience,
                restore_best_weights=True
            ),
            callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                patience=self.config.reduce_lr_patience,
                factor=0.5,
                min_lr=1e-7
            )
        ]
        
        start_time = time.time()
        
        history = model.fit(
            x_train, y_train,
            batch_size=self.config.batch_size,
            epochs=self.config.epochs,
            validation_data=(x_val, y_val),
            callbacks=callbacks_list,
            verbose=1
        )
        
        training_time = time.time() - start_time
        self.training_times['no_augmentation'] = training_time
        self.training_histories['no_augmentation'] = history
        
        logger.info(f"Training completed in {training_time:.2f} seconds")
        return history
    
    def train_with_augmentation(self, model: models.Model, x_train: np.ndarray,
                               y_train: np.ndarray, x_val: np.ndarray, y_val: np.ndarray,
                               generator: ImageDataGenerator, 
                               experiment_name: str = 'with_augmentation') -> Dict:
        """Train model with data augmentation"""
        
        logger.info(f"Training model WITH data augmentation ({experiment_name})...")
        
        # Create training generator
        train_generator = generator.flow(x_train, y_train, batch_size=self.config.batch_size)
        
        # Callbacks
        callbacks_list = [
            callbacks.EarlyStopping(
                monitor='val_loss',
                patience=self.config.early_stopping_patience,
                restore_best_weights=True
            ),
            callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                patience=self.config.reduce_lr_patience,
                factor=0.5,
                min_lr=1e-7
            )
        ]
        
        start_time = time.time()
        
        history = model.fit(
            train_generator,
            steps_per_epoch=len(x_train) // self.config.batch_size,
            epochs=self.config.epochs,
            validation_data=(x_val, y_val),
            callbacks=callbacks_list,
            verbose=1
        )
        
        training_time = time.time() - start_time
        self.training_times[experiment_name] = training_time
        self.training_histories[experiment_name] = history
        
        logger.info(f"Training completed in {training_time:.2f} seconds")
        return history


class ResultsAnalyzer:
    """Analyzes and visualizes training results"""
    
    @staticmethod
    def plot_training_comparison(histories: Dict[str, any], experiment_names: List[str]):
        """Plot comprehensive training comparison"""
        
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
        
        colors = ['blue', 'red', 'green', 'orange', 'purple']
        line_styles = ['-', '--', '-.', ':', '-']
        
        # Training accuracy
        for i, (name, history) in enumerate(histories.items()):
            if hasattr(history, 'history'):
                epochs = range(1, len(history.history['accuracy']) + 1)
                ax1.plot(epochs, history.history['accuracy'], 
                        color=colors[i % len(colors)], 
                        linestyle=line_styles[i % len(line_styles)],
                        linewidth=2,
                        label=f'{name.replace("_", " ").title()}')
        
        ax1.set_title('Training Accuracy Comparison', fontsize=14, fontweight='bold')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Accuracy')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Validation accuracy
        for i, (name, history) in enumerate(histories.items()):
            if hasattr(history, 'history') and 'val_accuracy' in history.history:
                epochs = range(1, len(history.history['val_accuracy']) + 1)
                ax2.plot(epochs, history.history['val_accuracy'], 
                        color=colors[i % len(colors)],
                        linestyle=line_styles[i % len(line_styles)],
                        linewidth=2,
                        label=f'{name.replace("_", " ").title()}')
        
        ax2.set_title('Validation Accuracy Comparison', fontsize=14, fontweight='bold')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # Training loss
        for i, (name, history) in enumerate(histories.items()):
            if hasattr(history, 'history'):
                epochs = range(1, len(history.history['loss']) + 1)
                ax3.plot(epochs, history.history['loss'], 
                        color=colors[i % len(colors)],
                        linestyle=line_styles[i % len(line_styles)],
                        linewidth=2,
                        label=f'{name.replace("_", " ").title()}')
        
        ax3.set_title('Training Loss Comparison', fontsize=14, fontweight='bold')
        ax3.set_xlabel('Epoch')
        ax3.set_ylabel('Loss')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # Validation loss
        for i, (name, history) in enumerate(histories.items()):
            if hasattr(history, 'history') and 'val_loss' in history.history:
                epochs = range(1, len(history.history['val_loss']) + 1)
                ax4.plot(epochs, history.history['val_loss'], 
                        color=colors[i % len(colors)],
                        linestyle=line_styles[i % len(line_styles)],
                        linewidth=2,
                        label=f'{name.replace("_", " ").title()}')
        
        ax4.set_title('Validation Loss Comparison', fontsize=14, fontweight='bold')
        ax4.set_xlabel('Epoch')
        ax4.set_ylabel('Loss')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    @staticmethod
    def plot_final_metrics_comparison(models: Dict[str, models.Model], 
                                    x_test: np.ndarray, y_test: np.ndarray):
        """Plot final test performance comparison"""
        
        experiment_names = []
        test_accuracies = []
        test_losses = []
        
        for name, model in models.items():
            test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
            experiment_names.append(name.replace('_', ' ').title())
            test_accuracies.append(test_acc)
            test_losses.append(test_loss)
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Test accuracy comparison
        bars1 = ax1.bar(experiment_names, test_accuracies, 
                       color=['skyblue', 'lightcoral', 'lightgreen', 'gold'])
        ax1.set_title('Final Test Accuracy Comparison', fontsize=14, fontweight='bold')
        ax1.set_ylabel('Test Accuracy')
        ax1.set_ylim(0, 1)
        
        # Add value labels on bars
        for bar, acc in zip(bars1, test_accuracies):
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{acc:.4f}', ha='center', va='bottom', fontweight='bold')
        
        # Test loss comparison  
        bars2 = ax2.bar(experiment_names, test_losses,
                       color=['skyblue', 'lightcoral', 'lightgreen', 'gold'])
        ax2.set_title('Final Test Loss Comparison', fontsize=14, fontweight='bold')
        ax2.set_ylabel('Test Loss')
        
        # Add value labels on bars
        for bar, loss in zip(bars2, test_losses):
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(test_losses)*0.01,
                    f'{loss:.4f}', ha='center', va='bottom', fontweight='bold')
        
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        plt.show()
        
        return dict(zip(experiment_names, list(zip(test_accuracies, test_losses))))
    
    @staticmethod
    def print_detailed_results(results: Dict, training_times: Dict = None):
        """Print detailed numerical results"""
        logger.info("\\n" + "="*60)
        logger.info("DETAILED AUGMENTATION IMPACT ANALYSIS")
        logger.info("="*60)
        
        for name, (accuracy, loss) in results.items():
            logger.info(f"\\n{name}:")
            logger.info(f"  Test Accuracy: {accuracy:.6f}")
            logger.info(f"  Test Loss:     {loss:.6f}")
            
            if training_times and name.lower().replace(' ', '_') in training_times:
                time_key = name.lower().replace(' ', '_')
                logger.info(f"  Training Time: {training_times[time_key]:.2f} seconds")
        
        # Calculate improvement
        if len(results) >= 2:
            baseline_name = list(results.keys())[0]
            augmented_name = list(results.keys())[1]
            
            baseline_acc = results[baseline_name][0]
            augmented_acc = results[augmented_name][0]
            
            improvement = ((augmented_acc - baseline_acc) / baseline_acc) * 100
            logger.info(f"\\nAccuracy Improvement: {improvement:+.2f}%")


def main():
    """Execute comprehensive augmentation impact analysis"""
    print("=== Data Augmentation Impact Analysis ===\\n")
    
    # Configuration
    aug_config = AugmentationConfig(
        rotation_range=20.0,
        width_shift_range=0.15,
        height_shift_range=0.15,
        horizontal_flip=True,
        zoom_range=0.15,
        brightness_range=(0.8, 1.2),
        shear_range=0.1
    )
    
    exp_config = ExperimentConfig(
        epochs=15,
        batch_size=64,
        learning_rate=0.001,
        early_stopping_patience=4,
        reduce_lr_patience=2
    )
    
    # Load and prepare data
    x_train, y_train, x_test, y_test = DatasetManager.load_cifar10_data()
    x_train_split, x_val, y_train_split, y_val = DatasetManager.split_validation_data(
        x_train, y_train, exp_config.validation_split
    )
    
    # Initialize components
    aug_generator = AugmentationGenerator(aug_config)
    trainer = ModelTrainer(exp_config)
    trained_models = {}
    
    # Visualize augmentations
    logger.info("Displaying augmentation examples...")
    aug_generator.visualize_augmentations(x_train[:4])
    
    # Experiment 1: No augmentation
    logger.info("\\n=== Experiment 1: Baseline (No Augmentation) ===")
    model_baseline = ModelArchitecture.create_enhanced_cnn()
    trainer.train_without_augmentation(model_baseline, x_train_split, y_train_split, x_val, y_val)
    trained_models['no_augmentation'] = model_baseline
    
    # Experiment 2: Standard augmentation
    logger.info("\\n=== Experiment 2: Standard Augmentation ===")
    model_standard = ModelArchitecture.create_enhanced_cnn()
    standard_generator = aug_generator.create_standard_generator()
    trainer.train_with_augmentation(
        model_standard, x_train_split, y_train_split, x_val, y_val,
        standard_generator, 'standard_augmentation'
    )
    trained_models['standard_augmentation'] = model_standard
    
    # Experiment 3: Enhanced augmentation
    logger.info("\\n=== Experiment 3: Enhanced Augmentation ===")
    model_enhanced = ModelArchitecture.create_enhanced_cnn()
    enhanced_generator = aug_generator.create_enhanced_generator()
    trainer.train_with_augmentation(
        model_enhanced, x_train_split, y_train_split, x_val, y_val,
        enhanced_generator, 'enhanced_augmentation'
    )
    trained_models['enhanced_augmentation'] = model_enhanced
    
    # Analysis and visualization
    logger.info("\\n=== Generating Analysis Results ===")
    
    # Plot training curves
    ResultsAnalyzer.plot_training_comparison(
        trainer.training_histories,
        list(trainer.training_histories.keys())
    )
    
    # Final performance comparison
    results = ResultsAnalyzer.plot_final_metrics_comparison(trained_models, x_test, y_test)
    
    # Detailed results
    ResultsAnalyzer.print_detailed_results(results, trainer.training_times)
    
    logger.info("\\n=== Key Findings ===")
    print("1. Data augmentation typically improves generalization")
    print("2. More diverse augmentations can lead to better robustness")
    print("3. Training time increases with augmentation complexity")
    print("4. Validation accuracy often shows clearer improvement than training")
    print("5. Augmentation helps reduce overfitting significantly")


if __name__ == "__main__":
    main()