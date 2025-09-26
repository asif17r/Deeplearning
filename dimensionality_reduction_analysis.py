#!/usr/bin/env python3
"""
Dimensionality Reduction Techniques Comparison
Compares Autoencoder, t-SNE, and PCA for high-dimensional data visualization
"""

import tensorflow as tf
from tensorflow.keras import layers, Model, optimizers
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import load_digits, make_swiss_roll
import seaborn as sns
from typing import Tuple, Dict, List, Optional, Any
from dataclasses import dataclass
import logging
import time
import warnings

# Configure logging and suppress warnings
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)
warnings.filterwarnings('ignore')


@dataclass
class ReductionConfig:
    """Configuration for dimensionality reduction experiments"""
    target_dimensions: int = 2
    autoencoder_epochs: int = 100
    autoencoder_batch_size: int = 32
    tsne_perplexity: float = 30.0
    tsne_learning_rate: float = 200.0
    tsne_iterations: int = 1000
    random_state: int = 42


class AutoencoderArchitecture:
    """Builds autoencoder architectures for dimensionality reduction"""
    
    @staticmethod
    def build_deep_autoencoder(input_dim: int, encoding_dim: int = 2) -> Tuple[Model, Model, Model]:
        """Build deep autoencoder with symmetric encoder-decoder structure"""
        
        # Encoder architecture
        encoder_input = layers.Input(shape=(input_dim,), name='encoder_input')
        
        # Progressive dimension reduction
        encoded = layers.Dense(512, activation='relu', name='encoder_dense1')(encoder_input)
        encoded = layers.BatchNormalization(name='encoder_bn1')(encoded)
        encoded = layers.Dropout(0.2, name='encoder_dropout1')(encoded)
        
        encoded = layers.Dense(256, activation='relu', name='encoder_dense2')(encoded)
        encoded = layers.BatchNormalization(name='encoder_bn2')(encoded)
        encoded = layers.Dropout(0.2, name='encoder_dropout2')(encoded)
        
        encoded = layers.Dense(128, activation='relu', name='encoder_dense3')(encoded)
        encoded = layers.BatchNormalization(name='encoder_bn3')(encoded)
        
        # Latent representation
        encoded = layers.Dense(encoding_dim, activation='linear', name='latent_representation')(encoded)
        
        encoder = Model(encoder_input, encoded, name='encoder')
        
        # Decoder architecture (symmetric to encoder)
        decoder_input = layers.Input(shape=(encoding_dim,), name='decoder_input')
        
        decoded = layers.Dense(128, activation='relu', name='decoder_dense1')(decoder_input)
        decoded = layers.BatchNormalization(name='decoder_bn1')(decoded)
        
        decoded = layers.Dense(256, activation='relu', name='decoder_dense2')(decoded)
        decoded = layers.BatchNormalization(name='decoder_bn2')(decoded)
        decoded = layers.Dropout(0.2, name='decoder_dropout1')(decoded)
        
        decoded = layers.Dense(512, activation='relu', name='decoder_dense3')(decoded)
        decoded = layers.BatchNormalization(name='decoder_bn3')(decoded)
        decoded = layers.Dropout(0.2, name='decoder_dropout2')(decoded)
        
        decoded = layers.Dense(input_dim, activation='sigmoid', name='decoder_output')(decoded)
        
        decoder = Model(decoder_input, decoded, name='decoder')
        
        # Complete autoencoder
        autoencoder_output = decoder(encoder(encoder_input))
        autoencoder = Model(encoder_input, autoencoder_output, name='autoencoder')
        
        return encoder, decoder, autoencoder
    
    @staticmethod
    def build_convolutional_autoencoder(input_shape: Tuple[int, int, int], 
                                      encoding_dim: int = 2) -> Tuple[Model, Model, Model]:
        """Build convolutional autoencoder for image data"""
        
        # Encoder
        encoder_input = layers.Input(shape=input_shape, name='conv_encoder_input')
        
        x = layers.Conv2D(32, 3, activation='relu', padding='same')(encoder_input)
        x = layers.MaxPooling2D(2, padding='same')(x)
        x = layers.Conv2D(64, 3, activation='relu', padding='same')(x)
        x = layers.MaxPooling2D(2, padding='same')(x)
        x = layers.Conv2D(128, 3, activation='relu', padding='same')(x)
        x = layers.MaxPooling2D(2, padding='same')(x)
        
        # Flatten and encode
        x = layers.Flatten()(x)
        encoded = layers.Dense(encoding_dim, activation='linear', name='conv_latent')(x)
        
        encoder = Model(encoder_input, encoded, name='conv_encoder')
        
        # Decoder
        decoder_input = layers.Input(shape=(encoding_dim,), name='conv_decoder_input')
        
        # Calculate reshape dimensions
        h, w, c = input_shape
        reshaped_dim = (h // 8) * (w // 8) * 128
        
        x = layers.Dense(reshaped_dim, activation='relu')(decoder_input)
        x = layers.Reshape((h // 8, w // 8, 128))(x)
        
        x = layers.Conv2DTranspose(128, 3, activation='relu', strides=2, padding='same')(x)
        x = layers.Conv2DTranspose(64, 3, activation='relu', strides=2, padding='same')(x)
        x = layers.Conv2DTranspose(32, 3, activation='relu', strides=2, padding='same')(x)
        decoded = layers.Conv2D(c, 3, activation='sigmoid', padding='same')(x)
        
        decoder = Model(decoder_input, decoded, name='conv_decoder')
        
        # Complete autoencoder
        autoencoder = Model(encoder_input, decoder(encoder(encoder_input)), name='conv_autoencoder')
        
        return encoder, decoder, autoencoder


class DimensionalityReducer:
    """Implements various dimensionality reduction techniques"""
    
    def __init__(self, config: ReductionConfig):
        self.config = config
        self.fitted_models = {}
        self.reduction_times = {}
    
    def apply_pca(self, data: np.ndarray, fit_transform: bool = True) -> np.ndarray:
        """Apply Principal Component Analysis"""
        logger.info(f"Applying PCA reduction to {self.config.target_dimensions}D...")
        
        start_time = time.time()
        
        if fit_transform or 'pca' not in self.fitted_models:
            pca = PCA(n_components=self.config.target_dimensions, random_state=self.config.random_state)
            reduced_data = pca.fit_transform(data)
            self.fitted_models['pca'] = pca
        else:
            reduced_data = self.fitted_models['pca'].transform(data)
        
        self.reduction_times['pca'] = time.time() - start_time
        
        # Log explained variance
        if 'pca' in self.fitted_models:
            explained_var = self.fitted_models['pca'].explained_variance_ratio_
            logger.info(f"PCA explained variance: {explained_var.sum():.4f} "
                       f"({explained_var[0]:.4f}, {explained_var[1]:.4f})")
        
        return reduced_data
    
    def apply_tsne(self, data: np.ndarray) -> np.ndarray:
        """Apply t-distributed Stochastic Neighbor Embedding"""
        logger.info(f"Applying t-SNE reduction to {self.config.target_dimensions}D...")
        
        start_time = time.time()
        
        tsne = TSNE(
            n_components=self.config.target_dimensions,
            perplexity=self.config.tsne_perplexity,
            learning_rate=self.config.tsne_learning_rate,
            n_iter=self.config.tsne_iterations,
            random_state=self.config.random_state,
            verbose=0
        )
        
        reduced_data = tsne.fit_transform(data)
        self.fitted_models['tsne'] = tsne
        self.reduction_times['tsne'] = time.time() - start_time
        
        return reduced_data
    
    def train_autoencoder(self, data: np.ndarray, validation_split: float = 0.2) -> Tuple[np.ndarray, Model]:
        """Train autoencoder for dimensionality reduction"""
        logger.info(f"Training autoencoder for {self.config.target_dimensions}D reduction...")
        
        start_time = time.time()
        
        # Determine architecture based on data shape
        if len(data.shape) == 2:
            input_dim = data.shape[1]
            encoder, decoder, autoencoder = AutoencoderArchitecture.build_deep_autoencoder(
                input_dim, self.config.target_dimensions
            )
        else:
            encoder, decoder, autoencoder = AutoencoderArchitecture.build_convolutional_autoencoder(
                data.shape[1:], self.config.target_dimensions
            )
        
        # Compile autoencoder
        autoencoder.compile(
            optimizer=optimizers.Adam(learning_rate=1e-3),
            loss='mse',
            metrics=['mae']
        )
        
        # Train autoencoder
        history = autoencoder.fit(
            data, data,
            epochs=self.config.autoencoder_epochs,
            batch_size=self.config.autoencoder_batch_size,
            validation_split=validation_split,
            verbose=0,
            callbacks=[
                tf.keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True),
                tf.keras.callbacks.ReduceLROnPlateau(patience=5, factor=0.5)
            ]
        )
        
        # Get encoded representation
        reduced_data = encoder.predict(data, verbose=0)
        
        self.fitted_models['autoencoder'] = {'encoder': encoder, 'decoder': decoder, 'full': autoencoder}
        self.fitted_models['autoencoder_history'] = history
        self.reduction_times['autoencoder'] = time.time() - start_time
        
        logger.info(f"Autoencoder training completed in {self.reduction_times['autoencoder']:.2f} seconds")
        
        return reduced_data, encoder


class DatasetGenerator:
    """Generates various datasets for testing dimensionality reduction"""
    
    @staticmethod
    def load_digits_dataset() -> Tuple[np.ndarray, np.ndarray]:
        """Load digits dataset"""
        digits = load_digits()
        data = digits.data.astype(np.float32) / 16.0  # Normalize to [0, 1]
        labels = digits.target
        
        logger.info(f"Digits dataset loaded: {data.shape}, {len(np.unique(labels))} classes")
        return data, labels
    
    @staticmethod
    def load_mnist_flattened() -> Tuple[np.ndarray, np.ndarray]:
        """Load MNIST dataset and flatten for comparison"""
        (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
        
        # Combine train and test, then sample subset
        x_combined = np.concatenate([x_train, x_test])
        y_combined = np.concatenate([y_train, y_test])
        
        # Sample 5000 images for faster computation
        indices = np.random.choice(len(x_combined), 5000, replace=False)
        x_sample = x_combined[indices]
        y_sample = y_combined[indices]
        
        # Flatten and normalize
        x_flattened = x_sample.reshape(x_sample.shape[0], -1).astype(np.float32) / 255.0
        
        logger.info(f"MNIST dataset loaded: {x_flattened.shape}, {len(np.unique(y_sample))} classes")
        return x_flattened, y_sample
    
    @staticmethod
    def generate_swiss_roll(n_samples: int = 1500) -> Tuple[np.ndarray, np.ndarray]:
        """Generate Swiss Roll dataset"""
        data, color = make_swiss_roll(n_samples=n_samples, random_state=42)
        
        # Standardize data
        scaler = StandardScaler()
        data_scaled = scaler.fit_transform(data)
        
        logger.info(f"Swiss Roll dataset generated: {data_scaled.shape}")
        return data_scaled, color


class ComparisonVisualizer:
    """Visualizes dimensionality reduction results"""
    
    @staticmethod
    def plot_2d_embeddings(embeddings: Dict[str, np.ndarray], labels: np.ndarray, 
                          dataset_name: str = "Dataset"):
        """Plot 2D embeddings from different methods"""
        
        n_methods = len(embeddings)
        fig, axes = plt.subplots(1, n_methods, figsize=(5 * n_methods, 4))
        
        if n_methods == 1:
            axes = [axes]
        
        # Use colormap for visualization
        n_classes = len(np.unique(labels))
        colors = plt.cm.tab10 if n_classes <= 10 else plt.cm.tab20
        
        for i, (method, embedding) in enumerate(embeddings.items()):
            scatter = axes[i].scatter(embedding[:, 0], embedding[:, 1], 
                                    c=labels, cmap=colors, s=30, alpha=0.7)
            axes[i].set_title(f'{method.upper()}', fontsize=14, fontweight='bold')
            axes[i].set_xlabel('Component 1')
            axes[i].set_ylabel('Component 2')
            axes[i].grid(True, alpha=0.3)
        
        # Add colorbar
        if n_classes <= 20:  # Only show colorbar for reasonable number of classes
            cbar = plt.colorbar(scatter, ax=axes[-1])
            cbar.set_label('Class Label')
        
        plt.suptitle(f'{dataset_name} - Dimensionality Reduction Comparison', 
                    fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.show()
    
    @staticmethod
    def plot_reconstruction_quality(original_data: np.ndarray, reconstructed_data: np.ndarray,
                                  method_name: str, num_samples: int = 10):
        """Plot original vs reconstructed data quality"""
        
        if len(original_data.shape) > 2:  # Image data
            ComparisonVisualizer._plot_image_reconstructions(
                original_data, reconstructed_data, method_name, num_samples
            )
        else:  # Vector data
            ComparisonVisualizer._plot_vector_reconstructions(
                original_data, reconstructed_data, method_name, num_samples
            )
    
    @staticmethod
    def _plot_image_reconstructions(original: np.ndarray, reconstructed: np.ndarray,
                                  method_name: str, num_samples: int):
        """Plot image reconstruction comparison"""
        fig, axes = plt.subplots(2, num_samples, figsize=(15, 6))
        
        for i in range(num_samples):
            # Original images
            axes[0, i].imshow(original[i].reshape(28, 28), cmap='gray')
            axes[0, i].set_title('Original')
            axes[0, i].axis('off')
            
            # Reconstructed images
            axes[1, i].imshow(reconstructed[i].reshape(28, 28), cmap='gray')
            axes[1, i].set_title('Reconstructed')
            axes[1, i].axis('off')
        
        plt.suptitle(f'{method_name} - Reconstruction Quality', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.show()
    
    @staticmethod
    def _plot_vector_reconstructions(original: np.ndarray, reconstructed: np.ndarray,
                                   method_name: str, num_samples: int):
        """Plot vector reconstruction comparison"""
        fig, axes = plt.subplots(num_samples, 1, figsize=(12, 2 * num_samples))
        
        if num_samples == 1:
            axes = [axes]
        
        for i in range(num_samples):
            axes[i].plot(original[i], label='Original', alpha=0.7)
            axes[i].plot(reconstructed[i], label='Reconstructed', alpha=0.7)
            axes[i].set_title(f'Sample {i+1}')
            axes[i].legend()
            axes[i].grid(True, alpha=0.3)
        
        plt.suptitle(f'{method_name} - Reconstruction Quality', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.show()
    
    @staticmethod
    def plot_performance_metrics(reduction_times: Dict[str, float], 
                               reconstruction_errors: Optional[Dict[str, float]] = None):
        """Plot performance metrics comparison"""
        
        fig, axes = plt.subplots(1, 2 if reconstruction_errors else 1, figsize=(12, 5))
        
        if reconstruction_errors is None:
            axes = [axes]
        
        # Computation times
        methods = list(reduction_times.keys())
        times = list(reduction_times.values())
        
        bars1 = axes[0].bar(methods, times, color=['skyblue', 'lightcoral', 'lightgreen'])
        axes[0].set_title('Computation Time Comparison', fontsize=14, fontweight='bold')
        axes[0].set_ylabel('Time (seconds)')
        axes[0].set_xlabel('Method')
        
        # Add value labels on bars
        for bar, time_val in zip(bars1, times):
            axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(times)*0.01,
                        f'{time_val:.2f}s', ha='center', va='bottom')
        
        # Reconstruction errors (if available)
        if reconstruction_errors:
            methods = list(reconstruction_errors.keys())
            errors = list(reconstruction_errors.values())
            
            bars2 = axes[1].bar(methods, errors, color=['skyblue', 'lightcoral', 'lightgreen'])
            axes[1].set_title('Reconstruction Error Comparison', fontsize=14, fontweight='bold')
            axes[1].set_ylabel('Mean Squared Error')
            axes[1].set_xlabel('Method')
            
            # Add value labels on bars
            for bar, error in zip(bars2, errors):
                axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(errors)*0.01,
                            f'{error:.4f}', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.show()


class ExperimentRunner:
    """Runs comprehensive dimensionality reduction experiments"""
    
    def __init__(self, config: ReductionConfig):
        self.config = config
        self.reducer = DimensionalityReducer(config)
    
    def run_complete_comparison(self, data: np.ndarray, labels: np.ndarray, 
                               dataset_name: str = "Dataset") -> Dict[str, np.ndarray]:
        """Run complete comparison of all dimensionality reduction methods"""
        
        logger.info(f"Running comprehensive comparison on {dataset_name}")
        logger.info(f"Original data shape: {data.shape}")
        
        # Standardize data for PCA and t-SNE
        scaler = StandardScaler()
        data_scaled = scaler.fit_transform(data)
        
        embeddings = {}
        
        # Apply PCA
        try:
            pca_embedding = self.reducer.apply_pca(data_scaled)
            embeddings['pca'] = pca_embedding
        except Exception as e:
            logger.error(f"PCA failed: {e}")
        
        # Apply t-SNE
        try:
            tsne_embedding = self.reducer.apply_tsne(data_scaled)
            embeddings['tsne'] = tsne_embedding
        except Exception as e:
            logger.error(f"t-SNE failed: {e}")
        
        # Train Autoencoder
        try:
            ae_embedding, encoder = self.reducer.train_autoencoder(data_scaled)
            embeddings['autoencoder'] = ae_embedding
            
            # Test reconstruction quality
            if 'autoencoder' in self.reducer.fitted_models:
                decoder = self.reducer.fitted_models['autoencoder']['decoder']
                reconstructed = decoder.predict(ae_embedding, verbose=0)
                
                # Calculate reconstruction error
                reconstruction_error = np.mean(np.square(data_scaled - reconstructed))
                logger.info(f"Autoencoder reconstruction error: {reconstruction_error:.6f}")
                
        except Exception as e:
            logger.error(f"Autoencoder failed: {e}")
        
        return embeddings
    
    def analyze_results(self, embeddings: Dict[str, np.ndarray], labels: np.ndarray,
                       dataset_name: str, original_data: np.ndarray):
        """Analyze and visualize results"""
        
        # Plot 2D embeddings
        ComparisonVisualizer.plot_2d_embeddings(embeddings, labels, dataset_name)
        
        # Plot performance metrics
        ComparisonVisualizer.plot_performance_metrics(self.reducer.reduction_times)
        
        # Show reconstruction quality for autoencoder
        if 'autoencoder' in self.reducer.fitted_models:
            decoder = self.reducer.fitted_models['autoencoder']['decoder']
            ae_embedding = embeddings.get('autoencoder')
            
            if ae_embedding is not None:
                reconstructed = decoder.predict(ae_embedding, verbose=0)
                ComparisonVisualizer.plot_reconstruction_quality(
                    original_data[:10], reconstructed[:10], 'Autoencoder'
                )
        
        # Print summary statistics
        self._print_summary_statistics(embeddings)
    
    def _print_summary_statistics(self, embeddings: Dict[str, np.ndarray]):
        """Print summary statistics for each method"""
        
        logger.info("\\n" + "="*60)
        logger.info("DIMENSIONALITY REDUCTION COMPARISON SUMMARY")
        logger.info("="*60)
        
        for method, embedding in embeddings.items():
            logger.info(f"\\n{method.upper()}:")
            logger.info(f"  Output shape: {embedding.shape}")
            logger.info(f"  Computation time: {self.reducer.reduction_times.get(method, 'N/A'):.2f}s")
            logger.info(f"  Mean: [{embedding.mean(axis=0)[0]:.4f}, {embedding.mean(axis=0)[1]:.4f}]")
            logger.info(f"  Std:  [{embedding.std(axis=0)[0]:.4f}, {embedding.std(axis=0)[1]:.4f}]")


def main():
    """Execute comprehensive dimensionality reduction comparison"""
    print("=== Dimensionality Reduction Techniques Comparison ===\\n")
    
    # Configuration
    config = ReductionConfig(
        target_dimensions=2,
        autoencoder_epochs=50,  # Reduced for demo
        autoencoder_batch_size=32,
        tsne_perplexity=30.0,
        tsne_learning_rate=200.0,
        tsne_iterations=1000
    )
    
    # Initialize experiment runner
    experiment_runner = ExperimentRunner(config)
    
    # Experiment 1: Digits dataset
    logger.info("=" * 60)
    logger.info("EXPERIMENT 1: DIGITS DATASET")
    logger.info("=" * 60)
    
    digits_data, digits_labels = DatasetGenerator.load_digits_dataset()
    digits_embeddings = experiment_runner.run_complete_comparison(
        digits_data, digits_labels, "Digits Dataset"
    )
    experiment_runner.analyze_results(
        digits_embeddings, digits_labels, "Digits Dataset", digits_data
    )
    
    # Experiment 2: MNIST dataset (subset)
    logger.info("\\n" + "=" * 60)
    logger.info("EXPERIMENT 2: MNIST DATASET (SUBSET)")
    logger.info("=" * 60)
    
    mnist_data, mnist_labels = DatasetGenerator.load_mnist_flattened()
    experiment_runner = ExperimentRunner(config)  # Reset for new experiment
    mnist_embeddings = experiment_runner.run_complete_comparison(
        mnist_data, mnist_labels, "MNIST Dataset"
    )
    experiment_runner.analyze_results(
        mnist_embeddings, mnist_labels, "MNIST Dataset", mnist_data
    )
    
    # Experiment 3: Swiss Roll dataset
    logger.info("\\n" + "=" * 60)
    logger.info("EXPERIMENT 3: SWISS ROLL DATASET")
    logger.info("=" * 60)
    
    swiss_data, swiss_colors = DatasetGenerator.generate_swiss_roll()
    experiment_runner = ExperimentRunner(config)  # Reset for new experiment
    swiss_embeddings = experiment_runner.run_complete_comparison(
        swiss_data, swiss_colors, "Swiss Roll Dataset"
    )
    experiment_runner.analyze_results(
        swiss_embeddings, swiss_colors, "Swiss Roll Dataset", swiss_data
    )


if __name__ == "__main__":
    main()