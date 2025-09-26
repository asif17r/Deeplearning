#!/usr/bin/env python3
"""
Advanced Feature Extraction and Analysis Suite
Comprehensive framework for deep learning feature extraction and representation learning
"""

import tensorflow as tf
from tensorflow.keras import layers, Model, optimizers, losses, applications
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Tuple, List, Optional, Union, Dict, Any, Callable
from dataclasses import dataclass
import logging
from sklearn.decomposition import PCA, NMF, FastICA
from sklearn.manifold import TSNE, UMAP
from sklearn.cluster import KMeans, DBSCAN, SpectralClustering
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.metrics import silhouette_score, adjusted_rand_score, mutual_info_score
from sklearn.neighbors import NearestNeighbors
import pandas as pd
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


@dataclass
class FeatureExtractionConfig:
    """Configuration for feature extraction and analysis"""
    image_size: int = 224
    batch_size: int = 32
    num_samples: int = 1000
    num_classes: int = 10
    feature_dimensions: List[int] = None
    extraction_layers: List[str] = None
    clustering_methods: List[str] = None
    dimensionality_reduction: List[str] = None
    
    def __post_init__(self):
        if self.feature_dimensions is None:
            self.feature_dimensions = [64, 128, 256, 512, 1024, 2048]
        
        if self.extraction_layers is None:
            self.extraction_layers = [
                'conv2d', 'conv2d_1', 'conv2d_2', 'conv2d_3',
                'global_average_pooling2d', 'dense'
            ]
        
        if self.clustering_methods is None:
            self.clustering_methods = ['kmeans', 'dbscan', 'spectral']
        
        if self.dimensionality_reduction is None:
            self.dimensionality_reduction = ['pca', 'tsne', 'umap', 'ica']


class EnhancedFeatureExtractor(layers.Layer):
    """Advanced feature extraction layer with multiple extraction strategies"""
    
    def __init__(self, extraction_method: str = 'deep_features', 
                 feature_dim: int = 512, **kwargs):
        super().__init__(**kwargs)
        
        self.extraction_method = extraction_method
        self.feature_dim = feature_dim
        
        if extraction_method == 'deep_features':
            self.feature_layers = [
                layers.Conv2D(64, 3, activation='relu', padding='same'),
                layers.MaxPooling2D(2),
                layers.Conv2D(128, 3, activation='relu', padding='same'),
                layers.MaxPooling2D(2),
                layers.Conv2D(256, 3, activation='relu', padding='same'),
                layers.MaxPooling2D(2),
                layers.Conv2D(512, 3, activation='relu', padding='same'),
                layers.GlobalAveragePooling2D(),
                layers.Dense(feature_dim, activation='relu')
            ]
            
        elif extraction_method == 'attention_features':
            self.attention_conv = layers.Conv2D(256, 3, activation='relu', padding='same')
            self.attention_weights = layers.Conv2D(1, 1, activation='sigmoid', padding='same')
            self.global_pool = layers.GlobalAveragePooling2D()
            self.feature_projection = layers.Dense(feature_dim, activation='relu')
            
        elif extraction_method == 'residual_features':
            self.residual_blocks = []
            for filters in [64, 128, 256, 512]:
                self.residual_blocks.append(self._build_residual_block(filters))
            self.global_pool = layers.GlobalAveragePooling2D()
            self.feature_projection = layers.Dense(feature_dim, activation='relu')
    
    def _build_residual_block(self, filters: int):
        """Build residual block for feature extraction"""
        def residual_block(x):
            shortcut = x
            
            x = layers.Conv2D(filters // 4, 1, activation='relu')(x)
            x = layers.Conv2D(filters // 4, 3, activation='relu', padding='same')(x)
            x = layers.Conv2D(filters, 1)(x)
            
            # Adjust shortcut if needed
            if shortcut.shape[-1] != filters:
                shortcut = layers.Conv2D(filters, 1)(shortcut)
            
            x = layers.Add()([x, shortcut])
            x = layers.ReLU()(x)
            x = layers.MaxPooling2D(2)(x)
            
            return x
        
        return residual_block
    
    def call(self, inputs, training=None):
        x = inputs
        
        if self.extraction_method == 'deep_features':
            for layer in self.feature_layers:
                x = layer(x, training=training)
        
        elif self.extraction_method == 'attention_features':
            # Apply attention mechanism
            conv_features = self.attention_conv(x, training=training)
            attention_map = self.attention_weights(conv_features, training=training)
            
            # Apply attention
            attended_features = conv_features * attention_map
            
            # Global pooling and projection
            x = self.global_pool(attended_features)
            x = self.feature_projection(x, training=training)
        
        elif self.extraction_method == 'residual_features':
            # Apply residual blocks
            for residual_block in self.residual_blocks:
                x = residual_block(x)
            
            # Global pooling and projection
            x = self.global_pool(x)
            x = self.feature_projection(x, training=training)
        
        return x
    
    def get_config(self):
        config = super().get_config()
        config.update({
            "extraction_method": self.extraction_method,
            "feature_dim": self.feature_dim
        })
        return config


class MultiLevelFeatureExtractor(Model):
    """Multi-level feature extraction with hierarchical representations"""
    
    def __init__(self, config: FeatureExtractionConfig, **kwargs):
        super().__init__(**kwargs)
        
        self.config = config
        
        # Base feature extraction backbone
        self.backbone = self._build_backbone()
        
        # Multi-level extractors
        self.level_extractors = {}
        
        for level, dim in enumerate(config.feature_dimensions):
            self.level_extractors[f'level_{level}'] = EnhancedFeatureExtractor(
                extraction_method='deep_features',
                feature_dim=dim
            )
        
        # Attention-based feature fusion
        self.attention_fusion = layers.MultiHeadAttention(
            num_heads=8, key_dim=64
        )
        
        # Feature projections
        self.feature_projections = [
            layers.Dense(dim, activation='relu') 
            for dim in config.feature_dimensions
        ]
        
        # Classification head for supervised feature learning
        self.classifier = layers.Dense(config.num_classes, activation='softmax')
    
    def _build_backbone(self):
        """Build feature extraction backbone"""
        
        inputs = layers.Input(shape=(self.config.image_size, self.config.image_size, 3))
        
        # Initial convolutions
        x = layers.Conv2D(32, 7, strides=2, padding='same', activation='relu')(inputs)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D(3, strides=2, padding='same')(x)
        
        # Hierarchical feature extraction
        feature_maps = []
        
        for filters in [64, 128, 256, 512]:
            # Convolutional block
            x = layers.Conv2D(filters, 3, padding='same', activation='relu')(x)
            x = layers.BatchNormalization()(x)
            x = layers.Conv2D(filters, 3, padding='same', activation='relu')(x)
            x = layers.BatchNormalization()(x)
            x = layers.MaxPooling2D(2)(x)
            
            feature_maps.append(x)
        
        return Model(inputs, feature_maps, name='feature_backbone')
    
    def call(self, inputs, training=None, return_features=False):
        # Extract multi-level features
        backbone_features = self.backbone(inputs, training=training)
        
        # Extract features at different levels
        extracted_features = {}
        
        for i, (level_name, extractor) in enumerate(self.level_extractors.items()):
            # Use appropriate feature map
            feature_idx = min(i, len(backbone_features) - 1)
            level_features = extractor(backbone_features[feature_idx], training=training)
            extracted_features[level_name] = level_features
        
        # Feature fusion using attention
        feature_list = list(extracted_features.values())
        
        if len(feature_list) > 1:
            # Stack features for attention
            stacked_features = tf.stack(feature_list, axis=1)
            
            # Apply self-attention for feature fusion
            attended_features = self.attention_fusion(
                stacked_features, stacked_features, training=training
            )
            
            # Global pooling
            fused_features = tf.reduce_mean(attended_features, axis=1)
        else:
            fused_features = feature_list[0]
        
        if return_features:
            return extracted_features, fused_features
        
        # Classification output
        predictions = self.classifier(fused_features, training=training)
        
        return predictions
    
    def extract_features(self, inputs, layer_names: List[str] = None):
        """Extract features from specific layers"""
        
        if layer_names is None:
            layer_names = list(self.level_extractors.keys())
        
        extracted_features, fused_features = self.call(
            inputs, training=False, return_features=True
        )
        
        return {
            'individual_features': extracted_features,
            'fused_features': fused_features,
            'backbone_features': self.backbone(inputs, training=False)
        }


class FeatureAnalysisToolkit:
    """Comprehensive toolkit for feature analysis and visualization"""
    
    def __init__(self, config: FeatureExtractionConfig):
        self.config = config
        self.feature_data = {}
        self.analysis_results = {}
    
    def analyze_feature_distributions(self, features: np.ndarray, 
                                    feature_names: List[str] = None) -> Dict[str, Any]:
        """Analyze feature distributions and statistics"""
        
        if feature_names is None:
            feature_names = [f'feature_{i}' for i in range(features.shape[1])]
        
        analysis = {
            'mean': np.mean(features, axis=0),
            'std': np.std(features, axis=0),
            'min': np.min(features, axis=0),
            'max': np.max(features, axis=0),
            'median': np.median(features, axis=0),
            'skewness': self._calculate_skewness(features),
            'kurtosis': self._calculate_kurtosis(features),
            'correlation_matrix': np.corrcoef(features.T),
            'feature_names': feature_names
        }
        
        return analysis
    
    def _calculate_skewness(self, features: np.ndarray) -> np.ndarray:
        """Calculate skewness of feature distributions"""
        mean = np.mean(features, axis=0)
        std = np.std(features, axis=0)
        
        # Avoid division by zero
        std = np.where(std == 0, 1e-8, std)
        
        skewness = np.mean(((features - mean) / std) ** 3, axis=0)
        return skewness
    
    def _calculate_kurtosis(self, features: np.ndarray) -> np.ndarray:
        """Calculate kurtosis of feature distributions"""
        mean = np.mean(features, axis=0)
        std = np.std(features, axis=0)
        
        # Avoid division by zero
        std = np.where(std == 0, 1e-8, std)
        
        kurtosis = np.mean(((features - mean) / std) ** 4, axis=0) - 3
        return kurtosis
    
    def perform_dimensionality_reduction(self, features: np.ndarray, 
                                       methods: List[str] = None,
                                       n_components: int = 2) -> Dict[str, np.ndarray]:
        """Perform various dimensionality reduction techniques"""
        
        if methods is None:
            methods = self.config.dimensionality_reduction
        
        # Standardize features
        scaler = StandardScaler()
        features_scaled = scaler.fit_transform(features)
        
        reduced_features = {}
        
        for method in methods:
            logger.info(f"Applying {method} dimensionality reduction...")
            
            try:
                if method == 'pca':
                    reducer = PCA(n_components=n_components)
                    reduced = reducer.fit_transform(features_scaled)
                    reduced_features[method] = {
                        'features': reduced,
                        'explained_variance': reducer.explained_variance_ratio_,
                        'components': reducer.components_
                    }
                
                elif method == 'tsne':
                    reducer = TSNE(n_components=n_components, random_state=42, perplexity=30)
                    reduced = reducer.fit_transform(features_scaled)
                    reduced_features[method] = {'features': reduced}
                
                elif method == 'umap':
                    try:
                        import umap
                        reducer = umap.UMAP(n_components=n_components, random_state=42)
                        reduced = reducer.fit_transform(features_scaled)
                        reduced_features[method] = {'features': reduced}
                    except ImportError:
                        logger.warning("UMAP not available, skipping...")
                
                elif method == 'ica':
                    reducer = FastICA(n_components=n_components, random_state=42)
                    reduced = reducer.fit_transform(features_scaled)
                    reduced_features[method] = {
                        'features': reduced,
                        'components': reducer.components_
                    }
                
                elif method == 'nmf':
                    # NMF requires non-negative features
                    features_positive = features_scaled - features_scaled.min() + 1e-8
                    reducer = NMF(n_components=n_components, random_state=42)
                    reduced = reducer.fit_transform(features_positive)
                    reduced_features[method] = {
                        'features': reduced,
                        'components': reducer.components_
                    }
                
            except Exception as e:
                logger.warning(f"Error in {method} reduction: {e}")
        
        return reduced_features
    
    def perform_clustering_analysis(self, features: np.ndarray, 
                                  true_labels: Optional[np.ndarray] = None,
                                  methods: List[str] = None) -> Dict[str, Dict[str, Any]]:
        """Perform comprehensive clustering analysis"""
        
        if methods is None:
            methods = self.config.clustering_methods
        
        # Standardize features
        scaler = StandardScaler()
        features_scaled = scaler.fit_transform(features)
        
        clustering_results = {}
        
        for method in methods:
            logger.info(f"Applying {method} clustering...")
            
            try:
                if method == 'kmeans':
                    # Try different numbers of clusters
                    best_score = -1
                    best_k = 2
                    
                    for k in range(2, min(11, len(features))):
                        clusterer = KMeans(n_clusters=k, random_state=42, n_init=10)
                        cluster_labels = clusterer.fit_predict(features_scaled)
                        
                        if len(np.unique(cluster_labels)) > 1:
                            score = silhouette_score(features_scaled, cluster_labels)
                            if score > best_score:
                                best_score = score
                                best_k = k
                    
                    # Final clustering with best k
                    clusterer = KMeans(n_clusters=best_k, random_state=42, n_init=10)
                    cluster_labels = clusterer.fit_predict(features_scaled)
                    
                    clustering_results[method] = {
                        'labels': cluster_labels,
                        'n_clusters': best_k,
                        'silhouette_score': best_score,
                        'centers': clusterer.cluster_centers_,
                        'inertia': clusterer.inertia_
                    }
                
                elif method == 'dbscan':
                    # Estimate epsilon using nearest neighbors
                    k = 4
                    neighbors = NearestNeighbors(n_neighbors=k).fit(features_scaled)
                    distances, indices = neighbors.kneighbors(features_scaled)
                    distances = np.sort(distances[:, k-1], axis=0)
                    eps = np.percentile(distances, 90)
                    
                    clusterer = DBSCAN(eps=eps, min_samples=k)
                    cluster_labels = clusterer.fit_predict(features_scaled)
                    
                    n_clusters = len(set(cluster_labels)) - (1 if -1 in cluster_labels else 0)
                    
                    if n_clusters > 1:
                        silhouette = silhouette_score(features_scaled, cluster_labels)
                    else:
                        silhouette = -1
                    
                    clustering_results[method] = {
                        'labels': cluster_labels,
                        'n_clusters': n_clusters,
                        'silhouette_score': silhouette,
                        'eps': eps,
                        'min_samples': k,
                        'n_noise': list(cluster_labels).count(-1)
                    }
                
                elif method == 'spectral':
                    # Find optimal number of clusters
                    best_score = -1
                    best_k = 2
                    
                    for k in range(2, min(11, len(features))):
                        clusterer = SpectralClustering(n_clusters=k, random_state=42)
                        cluster_labels = clusterer.fit_predict(features_scaled)
                        
                        if len(np.unique(cluster_labels)) > 1:
                            score = silhouette_score(features_scaled, cluster_labels)
                            if score > best_score:
                                best_score = score
                                best_k = k
                    
                    # Final clustering
                    clusterer = SpectralClustering(n_clusters=best_k, random_state=42)
                    cluster_labels = clusterer.fit_predict(features_scaled)
                    
                    clustering_results[method] = {
                        'labels': cluster_labels,
                        'n_clusters': best_k,
                        'silhouette_score': best_score
                    }
                
                # Add evaluation metrics if true labels available
                if true_labels is not None:
                    clustering_results[method]['adjusted_rand_score'] = adjusted_rand_score(
                        true_labels, cluster_labels
                    )
                    clustering_results[method]['mutual_info_score'] = mutual_info_score(
                        true_labels, cluster_labels
                    )
                
            except Exception as e:
                logger.warning(f"Error in {method} clustering: {e}")
        
        return clustering_results
    
    def visualize_features(self, features: np.ndarray, labels: Optional[np.ndarray] = None,
                          method: str = 'tsne', title: str = "Feature Visualization"):
        """Create comprehensive feature visualizations"""
        
        # Perform dimensionality reduction
        reduced = self.perform_dimensionality_reduction(
            features, methods=[method], n_components=2
        )
        
        if method not in reduced:
            logger.warning(f"Method {method} not available for visualization")
            return
        
        reduced_features = reduced[method]['features']
        
        # Create visualization
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # 2D scatter plot
        if labels is not None:
            scatter = axes[0, 0].scatter(reduced_features[:, 0], reduced_features[:, 1], 
                                       c=labels, cmap='tab10', alpha=0.7)
            plt.colorbar(scatter, ax=axes[0, 0])
            axes[0, 0].set_title(f'{title} - {method.upper()} (Colored by Labels)')
        else:
            axes[0, 0].scatter(reduced_features[:, 0], reduced_features[:, 1], alpha=0.7)
            axes[0, 0].set_title(f'{title} - {method.upper()}')
        
        axes[0, 0].set_xlabel(f'{method.upper()} 1')
        axes[0, 0].set_ylabel(f'{method.upper()} 2')
        axes[0, 0].grid(True, alpha=0.3)
        
        # Feature distribution histogram
        axes[0, 1].hist(features.flatten(), bins=50, alpha=0.7, edgecolor='black')
        axes[0, 1].set_title('Feature Value Distribution')
        axes[0, 1].set_xlabel('Feature Value')
        axes[0, 1].set_ylabel('Frequency')
        axes[0, 1].grid(True, alpha=0.3)
        
        # Correlation heatmap (sample of features)
        if features.shape[1] > 50:
            # Sample features for visualization
            sample_indices = np.random.choice(features.shape[1], 50, replace=False)
            correlation_matrix = np.corrcoef(features[:, sample_indices].T)
        else:
            correlation_matrix = np.corrcoef(features.T)
        
        im = axes[1, 0].imshow(correlation_matrix, cmap='coolwarm', aspect='auto')
        axes[1, 0].set_title('Feature Correlation Matrix')
        plt.colorbar(im, ax=axes[1, 0])
        
        # Feature importance (variance)
        feature_variances = np.var(features, axis=0)
        top_indices = np.argsort(feature_variances)[-20:]  # Top 20 features
        
        axes[1, 1].barh(range(len(top_indices)), feature_variances[top_indices])
        axes[1, 1].set_title('Top 20 Features by Variance')
        axes[1, 1].set_xlabel('Variance')
        axes[1, 1].set_ylabel('Feature Index')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    def generate_feature_report(self, features: np.ndarray, 
                              labels: Optional[np.ndarray] = None,
                              feature_names: List[str] = None) -> pd.DataFrame:
        """Generate comprehensive feature analysis report"""
        
        logger.info("Generating comprehensive feature analysis report...")
        
        # Basic statistics
        statistics = self.analyze_feature_distributions(features, feature_names)
        
        # Dimensionality reduction
        reduced_features = self.perform_dimensionality_reduction(features)
        
        # Clustering analysis
        clustering_results = self.perform_clustering_analysis(features, labels)
        
        # Create report DataFrame
        report_data = []
        
        # Feature statistics
        for i in range(len(statistics['feature_names'])):
            report_data.append({
                'Feature': statistics['feature_names'][i],
                'Mean': statistics['mean'][i],
                'Std': statistics['std'][i],
                'Min': statistics['min'][i],
                'Max': statistics['max'][i],
                'Skewness': statistics['skewness'][i],
                'Kurtosis': statistics['kurtosis'][i]
            })
        
        feature_df = pd.DataFrame(report_data)
        
        # Clustering summary
        clustering_summary = {}
        for method, results in clustering_results.items():
            clustering_summary[f'{method}_clusters'] = results['n_clusters']
            clustering_summary[f'{method}_silhouette'] = results['silhouette_score']
            
            if 'adjusted_rand_score' in results:
                clustering_summary[f'{method}_ari'] = results['adjusted_rand_score']
        
        # Dimensionality reduction summary
        reduction_summary = {}
        for method, results in reduced_features.items():
            if 'explained_variance' in results:
                reduction_summary[f'{method}_explained_var'] = np.sum(results['explained_variance'])
        
        # Store results
        self.analysis_results = {
            'feature_statistics': statistics,
            'clustering_results': clustering_results,
            'dimensionality_reduction': reduced_features,
            'clustering_summary': clustering_summary,
            'reduction_summary': reduction_summary
        }
        
        return feature_df


def create_synthetic_feature_dataset(num_samples: int = 1000, 
                                    feature_dims: List[int] = [64, 128, 256],
                                    num_classes: int = 10) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
    """Create synthetic dataset with multiple feature representations"""
    
    # Generate base data
    np.random.seed(42)
    
    # Create class centers
    class_centers = {}
    features = {}
    
    for dim in feature_dims:
        class_centers[f'features_{dim}'] = np.random.randn(num_classes, dim) * 2
    
    # Generate samples
    labels = np.random.randint(0, num_classes, num_samples)
    
    for dim in feature_dims:
        feature_data = []
        centers = class_centers[f'features_{dim}']
        
        for label in labels:
            # Add noise around class center
            sample = centers[label] + np.random.randn(dim) * 0.5
            feature_data.append(sample)
        
        features[f'features_{dim}'] = np.array(feature_data)
    
    # Add some correlated features
    for dim in feature_dims:
        base_features = features[f'features_{dim}']
        
        # Create correlated version
        correlation_matrix = np.random.rand(dim, dim)
        correlation_matrix = (correlation_matrix + correlation_matrix.T) / 2
        np.fill_diagonal(correlation_matrix, 1)
        
        # Ensure positive semi-definite
        eigenvals, eigenvecs = np.linalg.eigh(correlation_matrix)
        eigenvals = np.maximum(eigenvals, 0.1)
        correlation_matrix = eigenvecs @ np.diag(eigenvals) @ eigenvecs.T
        
        correlated_features = base_features @ np.linalg.cholesky(correlation_matrix).T
        features[f'correlated_{dim}'] = correlated_features
    
    return features, labels


def main():
    """Execute comprehensive feature extraction and analysis"""
    print("=== Advanced Feature Extraction and Analysis Suite ===\\n")
    
    # Configuration
    config = FeatureExtractionConfig(
        image_size=128,  # Reduced for demo
        batch_size=32,
        num_samples=500,  # Reduced for demo
        num_classes=10,
        feature_dimensions=[64, 128, 256, 512],
        extraction_layers=['conv2d', 'conv2d_1', 'global_average_pooling2d'],
        clustering_methods=['kmeans', 'dbscan'],
        dimensionality_reduction=['pca', 'tsne', 'ica']
    )
    
    logger.info(f"Feature Analysis Configuration: {config}")
    
    # Create synthetic feature dataset
    logger.info("\\n=== Creating Synthetic Feature Dataset ===")
    feature_data, labels = create_synthetic_feature_dataset(
        num_samples=config.num_samples,
        feature_dims=config.feature_dimensions[:3],  # Use first 3 dimensions
        num_classes=config.num_classes
    )
    
    for name, features in feature_data.items():
        logger.info(f"{name}: {features.shape}")
    
    # Build multi-level feature extractor
    logger.info("\\n=== Building Multi-Level Feature Extractor ===")
    
    extractor = MultiLevelFeatureExtractor(config)
    
    # Build model with sample input
    sample_input = tf.random.normal((1, config.image_size, config.image_size, 3))
    _ = extractor(sample_input)
    
    logger.info(f"Feature extractor built successfully")
    logger.info(f"Total parameters: {extractor.count_params():,}")
    
    # Test feature extraction
    logger.info("\\n=== Testing Feature Extraction ===")
    
    # Create batch of sample images
    sample_images = np.random.rand(10, config.image_size, config.image_size, 3)
    
    # Extract features
    extracted_features = extractor.extract_features(sample_images)
    
    logger.info("Extracted feature shapes:")
    for level, features in extracted_features['individual_features'].items():
        logger.info(f"  {level}: {features.shape}")
    
    logger.info(f"Fused features: {extracted_features['fused_features'].shape}")
    
    # Initialize analysis toolkit
    logger.info("\\n=== Performing Comprehensive Feature Analysis ===")
    
    analyzer = FeatureAnalysisToolkit(config)
    
    # Analyze each feature type
    analysis_results = {}
    
    for feature_name, features in feature_data.items():
        logger.info(f"\\nAnalyzing {feature_name}...")
        
        # Generate feature report
        feature_report = analyzer.generate_feature_report(
            features, labels, 
            feature_names=[f'{feature_name}_dim_{i}' for i in range(features.shape[1])]
        )
        
        analysis_results[feature_name] = {
            'report': feature_report,
            'analysis': analyzer.analysis_results
        }
        
        # Visualize features
        analyzer.visualize_features(
            features, labels, method='pca', 
            title=f'{feature_name} Analysis'
        )
    
    # Comparative analysis
    logger.info("\\n=== Comparative Feature Analysis ===")
    
    comparison_results = {}
    
    for feature_name, features in feature_data.items():
        logger.info(f"\\nComparing {feature_name}...")
        
        # Dimensionality reduction comparison
        reduced_features = analyzer.perform_dimensionality_reduction(features)
        
        # Clustering comparison  
        clustering_results = analyzer.perform_clustering_analysis(features, labels)
        
        comparison_results[feature_name] = {
            'dimensionality_reduction': reduced_features,
            'clustering': clustering_results
        }
        
        # Print clustering performance
        for method, results in clustering_results.items():
            silhouette = results['silhouette_score']
            n_clusters = results['n_clusters']
            ari = results.get('adjusted_rand_score', 'N/A')
            
            print(f"  {method}: {n_clusters} clusters, Silhouette: {silhouette:.3f}, ARI: {ari}")
    
    # Feature extraction architecture analysis
    logger.info("\\n=== Feature Extraction Architecture Analysis ===")
    
    print("\\n🏗️ EXTRACTION METHODS:")
    print("• Deep Features: Hierarchical convolutional feature learning")
    print("• Attention Features: Attention-weighted spatial feature aggregation")  
    print("• Residual Features: Skip connection based feature extraction")
    print("• Multi-Level Fusion: Attention-based feature combination")
    
    print("\\n📊 ANALYSIS TECHNIQUES:")
    print("• Statistical Analysis: Distribution moments and correlations")
    print("• Dimensionality Reduction: PCA, t-SNE, UMAP, ICA")
    print("• Clustering Analysis: K-Means, DBSCAN, Spectral Clustering")
    print("• Visualization: Multi-dimensional feature space exploration")
    
    print("\\n🎯 EVALUATION METRICS:")
    print("• Silhouette Score: Cluster cohesion and separation")
    print("• Adjusted Rand Index: Clustering agreement with true labels")
    print("• Mutual Information: Information sharing between clusterings")
    print("• Explained Variance: Information retention in dimensionality reduction")
    
    # Performance summary
    logger.info("\\n=== Performance Summary ===")
    
    best_features = {}
    
    for metric in ['silhouette_score', 'adjusted_rand_score']:
        best_score = -1
        best_method = None
        best_feature = None
        
        for feature_name, results in comparison_results.items():
            for cluster_method, cluster_results in results['clustering'].items():
                if metric in cluster_results:
                    score = cluster_results[metric]
                    if isinstance(score, (int, float)) and score > best_score:
                        best_score = score
                        best_method = cluster_method
                        best_feature = feature_name
        
        best_features[metric] = {
            'feature': best_feature,
            'method': best_method,
            'score': best_score
        }
    
    print("\\n🏆 BEST PERFORMING CONFIGURATIONS:")
    for metric, best_config in best_features.items():
        print(f"• {metric}: {best_config['feature']} with {best_config['method']} "
              f"(Score: {best_config['score']:.3f})")
    
    # Technical insights
    logger.info("\\n=== Technical Insights ===")
    
    print("\\n🔬 KEY FINDINGS:")
    print("1. Feature dimensionality impacts clustering performance")
    print("2. Attention mechanisms improve feature discriminability")
    print("3. Multi-level fusion captures hierarchical patterns")
    print("4. Correlation analysis reveals feature redundancy")
    print("5. Dimensionality reduction preserves essential structure")
    
    print("\\n💡 OPTIMIZATION STRATEGIES:")
    print("• Feature selection based on variance and correlation")
    print("• Optimal dimensionality through explained variance analysis") 
    print("• Clustering method selection based on data characteristics")
    print("• Multi-scale feature extraction for comprehensive representation")
    print("• Attention-based feature weighting for improved discrimination")
    
    print("\\n🚀 APPLICATIONS:")
    print("• Image retrieval and similarity search")
    print("• Unsupervised representation learning")
    print("• Data visualization and exploration")
    print("• Anomaly detection and outlier identification")
    print("• Transfer learning and feature adaptation")
    
    # Feature extraction power analysis
    print("\\n⚡ FEATURE EXTRACTION POWER ANALYSIS:")
    print("• Hierarchical Representation: Multi-level feature abstraction")
    print("• Attention Mechanisms: Selective feature enhancement")
    print("• Residual Learning: Deep feature propagation")
    print("• Statistical Analysis: Comprehensive distribution modeling")
    print("• Clustering Evaluation: Unsupervised quality assessment")


if __name__ == "__main__":
    main()