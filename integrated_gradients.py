#!/usr/bin/env python3
"""
Advanced Integrated Gradients Attribution Suite
Implements state-of-the-art attribution methods for deep neural networks
"""

import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple, List, Optional, Union, Callable, Any, Dict
from dataclasses import dataclass
import logging
from scipy import ndimage
from sklearn.metrics import auc
import cv2
from pathlib import Path
import seaborn as sns

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


@dataclass
class AttributionConfig:
    """Configuration for attribution analysis"""
    steps: int = 50  # Number of interpolation steps
    batch_size: int = 32
    baseline_mode: str = 'zeros'  # 'zeros', 'blur', 'random', 'max_distance'
    smooth_samples: int = 25  # For SmoothGrad
    noise_level: float = 0.1  # For SmoothGrad
    blur_sigma: float = 1.0  # For blur baseline
    

class BaselineGenerator:
    """Generate various types of baselines for attribution"""
    
    @staticmethod
    def zeros_baseline(input_shape: Tuple[int, ...]) -> np.ndarray:
        """Generate zeros baseline"""
        return np.zeros(input_shape, dtype=np.float32)
    
    @staticmethod
    def blur_baseline(image: np.ndarray, sigma: float = 1.0) -> np.ndarray:
        """Generate blurred baseline"""
        if len(image.shape) == 3:
            blurred = np.zeros_like(image)
            for c in range(image.shape[-1]):
                blurred[:, :, c] = ndimage.gaussian_filter(
                    image[:, :, c], sigma=sigma
                )
        else:
            blurred = ndimage.gaussian_filter(image, sigma=sigma)
        
        return blurred.astype(np.float32)
    
    @staticmethod
    def random_baseline(input_shape: Tuple[int, ...], 
                       mean: float = 0.5, std: float = 0.1) -> np.ndarray:
        """Generate random baseline"""
        baseline = np.random.normal(mean, std, input_shape)
        return np.clip(baseline, 0.0, 1.0).astype(np.float32)
    
    @staticmethod
    def max_distance_baseline(image: np.ndarray) -> np.ndarray:
        """Generate maximum distance baseline (inverted colors)"""
        return (1.0 - image).astype(np.float32)
    
    @staticmethod
    def uniform_baseline(input_shape: Tuple[int, ...], value: float = 0.5) -> np.ndarray:
        """Generate uniform value baseline"""
        return np.full(input_shape, value, dtype=np.float32)


class IntegratedGradientsCore:
    """Core implementation of Integrated Gradients"""
    
    def __init__(self, model: tf.keras.Model, config: AttributionConfig):
        self.model = model
        self.config = config
        self.baseline_gen = BaselineGenerator()
    
    def _get_baseline(self, input_image: np.ndarray) -> np.ndarray:
        """Generate baseline based on configuration"""
        
        if self.config.baseline_mode == 'zeros':
            return self.baseline_gen.zeros_baseline(input_image.shape)
        elif self.config.baseline_mode == 'blur':
            return self.baseline_gen.blur_baseline(input_image, self.config.blur_sigma)
        elif self.config.baseline_mode == 'random':
            return self.baseline_gen.random_baseline(input_image.shape)
        elif self.config.baseline_mode == 'max_distance':
            return self.baseline_gen.max_distance_baseline(input_image)
        elif self.config.baseline_mode == 'uniform':
            return self.baseline_gen.uniform_baseline(input_image.shape)
        else:
            raise ValueError(f"Unknown baseline mode: {self.config.baseline_mode}")
    
    def _interpolate_inputs(self, baseline: np.ndarray, 
                           input_image: np.ndarray) -> np.ndarray:
        """Generate interpolated inputs along the path"""
        
        # Create alpha values for interpolation
        alphas = np.linspace(0.0, 1.0, self.config.steps + 1)[1:]  # Exclude 0
        alphas = alphas.reshape(-1, 1, 1, 1) if len(input_image.shape) == 3 else alphas.reshape(-1, 1, 1)
        
        # Expand dimensions for broadcasting
        baseline_expanded = np.expand_dims(baseline, 0)
        input_expanded = np.expand_dims(input_image, 0)
        
        # Linear interpolation
        interpolated = baseline_expanded + alphas * (input_expanded - baseline_expanded)
        
        return interpolated
    
    def _compute_gradients(self, inputs: np.ndarray, 
                          target_class: Optional[int] = None) -> np.ndarray:
        """Compute gradients for batch of interpolated inputs"""
        
        gradients_list = []
        
        # Process in batches to avoid memory issues
        for i in range(0, len(inputs), self.config.batch_size):
            batch = inputs[i:i + self.config.batch_size]
            batch_tensor = tf.convert_to_tensor(batch, dtype=tf.float32)
            
            with tf.GradientTape() as tape:
                tape.watch(batch_tensor)
                predictions = self.model(batch_tensor)
                
                if target_class is None:
                    # Use predicted class
                    target_class = tf.argmax(predictions[0])
                
                # Get target class scores
                target_scores = predictions[:, target_class]
            
            # Compute gradients
            batch_gradients = tape.gradient(target_scores, batch_tensor)
            gradients_list.append(batch_gradients.numpy())
        
        return np.concatenate(gradients_list, axis=0)
    
    def integrated_gradients(self, input_image: np.ndarray, 
                           target_class: Optional[int] = None) -> np.ndarray:
        """Compute integrated gradients attribution"""
        
        # Get baseline
        baseline = self._get_baseline(input_image)
        
        # Generate interpolated inputs
        interpolated_inputs = self._interpolate_inputs(baseline, input_image)
        
        # Compute gradients for interpolated inputs
        gradients = self._compute_gradients(interpolated_inputs, target_class)
        
        # Compute average gradients
        avg_gradients = np.mean(gradients, axis=0)
        
        # Multiply by input difference (Integrated Gradients formula)
        integrated_gradients = (input_image - baseline) * avg_gradients
        
        return integrated_gradients


class AdvancedAttributionMethods:
    """Advanced attribution methods building on Integrated Gradients"""
    
    def __init__(self, model: tf.keras.Model, config: AttributionConfig):
        self.model = model
        self.config = config
        self.ig_core = IntegratedGradientsCore(model, config)
    
    def smooth_integrated_gradients(self, input_image: np.ndarray, 
                                   target_class: Optional[int] = None) -> np.ndarray:
        """SmoothGrad version of Integrated Gradients"""
        
        attributions = []
        
        for _ in range(self.config.smooth_samples):
            # Add noise to input
            noise = np.random.normal(0, self.config.noise_level, input_image.shape)
            noisy_image = np.clip(input_image + noise, 0.0, 1.0)
            
            # Compute IG for noisy image
            attribution = self.ig_core.integrated_gradients(noisy_image, target_class)
            attributions.append(attribution)
        
        # Average attributions
        smooth_attribution = np.mean(attributions, axis=0)
        
        return smooth_attribution
    
    def expected_gradients(self, input_image: np.ndarray, 
                          target_class: Optional[int] = None,
                          num_references: int = 10) -> np.ndarray:
        """Expected Gradients - using multiple random baselines"""
        
        attributions = []
        
        for _ in range(num_references):
            # Generate random baseline
            baseline = self.ig_core.baseline_gen.random_baseline(input_image.shape)
            
            # Temporarily change baseline mode
            original_mode = self.config.baseline_mode
            temp_ig = IntegratedGradientsCore(self.model, self.config)
            
            # Use the random baseline directly
            interpolated_inputs = temp_ig._interpolate_inputs(baseline, input_image)
            gradients = temp_ig._compute_gradients(interpolated_inputs, target_class)
            avg_gradients = np.mean(gradients, axis=0)
            attribution = (input_image - baseline) * avg_gradients
            
            attributions.append(attribution)
        
        # Average over all baselines
        expected_attribution = np.mean(attributions, axis=0)
        
        return expected_attribution
    
    def integrated_gradients_blur(self, input_image: np.ndarray,
                                 target_class: Optional[int] = None,
                                 blur_levels: List[float] = None) -> Dict[str, np.ndarray]:
        """IG with multiple blur levels as baselines"""
        
        if blur_levels is None:
            blur_levels = [0.5, 1.0, 2.0, 4.0]
        
        attributions = {}
        
        for sigma in blur_levels:
            baseline = self.ig_core.baseline_gen.blur_baseline(input_image, sigma)
            
            # Compute IG with this baseline
            interpolated_inputs = self.ig_core._interpolate_inputs(baseline, input_image)
            gradients = self.ig_core._compute_gradients(interpolated_inputs, target_class)
            avg_gradients = np.mean(gradients, axis=0)
            attribution = (input_image - baseline) * avg_gradients
            
            attributions[f'blur_sigma_{sigma}'] = attribution
        
        return attributions
    
    def guided_integrated_gradients(self, input_image: np.ndarray,
                                   target_class: Optional[int] = None) -> np.ndarray:
        """Guided IG - only positive attributions"""
        
        attribution = self.ig_core.integrated_gradients(input_image, target_class)
        
        # Keep only positive attributions
        guided_attribution = np.maximum(attribution, 0)
        
        return guided_attribution
    
    def layer_integrated_gradients(self, input_image: np.ndarray,
                                  layer_name: str,
                                  target_class: Optional[int] = None) -> np.ndarray:
        """Compute IG for intermediate layer activations"""
        
        # Create model that outputs intermediate layer
        layer_model = tf.keras.Model(
            inputs=self.model.input,
            outputs=self.model.get_layer(layer_name).output
        )
        
        # Get baseline
        baseline = self.ig_core._get_baseline(input_image)
        
        # Generate interpolated inputs
        interpolated_inputs = self.ig_core._interpolate_inputs(baseline, input_image)
        
        # Compute activations for interpolated inputs
        activations_list = []
        
        for i in range(0, len(interpolated_inputs), self.config.batch_size):
            batch = interpolated_inputs[i:i + self.config.batch_size]
            batch_activations = layer_model.predict(batch, verbose=0)
            activations_list.append(batch_activations)
        
        activations = np.concatenate(activations_list, axis=0)
        
        # Average activations
        avg_activations = np.mean(activations, axis=0)
        
        return avg_activations


class AttributionEvaluator:
    """Evaluate attribution quality using various metrics"""
    
    @staticmethod
    def faithfulness_correlation(model: tf.keras.Model, 
                               input_image: np.ndarray,
                               attribution: np.ndarray,
                               num_steps: int = 20) -> float:
        """Compute faithfulness as correlation with model output changes"""
        
        # Get baseline prediction
        baseline_pred = model.predict(np.expand_dims(input_image, 0), verbose=0)[0]
        target_class = np.argmax(baseline_pred)
        baseline_score = baseline_pred[target_class]
        
        # Sort pixels by attribution magnitude
        flat_attr = attribution.reshape(-1, attribution.shape[-1])
        attr_magnitudes = np.sum(np.abs(flat_attr), axis=-1)
        sorted_indices = np.argsort(attr_magnitudes)[::-1]  # Descending
        
        # Gradually remove most important pixels
        modified_image = input_image.copy()
        scores = [baseline_score]
        
        pixels_per_step = len(sorted_indices) // num_steps
        
        for step in range(1, num_steps + 1):
            # Remove pixels for this step
            end_idx = min(step * pixels_per_step, len(sorted_indices))
            indices_to_remove = sorted_indices[:end_idx]
            
            # Convert flat indices back to 2D coordinates
            if len(input_image.shape) == 3:
                h, w, c = input_image.shape
                y_coords, x_coords = np.divmod(indices_to_remove, w)
                modified_image[y_coords, x_coords] = 0.0
            else:
                h, w = input_image.shape
                y_coords, x_coords = np.divmod(indices_to_remove, w)
                modified_image[y_coords, x_coords] = 0.0
            
            # Get prediction for modified image
            pred = model.predict(np.expand_dims(modified_image, 0), verbose=0)[0]
            scores.append(pred[target_class])
        
        # Compute correlation between attribution ranking and score drops
        score_drops = [baseline_score - score for score in scores]
        step_values = list(range(len(scores)))
        
        correlation = np.corrcoef(step_values, score_drops)[0, 1]
        
        return correlation if not np.isnan(correlation) else 0.0
    
    @staticmethod
    def insertion_auc(model: tf.keras.Model,
                     input_image: np.ndarray,
                     attribution: np.ndarray,
                     num_steps: int = 20) -> float:
        """Compute insertion AUC metric"""
        
        # Start with zeros baseline
        baseline = np.zeros_like(input_image)
        target_class = np.argmax(model.predict(np.expand_dims(input_image, 0), verbose=0)[0])
        
        # Sort pixels by attribution magnitude
        flat_attr = attribution.reshape(-1, attribution.shape[-1])
        attr_magnitudes = np.sum(np.abs(flat_attr), axis=-1)
        sorted_indices = np.argsort(attr_magnitudes)[::-1]  # Descending
        
        # Gradually add most important pixels
        modified_image = baseline.copy()
        scores = []
        
        pixels_per_step = len(sorted_indices) // num_steps
        
        for step in range(num_steps + 1):
            if step == 0:
                pred = model.predict(np.expand_dims(modified_image, 0), verbose=0)[0]
                scores.append(pred[target_class])
                continue
            
            # Add pixels for this step
            end_idx = min(step * pixels_per_step, len(sorted_indices))
            indices_to_add = sorted_indices[:end_idx]
            
            # Convert flat indices back to coordinates and add original pixels
            if len(input_image.shape) == 3:
                h, w, c = input_image.shape
                y_coords, x_coords = np.divmod(indices_to_add, w)
                modified_image[y_coords, x_coords] = input_image[y_coords, x_coords]
            else:
                h, w = input_image.shape
                y_coords, x_coords = np.divmod(indices_to_add, w)
                modified_image[y_coords, x_coords] = input_image[y_coords, x_coords]
            
            # Get prediction
            pred = model.predict(np.expand_dims(modified_image, 0), verbose=0)[0]
            scores.append(pred[target_class])
        
        # Compute AUC
        x_values = np.linspace(0, 1, len(scores))
        auc_score = auc(x_values, scores)
        
        return auc_score


class AttributionVisualizer:
    """Advanced visualization for attribution results"""
    
    @staticmethod
    def plot_attribution_heatmap(input_image: np.ndarray,
                               attribution: np.ndarray,
                               method_name: str = "",
                               percentile_threshold: float = 99.0):
        """Plot attribution as heatmap overlay"""
        
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # Original image
        axes[0].imshow(input_image)
        axes[0].set_title('Original Image', fontsize=14, fontweight='bold')
        axes[0].axis('off')
        
        # Attribution heatmap
        if len(attribution.shape) == 3:
            attr_magnitude = np.sum(np.abs(attribution), axis=-1)
        else:
            attr_magnitude = np.abs(attribution)
        
        # Threshold based on percentile
        threshold = np.percentile(attr_magnitude, percentile_threshold)
        attr_thresholded = np.where(attr_magnitude >= threshold, attr_magnitude, 0)
        
        im = axes[1].imshow(attr_thresholded, cmap='hot')
        axes[1].set_title(f'{method_name}\\nAttribution Heatmap', fontsize=14, fontweight='bold')
        axes[1].axis('off')
        plt.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)
        
        # Overlay
        if len(input_image.shape) == 3:
            overlay_attr = np.stack([attr_thresholded] * 3, axis=-1)
        else:
            overlay_attr = np.stack([attr_thresholded] * 3, axis=-1)
            input_image = np.stack([input_image] * 3, axis=-1)
        
        # Normalize overlay
        if np.max(overlay_attr) > 0:
            overlay_attr = overlay_attr / np.max(overlay_attr)
        
        overlaid = 0.7 * input_image + 0.3 * overlay_attr
        overlaid = np.clip(overlaid, 0, 1)
        
        axes[2].imshow(overlaid)
        axes[2].set_title(f'{method_name}\\nOverlay', fontsize=14, fontweight='bold')
        axes[2].axis('off')
        
        plt.tight_layout()
        plt.show()
    
    @staticmethod
    def plot_attribution_distribution(attributions: Dict[str, np.ndarray]):
        """Plot distribution of attribution values for different methods"""
        
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        
        colors = plt.cm.Set1(np.linspace(0, 1, len(attributions)))
        
        # Attribution value distributions
        for i, (method, attr) in enumerate(attributions.items()):
            flat_attr = attr.flatten()
            axes[0].hist(flat_attr, bins=50, alpha=0.7, label=method, 
                        color=colors[i], density=True)
        
        axes[0].set_title('Attribution Value Distribution', fontsize=14, fontweight='bold')
        axes[0].set_xlabel('Attribution Value')
        axes[0].set_ylabel('Density')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Attribution magnitude comparison
        magnitudes = {}
        for method, attr in attributions.items():
            if len(attr.shape) == 3:
                magnitudes[method] = np.sum(np.abs(attr), axis=-1)
            else:
                magnitudes[method] = np.abs(attr)
        
        method_names = list(magnitudes.keys())
        mean_magnitudes = [np.mean(mag) for mag in magnitudes.values()]
        std_magnitudes = [np.std(mag) for mag in magnitudes.values()]
        
        bars = axes[1].bar(method_names, mean_magnitudes, yerr=std_magnitudes, 
                          color=colors[:len(method_names)], alpha=0.7, capsize=5)
        axes[1].set_title('Mean Attribution Magnitude', fontsize=14, fontweight='bold')
        axes[1].set_ylabel('Mean Absolute Attribution')
        axes[1].tick_params(axis='x', rotation=45)
        
        # Add value labels on bars
        for bar, mag in zip(bars, mean_magnitudes):
            axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001,
                        f'{mag:.4f}', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.show()
    
    @staticmethod
    def plot_faithfulness_comparison(faithfulness_scores: Dict[str, float]):
        """Plot faithfulness comparison across methods"""
        
        methods = list(faithfulness_scores.keys())
        scores = list(faithfulness_scores.values())
        
        plt.figure(figsize=(10, 6))
        bars = plt.bar(methods, scores, color=plt.cm.viridis(np.linspace(0, 1, len(methods))))
        
        plt.title('Attribution Method Faithfulness Comparison', 
                 fontsize=16, fontweight='bold')
        plt.ylabel('Faithfulness Score (Correlation)', fontsize=12)
        plt.ylim(0, 1)
        
        # Add value labels
        for bar, score in zip(bars, scores):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{score:.3f}', ha='center', va='bottom', fontweight='bold')
        
        plt.xticks(rotation=45, ha='right')
        plt.grid(True, alpha=0.3, axis='y')
        plt.tight_layout()
        plt.show()


def main():
    """Execute comprehensive Integrated Gradients analysis"""
    print("=== Advanced Integrated Gradients Attribution Suite ===\\n")
    
    # Configuration
    config = AttributionConfig(
        steps=50,
        batch_size=16,
        baseline_mode='zeros',
        smooth_samples=20,
        noise_level=0.1,
        blur_sigma=1.0
    )
    
    # Load pre-trained model
    logger.info("Loading pre-trained model...")
    model = tf.keras.applications.ResNet50(weights='imagenet', include_top=True)
    
    # Load sample image
    logger.info("Preparing test image...")
    img_path = tf.keras.utils.get_file(
        'elephant.jpg',
        'https://storage.googleapis.com/download.tensorflow.org/example_images/592px-Red_squirrel_05.jpg'
    )
    
    from tensorflow.keras.preprocessing import image
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img) / 255.0
    
    # Initialize attribution methods
    attribution_methods = AdvancedAttributionMethods(model, config)
    evaluator = AttributionEvaluator()
    visualizer = AttributionVisualizer()
    
    # Get prediction info
    prediction = model.predict(np.expand_dims(img_array, 0), verbose=0)
    predicted_class = np.argmax(prediction[0])
    confidence = prediction[0, predicted_class]
    
    logger.info(f"Predicted class: {predicted_class} (confidence: {confidence:.3f})")
    
    # Compute various attribution methods
    logger.info("\\n=== Computing Attributions ===")
    
    attributions = {}
    
    # Standard Integrated Gradients
    logger.info("Computing Integrated Gradients...")
    attributions['Standard IG'] = attribution_methods.ig_core.integrated_gradients(
        img_array, predicted_class
    )
    
    # Smooth Integrated Gradients  
    logger.info("Computing Smooth IG...")
    attributions['Smooth IG'] = attribution_methods.smooth_integrated_gradients(
        img_array, predicted_class
    )
    
    # Expected Gradients
    logger.info("Computing Expected Gradients...")
    attributions['Expected Gradients'] = attribution_methods.expected_gradients(
        img_array, predicted_class, num_references=5
    )
    
    # Guided IG
    logger.info("Computing Guided IG...")
    attributions['Guided IG'] = attribution_methods.guided_integrated_gradients(
        img_array, predicted_class
    )
    
    # IG with blur baselines
    logger.info("Computing IG with blur baselines...")
    blur_attributions = attribution_methods.integrated_gradients_blur(
        img_array, predicted_class, [1.0, 2.0]
    )
    attributions['IG Blur σ=1.0'] = blur_attributions['blur_sigma_1.0']
    
    # Visualize results
    logger.info("\\n=== Generating Visualizations ===")
    
    # Individual attribution heatmaps
    for method_name, attribution in attributions.items():
        visualizer.plot_attribution_heatmap(img_array, attribution, method_name)
    
    # Attribution distributions
    visualizer.plot_attribution_distribution(attributions)
    
    # Evaluate faithfulness
    logger.info("\\n=== Evaluating Attribution Quality ===")
    
    faithfulness_scores = {}
    for method_name, attribution in attributions.items():
        logger.info(f"Evaluating {method_name}...")
        score = evaluator.faithfulness_correlation(model, img_array, attribution, 15)
        faithfulness_scores[method_name] = score
        
        # Also compute insertion AUC
        insertion_score = evaluator.insertion_auc(model, img_array, attribution, 15)
        logger.info(f"{method_name}: Faithfulness={score:.3f}, Insertion AUC={insertion_score:.3f}")
    
    # Plot faithfulness comparison
    visualizer.plot_faithfulness_comparison(faithfulness_scores)
    
    # Print summary
    logger.info("\\n=== Analysis Summary ===")
    logger.info(f"Image shape: {img_array.shape}")
    logger.info(f"Model: ResNet50 (ImageNet)")
    logger.info(f"Prediction: Class {predicted_class} (confidence: {confidence:.3f})")
    logger.info(f"Attribution methods evaluated: {len(attributions)}")
    logger.info(f"Best method (by faithfulness): {max(faithfulness_scores.items(), key=lambda x: x[1])[0]}")


if __name__ == "__main__":
    main()