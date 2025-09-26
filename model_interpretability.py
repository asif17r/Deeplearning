#!/usr/bin/env python3
"""
Advanced Neural Network Interpretability Suite
Implements gradient-based visualization techniques for model understanding
"""

import tensorflow as tf
from tensorflow.keras import Model, layers, applications
from tensorflow.keras.preprocessing import image
import numpy as np
import matplotlib.pyplot as plt
import cv2
from typing import Tuple, Dict, List, Optional, Union, Any
from dataclasses import dataclass
import logging
from pathlib import Path
import seaborn as sns
from scipy import ndimage

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


@dataclass
class VisualizationConfig:
    """Configuration for interpretability analysis"""
    image_size: Tuple[int, int] = (224, 224)
    target_layer_name: Optional[str] = None
    alpha: float = 0.4  # Overlay transparency
    colormap: str = 'jet'
    guided_backprop: bool = True
    occlusion_size: int = 15
    occlusion_stride: int = 5


class GradientProcessor:
    """Advanced gradient processing for interpretability"""
    
    @staticmethod
    def guided_relu(inputs):
        """Guided ReLU activation for guided backpropagation"""
        def grad_fn(dy):
            return tf.cast(dy > 0, tf.float32) * tf.cast(inputs > 0, tf.float32) * dy
        return tf.nn.relu(inputs), grad_fn
    
    @staticmethod
    def register_guided_gradient():
        """Register guided gradient operation"""
        @tf.custom_gradient
        def guided_relu_grad(x):
            return tf.nn.relu(x), lambda dy: tf.cast(dy > 0, tf.float32) * tf.cast(x > 0, tf.float32) * dy
        
        return guided_relu_grad
    
    @staticmethod
    def normalize_gradients(gradients: tf.Tensor) -> tf.Tensor:
        """Normalize gradients to [0, 1] range"""
        grad_min = tf.reduce_min(gradients)
        grad_max = tf.reduce_max(gradients)
        
        # Avoid division by zero
        grad_range = tf.maximum(grad_max - grad_min, 1e-8)
        normalized = (gradients - grad_min) / grad_range
        
        return normalized
    
    @staticmethod
    def smooth_gradients(gradients: tf.Tensor, sigma: float = 1.0) -> tf.Tensor:
        """Apply Gaussian smoothing to gradients"""
        # Convert to numpy for scipy operations
        grad_np = gradients.numpy()
        
        if len(grad_np.shape) == 4:  # Batch dimension
            smoothed = np.zeros_like(grad_np)
            for i in range(grad_np.shape[0]):
                for c in range(grad_np.shape[-1]):
                    smoothed[i, :, :, c] = ndimage.gaussian_filter(
                        grad_np[i, :, :, c], sigma=sigma
                    )
        else:  # Single image
            smoothed = np.zeros_like(grad_np)
            for c in range(grad_np.shape[-1]):
                smoothed[:, :, c] = ndimage.gaussian_filter(
                    grad_np[:, :, c], sigma=sigma
                )
        
        return tf.constant(smoothed, dtype=gradients.dtype)


class InterpretabilityMethods:
    """Collection of interpretability visualization techniques"""
    
    def __init__(self, model: Model, config: VisualizationConfig):
        self.model = model
        self.config = config
        self.gradient_processor = GradientProcessor()
        
        # Find target layer if not specified
        if config.target_layer_name is None:
            self.target_layer = self._find_last_conv_layer()
        else:
            self.target_layer = self.model.get_layer(config.target_layer_name)
    
    def _find_last_conv_layer(self) -> layers.Layer:
        """Find the last convolutional layer in the model"""
        for layer in reversed(self.model.layers):
            if isinstance(layer, (layers.Conv2D, layers.DepthwiseConv2D)):
                return layer
        raise ValueError("No convolutional layer found in model")
    
    def grad_cam(self, image_array: np.ndarray, class_index: Optional[int] = None) -> np.ndarray:
        """Generate Grad-CAM heatmap"""
        
        # Create gradient model
        grad_model = Model(
            inputs=self.model.input,
            outputs=[self.target_layer.output, self.model.output]
        )
        
        # Prepare input
        if len(image_array.shape) == 3:
            image_tensor = tf.expand_dims(image_array, 0)
        else:
            image_tensor = image_array
        
        # Forward pass with gradient tape
        with tf.GradientTape() as tape:
            conv_outputs, predictions = grad_model(image_tensor)
            
            if class_index is None:
                class_index = tf.argmax(predictions[0])
            
            loss = predictions[:, class_index]
        
        # Compute gradients
        grads = tape.gradient(loss, conv_outputs)
        
        # Global average pooling of gradients
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        
        # Weight feature maps by gradients
        conv_outputs = conv_outputs[0]
        heatmap = tf.reduce_sum(tf.multiply(pooled_grads, conv_outputs), axis=-1)
        
        # Apply ReLU to keep only positive influences
        heatmap = tf.maximum(heatmap, 0)
        
        # Normalize heatmap
        heatmap = heatmap / tf.reduce_max(heatmap)
        
        return heatmap.numpy()
    
    def grad_cam_plus_plus(self, image_array: np.ndarray, class_index: Optional[int] = None) -> np.ndarray:
        """Generate Grad-CAM++ heatmap (improved version)"""
        
        grad_model = Model(
            inputs=self.model.input,
            outputs=[self.target_layer.output, self.model.output]
        )
        
        if len(image_array.shape) == 3:
            image_tensor = tf.expand_dims(image_array, 0)
        else:
            image_tensor = image_array
        
        with tf.GradientTape() as tape1:
            with tf.GradientTape() as tape2:
                with tf.GradientTape() as tape3:
                    conv_outputs, predictions = grad_model(image_tensor)
                    
                    if class_index is None:
                        class_index = tf.argmax(predictions[0])
                    
                    loss = predictions[:, class_index]
                
                # First order gradients
                grads_1 = tape3.gradient(loss, conv_outputs)
            
            # Second order gradients
            grads_2 = tape2.gradient(grads_1, conv_outputs)
        
        # Third order gradients
        grads_3 = tape1.gradient(grads_2, conv_outputs)
        
        # Calculate alpha weights
        global_sum = tf.reduce_sum(conv_outputs, axis=(1, 2), keepdims=True)
        alpha_num = grads_2
        alpha_denom = 2.0 * grads_2 + global_sum * grads_3
        alpha_denom = tf.where(alpha_denom != 0.0, alpha_denom, tf.ones_like(alpha_denom))
        
        alphas = alpha_num / alpha_denom
        
        # Calculate weights
        weights = tf.reduce_sum(alphas * tf.nn.relu(grads_1), axis=(1, 2))
        
        # Generate heatmap
        conv_outputs = conv_outputs[0]
        cam = tf.reduce_sum(weights * conv_outputs, axis=-1)
        
        # Apply ReLU and normalize
        cam = tf.nn.relu(cam)
        cam = cam / tf.reduce_max(cam)
        
        return cam.numpy()
    
    def guided_backpropagation(self, image_array: np.ndarray, class_index: Optional[int] = None) -> np.ndarray:
        """Generate guided backpropagation visualization"""
        
        # Modify model with guided ReLU
        guided_model = self._create_guided_model()
        
        if len(image_array.shape) == 3:
            image_tensor = tf.expand_dims(image_array, 0)
        else:
            image_tensor = image_array
        
        with tf.GradientTape() as tape:
            tape.watch(image_tensor)
            predictions = guided_model(image_tensor)
            
            if class_index is None:
                class_index = tf.argmax(predictions[0])
            
            loss = predictions[:, class_index]
        
        # Compute gradients with respect to input
        grads = tape.gradient(loss, image_tensor)
        
        # Take absolute values and normalize
        grads = tf.abs(grads[0])
        grads = self.gradient_processor.normalize_gradients(grads)
        
        return grads.numpy()
    
    def _create_guided_model(self) -> Model:
        """Create model with guided ReLU activations"""
        # This is a simplified version - in practice, would need to rebuild model
        # with custom guided ReLU layers
        return self.model
    
    def guided_grad_cam(self, image_array: np.ndarray, class_index: Optional[int] = None) -> np.ndarray:
        """Combine Grad-CAM with guided backpropagation"""
        
        # Get Grad-CAM heatmap
        gradcam_heatmap = self.grad_cam(image_array, class_index)
        
        # Get guided backpropagation
        guided_grads = self.guided_backpropagation(image_array, class_index)
        
        # Resize heatmap to match input dimensions
        heatmap_resized = cv2.resize(
            gradcam_heatmap, 
            (guided_grads.shape[1], guided_grads.shape[0])
        )
        
        # Element-wise multiplication
        guided_gradcam = guided_grads * heatmap_resized[..., np.newaxis]
        
        return guided_gradcam
    
    def occlusion_sensitivity(self, image_array: np.ndarray, 
                            class_index: Optional[int] = None) -> np.ndarray:
        """Generate occlusion sensitivity map"""
        
        if class_index is None:
            baseline_pred = self.model.predict(np.expand_dims(image_array, 0), verbose=0)
            class_index = np.argmax(baseline_pred[0])
            baseline_score = baseline_pred[0, class_index]
        else:
            baseline_pred = self.model.predict(np.expand_dims(image_array, 0), verbose=0)
            baseline_score = baseline_pred[0, class_index]
        
        h, w = image_array.shape[:2]
        occlusion_map = np.zeros((h, w))
        
        # Slide occlusion window
        for y in range(0, h - self.config.occlusion_size, self.config.occlusion_stride):
            for x in range(0, w - self.config.occlusion_size, self.config.occlusion_stride):
                # Create occluded image
                occluded_image = image_array.copy()
                occluded_image[y:y+self.config.occlusion_size, 
                             x:x+self.config.occlusion_size] = 0.5  # Gray occlusion
                
                # Predict with occluded image
                occluded_pred = self.model.predict(np.expand_dims(occluded_image, 0), verbose=0)
                occluded_score = occluded_pred[0, class_index]
                
                # Store sensitivity (drop in confidence)
                sensitivity = baseline_score - occluded_score
                occlusion_map[y:y+self.config.occlusion_size, 
                            x:x+self.config.occlusion_size] = sensitivity
        
        return occlusion_map
    
    def lime_explanation(self, image_array: np.ndarray, num_samples: int = 1000) -> np.ndarray:
        """LIME-style local explanation"""
        
        from sklearn.linear_model import Ridge
        from skimage.segmentation import quickshift
        
        # Segment the image
        segments = quickshift(image_array, kernel_size=4, max_dist=200, ratio=0.2)
        num_segments = len(np.unique(segments))
        
        # Generate perturbed samples
        perturbations = np.random.randint(0, 2, size=(num_samples, num_segments))
        predictions = []
        
        for perturbation in perturbations:
            perturbed_image = image_array.copy()
            
            # Apply perturbation
            for i, include in enumerate(perturbation):
                if not include:
                    perturbed_image[segments == i] = 0.5  # Gray out segment
            
            # Get prediction
            pred = self.model.predict(np.expand_dims(perturbed_image, 0), verbose=0)
            predictions.append(pred[0])
        
        predictions = np.array(predictions)
        
        # Fit linear model for each class
        target_class = np.argmax(self.model.predict(np.expand_dims(image_array, 0), verbose=0)[0])
        
        # Use Ridge regression to find important segments
        ridge = Ridge(alpha=1.0)
        ridge.fit(perturbations, predictions[:, target_class])
        
        # Create explanation map
        explanation_map = np.zeros_like(image_array[:, :, 0])
        for i, weight in enumerate(ridge.coef_):
            explanation_map[segments == i] = weight
        
        return explanation_map


class VisualizationRenderer:
    """Renders interpretability visualizations"""
    
    @staticmethod
    def overlay_heatmap(image: np.ndarray, heatmap: np.ndarray, 
                       alpha: float = 0.4, colormap: str = 'jet') -> np.ndarray:
        """Overlay heatmap on original image"""
        
        # Resize heatmap to match image
        if heatmap.shape != image.shape[:2]:
            heatmap = cv2.resize(heatmap, (image.shape[1], image.shape[0]))
        
        # Apply colormap
        cmap = plt.get_cmap(colormap)
        heatmap_colored = cmap(heatmap)[..., :3]  # Remove alpha channel
        
        # Handle grayscale images
        if len(image.shape) == 3 and image.shape[2] == 3:
            image_normalized = image
        else:
            image_normalized = np.stack([image] * 3, axis=-1)
        
        # Overlay
        overlaid = alpha * heatmap_colored + (1 - alpha) * image_normalized
        
        return np.clip(overlaid, 0, 1)
    
    @staticmethod
    def create_comparison_plot(original_image: np.ndarray, visualizations: Dict[str, np.ndarray],
                             titles: List[str], class_name: str = "", confidence: float = 0.0):
        """Create comprehensive comparison plot"""
        
        n_methods = len(visualizations) + 1  # +1 for original
        fig, axes = plt.subplots(2, (n_methods + 1) // 2, figsize=(4 * ((n_methods + 1) // 2), 8))
        
        if n_methods <= 2:
            axes = axes.reshape(2, -1)
        
        # Original image
        axes[0, 0].imshow(original_image)
        title = f'Original\\n{class_name}' if class_name else 'Original'
        if confidence > 0:
            title += f'\\nConf: {confidence:.3f}'
        axes[0, 0].set_title(title, fontsize=12, fontweight='bold')
        axes[0, 0].axis('off')
        
        # Visualizations
        for idx, (method_name, viz) in enumerate(visualizations.items(), 1):
            row = idx // ((n_methods + 1) // 2)
            col = idx % ((n_methods + 1) // 2)
            
            if len(viz.shape) == 3 and viz.shape[2] == 3:
                axes[row, col].imshow(viz)
            else:
                axes[row, col].imshow(viz, cmap='gray')
            
            axes[row, col].set_title(method_name, fontsize=12, fontweight='bold')
            axes[row, col].axis('off')
        
        # Hide unused subplots
        for idx in range(n_methods, len(axes.flat)):
            axes.flat[idx].axis('off')
        
        plt.tight_layout()
        plt.show()
    
    @staticmethod
    def plot_class_activation_summary(heatmaps: Dict[str, np.ndarray], 
                                    method_names: List[str]):
        """Plot summary of class activation patterns"""
        
        fig, axes = plt.subplots(2, len(method_names), figsize=(4 * len(method_names), 8))
        
        if len(method_names) == 1:
            axes = axes.reshape(2, 1)
        
        for idx, method in enumerate(method_names):
            heatmap = heatmaps[method]
            
            # Original heatmap
            im1 = axes[0, idx].imshow(heatmap, cmap='hot')
            axes[0, idx].set_title(f'{method}\\nHeatmap', fontsize=12)
            axes[0, idx].axis('off')
            plt.colorbar(im1, ax=axes[0, idx], fraction=0.046, pad=0.04)
            
            # Histogram of activation values
            axes[1, idx].hist(heatmap.flatten(), bins=50, alpha=0.7, color='red', edgecolor='black')
            axes[1, idx].set_title(f'{method}\\nActivation Distribution')
            axes[1, idx].set_xlabel('Activation Value')
            axes[1, idx].set_ylabel('Frequency')
            axes[1, idx].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()


class ModelAnalyzer:
    """Comprehensive model interpretability analyzer"""
    
    def __init__(self, model: Model, config: VisualizationConfig = None):
        self.model = model
        self.config = config or VisualizationConfig()
        self.methods = InterpretabilityMethods(model, self.config)
        self.renderer = VisualizationRenderer()
    
    def analyze_prediction(self, image: np.ndarray, 
                          target_class: Optional[int] = None) -> Dict[str, Any]:
        """Comprehensive analysis of a single prediction"""
        
        logger.info("Analyzing model prediction...")
        
        # Get base prediction
        prediction = self.model.predict(np.expand_dims(image, 0), verbose=0)
        predicted_class = np.argmax(prediction[0])
        confidence = prediction[0, predicted_class]
        
        if target_class is None:
            target_class = predicted_class
        
        # Generate various visualizations
        results = {
            'prediction': prediction[0],
            'predicted_class': predicted_class,
            'confidence': confidence,
            'target_class': target_class,
            'visualizations': {}
        }
        
        try:
            # Grad-CAM
            gradcam = self.methods.grad_cam(image, target_class)
            gradcam_overlay = self.renderer.overlay_heatmap(image, gradcam, self.config.alpha)
            results['visualizations']['Grad-CAM'] = gradcam_overlay
            
            # Grad-CAM++
            gradcam_plus = self.methods.grad_cam_plus_plus(image, target_class)
            gradcam_plus_overlay = self.renderer.overlay_heatmap(image, gradcam_plus, self.config.alpha)
            results['visualizations']['Grad-CAM++'] = gradcam_plus_overlay
            
            # Guided Backpropagation
            guided_bp = self.methods.guided_backpropagation(image, target_class)
            results['visualizations']['Guided BackProp'] = guided_bp
            
            # Guided Grad-CAM
            guided_gradcam = self.methods.guided_grad_cam(image, target_class)
            results['visualizations']['Guided Grad-CAM'] = guided_gradcam
            
            # Occlusion Sensitivity
            occlusion = self.methods.occlusion_sensitivity(image, target_class)
            occlusion_overlay = self.renderer.overlay_heatmap(image, occlusion, self.config.alpha, 'coolwarm')
            results['visualizations']['Occlusion'] = occlusion_overlay
            
            logger.info("Analysis completed successfully")
            
        except Exception as e:
            logger.warning(f"Some visualization methods failed: {e}")
        
        return results
    
    def compare_methods(self, image: np.ndarray, class_name: str = ""):
        """Compare different interpretability methods"""
        
        analysis = self.analyze_prediction(image)
        
        # Create visualization
        self.renderer.create_comparison_plot(
            image,
            analysis['visualizations'],
            list(analysis['visualizations'].keys()),
            class_name,
            analysis['confidence']
        )
        
        # Plot activation summaries for heatmap methods
        heatmap_methods = ['Grad-CAM', 'Grad-CAM++', 'Occlusion']
        available_heatmaps = {}
        
        for method in heatmap_methods:
            if method in analysis['visualizations']:
                vis = analysis['visualizations'][method]
                # Extract heatmap component if it's an overlay
                if method == 'Occlusion':
                    available_heatmaps[method] = vis
                else:
                    # For overlaid visualizations, we'd need the raw heatmap
                    # This is a simplification
                    if len(vis.shape) == 3:
                        available_heatmaps[method] = np.mean(vis, axis=2)
                    else:
                        available_heatmaps[method] = vis
        
        if available_heatmaps:
            self.renderer.plot_class_activation_summary(
                available_heatmaps, 
                list(available_heatmaps.keys())
            )
        
        return analysis


def main():
    """Execute comprehensive interpretability analysis"""
    print("=== Advanced Neural Network Interpretability Suite ===\\n")
    
    # Configuration
    config = VisualizationConfig(
        image_size=(224, 224),
        alpha=0.4,
        colormap='jet',
        occlusion_size=20,
        occlusion_stride=10
    )
    
    # Load pre-trained model (ResNet50 as example)
    logger.info("Loading pre-trained model...")
    base_model = applications.ResNet50(weights='imagenet', include_top=True)
    
    # Create sample image (using a built-in test image)
    logger.info("Preparing test image...")
    
    # Load a sample image (elephant from TensorFlow datasets as example)
    img_path = tf.keras.utils.get_file(
        'elephant.jpg',
        'https://storage.googleapis.com/download.tensorflow.org/example_images/592px-Red_squirrel_05.jpg'
    )
    
    # Preprocess image
    img = image.load_img(img_path, target_size=config.image_size)
    img_array = image.img_to_array(img) / 255.0
    
    # Initialize analyzer
    analyzer = ModelAnalyzer(base_model, config)
    
    # Perform comprehensive analysis
    logger.info("\\n=== Performing Interpretability Analysis ===")
    
    # Get ImageNet class names (simplified)
    class_names = {
        335: 'Red Squirrel',
        # Add more as needed
    }
    
    results = analyzer.analyze_prediction(img_array)
    predicted_class = results['predicted_class']
    class_name = class_names.get(predicted_class, f'Class {predicted_class}')
    
    logger.info(f"Predicted: {class_name} (confidence: {results['confidence']:.3f})")
    
    # Compare methods
    analyzer.compare_methods(img_array, class_name)
    
    # Print analysis summary
    logger.info("\\n=== Analysis Summary ===")
    logger.info(f"Model: ResNet50 (ImageNet)")
    logger.info(f"Image shape: {img_array.shape}")
    logger.info(f"Prediction: {class_name}")
    logger.info(f"Confidence: {results['confidence']:.4f}")
    logger.info(f"Methods applied: {len(results['visualizations'])}")


if __name__ == "__main__":
    main()