#!/usr/bin/env python3
"""
Advanced Adversarial Attack Suite
Implements various adversarial attack methods for neural network robustness testing
"""

import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple, List, Optional, Union, Callable, Any, Dict
from dataclasses import dataclass
import logging
from scipy.optimize import minimize
import cv2
from pathlib import Path
import seaborn as sns
from sklearn.metrics import accuracy_score

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


@dataclass
class AttackConfig:
    """Configuration for adversarial attacks"""
    epsilon: float = 0.03  # Maximum perturbation magnitude
    alpha: float = 0.01  # Step size for iterative attacks
    iterations: int = 10  # Number of iterations for iterative attacks
    targeted: bool = False  # Targeted vs untargeted attack
    clip_min: float = 0.0  # Minimum pixel value
    clip_max: float = 1.0  # Maximum pixel value
    random_start: bool = True  # Random initialization for iterative attacks


class AdvancedLossFunctions:
    """Advanced loss functions for adversarial attacks"""
    
    @staticmethod
    def cross_entropy_loss(predictions: tf.Tensor, labels: tf.Tensor, 
                          targeted: bool = False) -> tf.Tensor:
        """Cross-entropy loss for adversarial attacks"""
        loss = tf.nn.sparse_softmax_cross_entropy_with_logits(
            labels=labels, logits=predictions
        )
        
        # For targeted attacks, minimize loss; for untargeted, maximize loss
        return -loss if targeted else loss
    
    @staticmethod
    def carlini_wagner_loss(predictions: tf.Tensor, target_class: int,
                           confidence: float = 0.0) -> tf.Tensor:
        """Carlini & Wagner loss function"""
        target_logit = predictions[:, target_class]
        
        # Get maximum logit from other classes
        other_logits = tf.concat([
            predictions[:, :target_class],
            predictions[:, target_class + 1:]
        ], axis=1)
        max_other_logit = tf.reduce_max(other_logits, axis=1)
        
        # C&W loss: max(max_other - target + confidence, 0)
        loss = tf.maximum(max_other_logit - target_logit + confidence, 0)
        
        return loss
    
    @staticmethod
    def margin_loss(predictions: tf.Tensor, true_class: int, 
                   target_class: Optional[int] = None,
                   margin: float = 1.0) -> tf.Tensor:
        """Margin-based loss for attacks"""
        true_logit = predictions[:, true_class]
        
        if target_class is not None:
            # Targeted: minimize margin between target and true class
            target_logit = predictions[:, target_class]
            loss = tf.maximum(true_logit - target_logit + margin, 0)
        else:
            # Untargeted: maximize margin between true and max other class
            other_logits = tf.concat([
                predictions[:, :true_class],
                predictions[:, true_class + 1:]
            ], axis=1)
            max_other_logit = tf.reduce_max(other_logits, axis=1)
            loss = tf.maximum(margin - (true_logit - max_other_logit), 0)
        
        return loss


class AdversarialAttacks:
    """Collection of adversarial attack methods"""
    
    def __init__(self, model: tf.keras.Model, config: AttackConfig):
        self.model = model
        self.config = config
        self.loss_functions = AdvancedLossFunctions()
    
    def fgsm_attack(self, images: np.ndarray, labels: np.ndarray) -> np.ndarray:
        """Fast Gradient Sign Method (FGSM) attack"""
        
        images_tensor = tf.convert_to_tensor(images, dtype=tf.float32)
        labels_tensor = tf.convert_to_tensor(labels, dtype=tf.int32)
        
        with tf.GradientTape() as tape:
            tape.watch(images_tensor)
            predictions = self.model(images_tensor)
            loss = self.loss_functions.cross_entropy_loss(
                predictions, labels_tensor, self.config.targeted
            )
        
        # Compute gradients
        gradients = tape.gradient(loss, images_tensor)
        
        # Apply FGSM perturbation
        perturbation = self.config.epsilon * tf.sign(gradients)
        adversarial_images = images_tensor + perturbation
        
        # Clip to valid range
        adversarial_images = tf.clip_by_value(
            adversarial_images, self.config.clip_min, self.config.clip_max
        )
        
        return adversarial_images.numpy()
    
    def ifgsm_attack(self, images: np.ndarray, labels: np.ndarray) -> np.ndarray:
        """Iterative Fast Gradient Sign Method (I-FGSM) attack"""
        
        images_tensor = tf.convert_to_tensor(images, dtype=tf.float32)
        labels_tensor = tf.convert_to_tensor(labels, dtype=tf.int32)
        
        # Initialize adversarial images
        if self.config.random_start:
            # Random initialization within epsilon ball
            noise = tf.random.uniform(
                tf.shape(images_tensor), 
                -self.config.epsilon, 
                self.config.epsilon
            )
            adversarial_images = images_tensor + noise
            adversarial_images = tf.clip_by_value(
                adversarial_images, self.config.clip_min, self.config.clip_max
            )
        else:
            adversarial_images = tf.identity(images_tensor)
        
        # Iterative updates
        for _ in range(self.config.iterations):
            with tf.GradientTape() as tape:
                tape.watch(adversarial_images)
                predictions = self.model(adversarial_images)
                loss = self.loss_functions.cross_entropy_loss(
                    predictions, labels_tensor, self.config.targeted
                )
            
            # Compute gradients
            gradients = tape.gradient(loss, adversarial_images)
            
            # Update adversarial images
            perturbation = self.config.alpha * tf.sign(gradients)
            adversarial_images = adversarial_images + perturbation
            
            # Project back to epsilon ball around original images
            perturbation_total = adversarial_images - images_tensor
            perturbation_total = tf.clip_by_value(
                perturbation_total, -self.config.epsilon, self.config.epsilon
            )
            adversarial_images = images_tensor + perturbation_total
            
            # Clip to valid pixel range
            adversarial_images = tf.clip_by_value(
                adversarial_images, self.config.clip_min, self.config.clip_max
            )
        
        return adversarial_images.numpy()
    
    def pgd_attack(self, images: np.ndarray, labels: np.ndarray) -> np.ndarray:
        """Projected Gradient Descent (PGD) attack"""
        
        # PGD is essentially I-FGSM with random start and L-infinity projection
        original_config = self.config.random_start
        self.config.random_start = True
        
        adversarial_images = self.ifgsm_attack(images, labels)
        
        # Restore original config
        self.config.random_start = original_config
        
        return adversarial_images
    
    def mim_attack(self, images: np.ndarray, labels: np.ndarray, 
                   momentum: float = 1.0) -> np.ndarray:
        """Momentum Iterative Method (MIM) attack"""
        
        images_tensor = tf.convert_to_tensor(images, dtype=tf.float32)
        labels_tensor = tf.convert_to_tensor(labels, dtype=tf.int32)
        
        # Initialize
        adversarial_images = tf.identity(images_tensor)
        accumulated_gradient = tf.zeros_like(images_tensor)
        
        # Iterative updates with momentum
        for _ in range(self.config.iterations):
            with tf.GradientTape() as tape:
                tape.watch(adversarial_images)
                predictions = self.model(adversarial_images)
                loss = self.loss_functions.cross_entropy_loss(
                    predictions, labels_tensor, self.config.targeted
                )
            
            # Compute gradients
            gradients = tape.gradient(loss, adversarial_images)
            
            # Update accumulated gradient with momentum
            accumulated_gradient = momentum * accumulated_gradient + gradients / tf.norm(gradients, ord=1)
            
            # Update adversarial images
            perturbation = self.config.alpha * tf.sign(accumulated_gradient)
            adversarial_images = adversarial_images + perturbation
            
            # Project back to epsilon ball
            perturbation_total = adversarial_images - images_tensor
            perturbation_total = tf.clip_by_value(
                perturbation_total, -self.config.epsilon, self.config.epsilon
            )
            adversarial_images = images_tensor + perturbation_total
            
            # Clip to valid range
            adversarial_images = tf.clip_by_value(
                adversarial_images, self.config.clip_min, self.config.max
            )
        
        return adversarial_images.numpy()
    
    def carlini_wagner_attack(self, images: np.ndarray, labels: np.ndarray,
                             c_constant: float = 1.0, 
                             learning_rate: float = 0.01) -> np.ndarray:
        """Carlini & Wagner (C&W) L2 attack"""
        
        images_tensor = tf.convert_to_tensor(images, dtype=tf.float32)
        labels_tensor = tf.convert_to_tensor(labels, dtype=tf.int32)
        
        # Initialize perturbation variables
        w = tf.Variable(tf.zeros_like(images_tensor), trainable=True)
        optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
        
        for _ in range(self.config.iterations * 10):  # C&W typically needs more iterations
            with tf.GradientTape() as tape:
                # Transform w to valid image space using tanh
                adversarial_images = (tf.tanh(w + tf.atanh(images_tensor * 2 - 1)) + 1) / 2
                
                predictions = self.model(adversarial_images)
                
                # C&W loss components
                perturbation_loss = tf.reduce_sum(tf.square(adversarial_images - images_tensor))
                
                if self.config.targeted:
                    target_labels = tf.ones_like(labels_tensor) * self.config.target_class
                    adversarial_loss = self.loss_functions.carlini_wagner_loss(
                        predictions, self.config.target_class
                    )
                else:
                    adversarial_loss = -self.loss_functions.carlini_wagner_loss(
                        predictions, labels_tensor[0].numpy()
                    )
                
                # Total loss
                total_loss = perturbation_loss + c_constant * tf.reduce_sum(adversarial_loss)
            
            # Update perturbation
            gradients = tape.gradient(total_loss, w)
            optimizer.apply_gradients([(gradients, w)])
        
        # Generate final adversarial examples
        final_adversarial = (tf.tanh(w + tf.atanh(images_tensor * 2 - 1)) + 1) / 2
        
        return final_adversarial.numpy()
    
    def deepfool_attack(self, images: np.ndarray, 
                       max_iterations: int = 50) -> np.ndarray:
        """DeepFool attack implementation"""
        
        adversarial_images = []
        
        for img in images:
            img_tensor = tf.expand_dims(tf.convert_to_tensor(img, dtype=tf.float32), 0)
            adversarial_img = tf.identity(img_tensor)
            
            for iteration in range(max_iterations):
                with tf.GradientTape() as tape:
                    tape.watch(adversarial_img)
                    predictions = self.model(adversarial_img)
                    predicted_class = tf.argmax(predictions[0])
                    predicted_score = predictions[0, predicted_class]
                
                # Compute gradient
                gradient = tape.gradient(predicted_score, adversarial_img)
                
                # Find minimal perturbation to change classification
                min_perturbation = float('inf')
                best_perturbation = None
                
                for k in range(predictions.shape[1]):
                    if k == predicted_class:
                        continue
                    
                    with tf.GradientTape() as tape2:
                        tape2.watch(adversarial_img)
                        predictions2 = self.model(adversarial_img)
                        score_diff = predictions2[0, k] - predictions2[0, predicted_class]
                    
                    grad_diff = tape2.gradient(score_diff, adversarial_img)
                    
                    # Compute perturbation
                    w_k = grad_diff[0]
                    f_k = score_diff
                    
                    perturbation_size = tf.abs(f_k) / tf.norm(w_k)
                    
                    if perturbation_size < min_perturbation:
                        min_perturbation = perturbation_size
                        best_perturbation = (f_k / tf.norm(w_k)**2) * w_k
                
                # Apply perturbation
                if best_perturbation is not None:
                    adversarial_img = adversarial_img + tf.expand_dims(best_perturbation, 0)
                    adversarial_img = tf.clip_by_value(
                        adversarial_img, self.config.clip_min, self.config.clip_max
                    )
                
                # Check if classification changed
                new_predictions = self.model(adversarial_img)
                if tf.argmax(new_predictions[0]) != predicted_class:
                    break
            
            adversarial_images.append(adversarial_img[0].numpy())
        
        return np.array(adversarial_images)


class DefenseEvaluator:
    """Evaluate model robustness against adversarial attacks"""
    
    def __init__(self, model: tf.keras.Model):
        self.model = model
    
    def evaluate_robustness(self, clean_images: np.ndarray, 
                          adversarial_images: np.ndarray,
                          true_labels: np.ndarray) -> Dict[str, float]:
        """Evaluate model robustness metrics"""
        
        # Clean accuracy
        clean_predictions = self.model.predict(clean_images, verbose=0)
        clean_pred_labels = np.argmax(clean_predictions, axis=1)
        clean_accuracy = accuracy_score(true_labels, clean_pred_labels)
        
        # Adversarial accuracy
        adv_predictions = self.model.predict(adversarial_images, verbose=0)
        adv_pred_labels = np.argmax(adv_predictions, axis=1)
        adv_accuracy = accuracy_score(true_labels, adv_pred_labels)
        
        # Attack success rate
        attack_success_rate = 1.0 - adv_accuracy
        
        # Average confidence on clean vs adversarial
        clean_confidence = np.mean(np.max(clean_predictions, axis=1))
        adv_confidence = np.mean(np.max(adv_predictions, axis=1))
        
        # Perturbation statistics
        perturbations = adversarial_images - clean_images
        l2_perturbation = np.mean(np.linalg.norm(perturbations.reshape(len(perturbations), -1), axis=1))
        linf_perturbation = np.mean(np.max(np.abs(perturbations), axis=(1, 2, 3)))
        
        return {
            'clean_accuracy': clean_accuracy,
            'adversarial_accuracy': adv_accuracy,
            'attack_success_rate': attack_success_rate,
            'clean_confidence': clean_confidence,
            'adversarial_confidence': adv_confidence,
            'avg_l2_perturbation': l2_perturbation,
            'avg_linf_perturbation': linf_perturbation
        }
    
    def compute_adversarial_distance(self, clean_images: np.ndarray,
                                   adversarial_images: np.ndarray) -> Dict[str, np.ndarray]:
        """Compute various distance metrics"""
        
        perturbations = adversarial_images - clean_images
        
        # L0 norm (number of changed pixels)
        l0_norms = np.sum(perturbations != 0, axis=(1, 2, 3))
        
        # L1 norm
        l1_norms = np.sum(np.abs(perturbations), axis=(1, 2, 3))
        
        # L2 norm
        l2_norms = np.linalg.norm(perturbations.reshape(len(perturbations), -1), axis=1)
        
        # L-infinity norm
        linf_norms = np.max(np.abs(perturbations), axis=(1, 2, 3))
        
        # SSIM-based perceptual distance
        try:
            from skimage.metrics import structural_similarity as ssim
            ssim_distances = []
            for clean, adv in zip(clean_images, adversarial_images):
                if len(clean.shape) == 3:
                    ssim_val = ssim(clean, adv, multichannel=True)
                else:
                    ssim_val = ssim(clean, adv)
                ssim_distances.append(1 - ssim_val)  # Convert to distance
            ssim_distances = np.array(ssim_distances)
        except ImportError:
            ssim_distances = np.zeros(len(clean_images))
        
        return {
            'l0': l0_norms,
            'l1': l1_norms,
            'l2': l2_norms,
            'linf': linf_norms,
            'ssim_distance': ssim_distances
        }


class AttackVisualizer:
    """Visualize adversarial attacks and their effects"""
    
    @staticmethod
    def plot_adversarial_examples(clean_images: np.ndarray,
                                adversarial_images: np.ndarray,
                                clean_predictions: np.ndarray,
                                adv_predictions: np.ndarray,
                                num_examples: int = 5):
        """Plot adversarial examples with predictions"""
        
        fig, axes = plt.subplots(3, num_examples, figsize=(3 * num_examples, 9))
        
        for i in range(num_examples):
            # Clean image
            axes[0, i].imshow(clean_images[i])
            clean_pred = np.argmax(clean_predictions[i])
            clean_conf = clean_predictions[i, clean_pred]
            axes[0, i].set_title(f'Clean\\nPred: {clean_pred}\\nConf: {clean_conf:.3f}', 
                               fontsize=10)
            axes[0, i].axis('off')
            
            # Adversarial image
            axes[1, i].imshow(adversarial_images[i])
            adv_pred = np.argmax(adv_predictions[i])
            adv_conf = adv_predictions[i, adv_pred]
            axes[1, i].set_title(f'Adversarial\\nPred: {adv_pred}\\nConf: {adv_conf:.3f}', 
                               fontsize=10)
            axes[1, i].axis('off')
            
            # Perturbation (amplified for visibility)
            perturbation = adversarial_images[i] - clean_images[i]
            perturbation_vis = np.abs(perturbation) * 10  # Amplify
            perturbation_vis = np.clip(perturbation_vis, 0, 1)
            
            axes[2, i].imshow(perturbation_vis)
            l2_norm = np.linalg.norm(perturbation)
            linf_norm = np.max(np.abs(perturbation))
            axes[2, i].set_title(f'Perturbation (10x)\\nL2: {l2_norm:.4f}\\nL∞: {linf_norm:.4f}', 
                               fontsize=10)
            axes[2, i].axis('off')
        
        plt.tight_layout()
        plt.show()
    
    @staticmethod
    def plot_attack_comparison(metrics: Dict[str, Dict[str, float]]):
        """Compare different attack methods"""
        
        attack_names = list(metrics.keys())
        metric_names = ['attack_success_rate', 'avg_l2_perturbation', 'avg_linf_perturbation']
        metric_labels = ['Success Rate', 'Avg L2 Perturbation', 'Avg L∞ Perturbation']
        
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        colors = plt.cm.Set1(np.linspace(0, 1, len(attack_names)))
        
        for i, (metric, label) in enumerate(zip(metric_names, metric_labels)):
            values = [metrics[attack][metric] for attack in attack_names]
            bars = axes[i].bar(attack_names, values, color=colors)
            
            axes[i].set_title(label, fontsize=14, fontweight='bold')
            axes[i].tick_params(axis='x', rotation=45)
            
            # Add value labels on bars
            for bar, value in zip(bars, values):
                axes[i].text(bar.get_x() + bar.get_width()/2, 
                           bar.get_height() + max(values) * 0.01,
                           f'{value:.3f}', ha='center', va='bottom')
        
        axes[0].set_ylabel('Success Rate')
        axes[0].set_ylim(0, 1)
        
        axes[1].set_ylabel('L2 Distance')
        axes[2].set_ylabel('L∞ Distance')
        
        plt.tight_layout()
        plt.show()
    
    @staticmethod
    def plot_perturbation_distributions(distances: Dict[str, Dict[str, np.ndarray]]):
        """Plot perturbation distance distributions"""
        
        attack_names = list(distances.keys())
        distance_types = ['l2', 'linf']
        
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        colors = plt.cm.Set1(np.linspace(0, 1, len(attack_names)))
        
        for i, dist_type in enumerate(distance_types):
            for j, attack in enumerate(attack_names):
                values = distances[attack][dist_type]
                axes[i].hist(values, bins=30, alpha=0.7, label=attack, 
                           color=colors[j], density=True)
            
            axes[i].set_title(f'{dist_type.upper()} Perturbation Distribution', 
                             fontsize=14, fontweight='bold')
            axes[i].set_xlabel(f'{dist_type.upper()} Distance')
            axes[i].set_ylabel('Density')
            axes[i].legend()
            axes[i].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()


def main():
    """Execute comprehensive adversarial attack analysis"""
    print("=== Advanced Adversarial Attack Suite ===\\n")
    
    # Configuration
    config = AttackConfig(
        epsilon=0.03,
        alpha=0.01,
        iterations=10,
        targeted=False,
        clip_min=0.0,
        clip_max=1.0,
        random_start=True
    )
    
    # Load model and data
    logger.info("Loading model and dataset...")
    model = tf.keras.applications.ResNet50(weights='imagenet', include_top=True)
    
    # Load sample images
    (x_test, y_test), _ = tf.keras.datasets.cifar10.load_data()
    x_test = x_test[:100].astype(np.float32) / 255.0  # Use subset for demo
    y_test = y_test[:100].flatten()
    
    # Resize CIFAR-10 images to ImageNet size
    x_test_resized = np.array([cv2.resize(img, (224, 224)) for img in x_test])
    
    # Initialize attack methods
    attacker = AdversarialAttacks(model, config)
    evaluator = DefenseEvaluator(model)
    visualizer = AttackVisualizer()
    
    # Test different attack methods
    logger.info("\\n=== Running Adversarial Attacks ===")
    
    attack_methods = {
        'FGSM': attacker.fgsm_attack,
        'I-FGSM': attacker.ifgsm_attack,
        'PGD': attacker.pgd_attack,
    }
    
    results = {}
    adversarial_examples = {}
    
    for attack_name, attack_func in attack_methods.items():
        logger.info(f"Running {attack_name} attack...")
        
        # Generate adversarial examples
        adv_images = attack_func(x_test_resized, y_test)
        adversarial_examples[attack_name] = adv_images
        
        # Evaluate attack
        metrics = evaluator.evaluate_robustness(x_test_resized, adv_images, y_test)
        results[attack_name] = metrics
        
        logger.info(f"{attack_name} - Success Rate: {metrics['attack_success_rate']:.3f}, "
                   f"L2 Perturbation: {metrics['avg_l2_perturbation']:.4f}")
    
    # Visualizations
    logger.info("\\n=== Generating Visualizations ===")
    
    # Show adversarial examples
    for attack_name, adv_images in adversarial_examples.items():
        clean_preds = model.predict(x_test_resized[:5], verbose=0)
        adv_preds = model.predict(adv_images[:5], verbose=0)
        
        print(f"\\n{attack_name} Examples:")
        visualizer.plot_adversarial_examples(
            x_test_resized[:5], adv_images[:5],
            clean_preds, adv_preds, 5
        )
    
    # Attack method comparison
    visualizer.plot_attack_comparison(results)
    
    # Distance distributions
    distances = {}
    for attack_name, adv_images in adversarial_examples.items():
        distances[attack_name] = evaluator.compute_adversarial_distance(
            x_test_resized, adv_images
        )
    
    visualizer.plot_perturbation_distributions(distances)
    
    # Print comprehensive results
    logger.info("\\n=== Attack Analysis Summary ===")
    logger.info(f"Dataset: CIFAR-10 (resized to ImageNet)")
    logger.info(f"Model: ResNet50 (ImageNet weights)")  
    logger.info(f"Test samples: {len(x_test_resized)}")
    logger.info(f"Attack epsilon: {config.epsilon}")
    
    logger.info("\\n=== Attack Performance ===")
    for attack_name, metrics in results.items():
        logger.info(f"\\n{attack_name}:")
        logger.info(f"  Success Rate: {metrics['attack_success_rate']:.4f}")
        logger.info(f"  Clean Accuracy: {metrics['clean_accuracy']:.4f}")
        logger.info(f"  Adversarial Accuracy: {metrics['adversarial_accuracy']:.4f}")
        logger.info(f"  Avg L2 Perturbation: {metrics['avg_l2_perturbation']:.6f}")
        logger.info(f"  Avg L∞ Perturbation: {metrics['avg_linf_perturbation']:.6f}")


if __name__ == "__main__":
    main()