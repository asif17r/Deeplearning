#!/usr/bin/env python3
"""
Advanced YOLO Object Detection Framework
Implements YOLO-style object detection with modern enhancements
"""

import tensorflow as tf
from tensorflow.keras import layers, Model, optimizers, losses, callbacks
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from typing import Tuple, List, Optional, Union, Dict, Any
from dataclasses import dataclass
import logging
import cv2
from pathlib import Path
import json
import random
from sklearn.metrics import average_precision_score

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


@dataclass
class YOLOConfig:
    """Configuration for YOLO model"""
    input_size: int = 416
    grid_size: int = 13
    num_boxes: int = 2
    num_classes: int = 20  # PASCAL VOC
    confidence_threshold: float = 0.5
    nms_threshold: float = 0.4
    coord_scale: float = 5.0
    noobj_scale: float = 0.5
    learning_rate: float = 1e-4
    batch_size: int = 16
    epochs: int = 100


class AnchorGenerator:
    """Generate and manage anchor boxes for YOLO"""
    
    @staticmethod
    def generate_anchors(num_anchors: int, 
                        input_size: int = 416,
                        grid_size: int = 13) -> np.ndarray:
        """Generate anchor boxes using k-means clustering (simplified)"""
        
        # Predefined anchors for YOLO v2/v3 style (scaled to grid)
        anchors_416 = np.array([
            [10, 13], [16, 30], [33, 23],
            [30, 61], [62, 45], [59, 119],
            [116, 90], [156, 198], [373, 326]
        ])
        
        # Scale anchors to grid size
        scale_factor = grid_size / input_size
        scaled_anchors = anchors_416 * scale_factor
        
        # Return requested number of anchors
        return scaled_anchors[:num_anchors]
    
    @staticmethod
    def anchor_boxes_to_corners(anchors: np.ndarray, 
                              grid_x: np.ndarray, 
                              grid_y: np.ndarray) -> np.ndarray:
        """Convert anchor boxes to corner coordinates"""
        
        # anchors: [num_anchors, 2] (w, h)
        # grid_x, grid_y: [grid_size, grid_size]
        
        # Center coordinates at each grid cell
        centers_x = grid_x + 0.5  # Grid cell centers
        centers_y = grid_y + 0.5
        
        # Expand dimensions for broadcasting
        centers_x = centers_x[..., np.newaxis]  # [grid_size, grid_size, 1]
        centers_y = centers_y[..., np.newaxis]
        
        # Anchor dimensions
        anchor_w = anchors[:, 0]  # [num_anchors]
        anchor_h = anchors[:, 1]
        
        # Calculate corners
        x1 = centers_x - anchor_w / 2  # [grid_size, grid_size, num_anchors]
        y1 = centers_y - anchor_h / 2
        x2 = centers_x + anchor_w / 2
        y2 = centers_y + anchor_h / 2
        
        # Stack to get corner format
        corners = np.stack([x1, y1, x2, y2], axis=-1)
        
        return corners


class YOLOArchitecture:
    """YOLO network architecture with modern improvements"""
    
    @staticmethod
    def conv_block(x, filters: int, kernel_size: int, 
                  strides: int = 1, activation: str = 'leaky_relu',
                  batch_norm: bool = True, name: str = ""):
        """Convolutional block with batch normalization"""
        
        x = layers.Conv2D(
            filters, kernel_size, strides=strides, 
            padding='same', use_bias=not batch_norm,
            name=f'{name}_conv' if name else None
        )(x)
        
        if batch_norm:
            x = layers.BatchNormalization(name=f'{name}_bn' if name else None)(x)
        
        if activation == 'leaky_relu':
            x = layers.LeakyReLU(alpha=0.1, name=f'{name}_leaky' if name else None)(x)
        elif activation == 'relu':
            x = layers.ReLU(name=f'{name}_relu' if name else None)(x)
        elif activation is not None:
            x = layers.Activation(activation, name=f'{name}_act' if name else None)(x)
        
        return x
    
    @staticmethod
    def residual_block(x, filters: int, name: str = ""):
        """Residual block for improved gradient flow"""
        
        shortcut = x
        
        # First conv layer (1x1)
        x = YOLOArchitecture.conv_block(x, filters // 2, 1, name=f'{name}_1')
        
        # Second conv layer (3x3)
        x = YOLOArchitecture.conv_block(x, filters, 3, name=f'{name}_2')
        
        # Skip connection
        if shortcut.shape[-1] != filters:
            shortcut = layers.Conv2D(filters, 1, padding='same')(shortcut)
        
        x = layers.Add(name=f'{name}_add' if name else None)([x, shortcut])
        
        return x
    
    @classmethod
    def build_darknet_backbone(cls, input_shape: Tuple[int, int, int]) -> Model:
        """Build Darknet-style backbone network"""
        
        inputs = layers.Input(shape=input_shape)
        
        # Initial layers
        x = cls.conv_block(inputs, 32, 3, name='conv1')
        x = layers.MaxPooling2D(2, strides=2)(x)
        
        x = cls.conv_block(x, 64, 3, name='conv2')
        x = layers.MaxPooling2D(2, strides=2)(x)
        
        # Residual blocks
        x = cls.conv_block(x, 128, 3, name='conv3')
        for i in range(2):
            x = cls.residual_block(x, 128, name=f'res3_{i}')
        x = layers.MaxPooling2D(2, strides=2)(x)
        
        x = cls.conv_block(x, 256, 3, name='conv4')
        for i in range(4):
            x = cls.residual_block(x, 256, name=f'res4_{i}')
        x = layers.MaxPooling2D(2, strides=2)(x)
        
        x = cls.conv_block(x, 512, 3, name='conv5')
        for i in range(4):
            x = cls.residual_block(x, 512, name=f'res5_{i}')
        x = layers.MaxPooling2D(2, strides=2)(x)
        
        x = cls.conv_block(x, 1024, 3, name='conv6')
        for i in range(2):
            x = cls.residual_block(x, 1024, name=f'res6_{i}')
        
        model = Model(inputs, x, name='DarknetBackbone')
        return model
    
    @classmethod  
    def build_detection_head(cls, features, config: YOLOConfig) -> layers.Layer:
        """Build detection head for YOLO"""
        
        # Detection layers
        x = cls.conv_block(features, 1024, 3, name='det_conv1')
        x = layers.Dropout(0.5)(x)
        
        x = cls.conv_block(x, 1024, 3, name='det_conv2')
        
        # Final prediction layer
        # Output: [batch, grid_size, grid_size, num_boxes * (5 + num_classes)]
        num_outputs = config.num_boxes * (5 + config.num_classes)
        predictions = layers.Conv2D(
            num_outputs, 1, 
            activation='linear',
            name='predictions'
        )(x)
        
        return predictions
    
    @classmethod
    def build_yolo_model(cls, config: YOLOConfig) -> Model:
        """Build complete YOLO model"""
        
        input_shape = (config.input_size, config.input_size, 3)
        
        # Backbone
        backbone = cls.build_darknet_backbone(input_shape)
        
        # Detection head
        predictions = cls.build_detection_head(backbone.output, config)
        
        # Reshape predictions to proper format
        # [batch, grid_size, grid_size, num_boxes, 5 + num_classes]
        reshaped_predictions = layers.Reshape(
            (config.grid_size, config.grid_size, config.num_boxes, 5 + config.num_classes),
            name='reshape_predictions'
        )(predictions)
        
        model = Model(inputs=backbone.input, outputs=reshaped_predictions, name='YOLOModel')
        
        return model


class YOLOLoss:
    """Advanced YOLO loss function with multiple components"""
    
    def __init__(self, config: YOLOConfig):
        self.config = config
        self.anchors = AnchorGenerator.generate_anchors(config.num_boxes)
    
    def iou_score(self, boxes1: tf.Tensor, boxes2: tf.Tensor) -> tf.Tensor:
        """Calculate Intersection over Union (IoU) between boxes"""
        
        # boxes format: [..., 4] where 4 = [x1, y1, x2, y2]
        
        # Calculate intersection area
        x1 = tf.maximum(boxes1[..., 0], boxes2[..., 0])
        y1 = tf.maximum(boxes1[..., 1], boxes2[..., 1])
        x2 = tf.minimum(boxes1[..., 2], boxes2[..., 2])
        y2 = tf.minimum(boxes1[..., 3], boxes2[..., 3])
        
        intersection_area = tf.maximum(0.0, x2 - x1) * tf.maximum(0.0, y2 - y1)
        
        # Calculate areas
        area1 = (boxes1[..., 2] - boxes1[..., 0]) * (boxes1[..., 3] - boxes1[..., 1])
        area2 = (boxes2[..., 2] - boxes2[..., 0]) * (boxes2[..., 3] - boxes2[..., 1])
        
        # Union area
        union_area = area1 + area2 - intersection_area
        
        # IoU
        iou = intersection_area / (union_area + 1e-7)
        
        return iou
    
    def yolo_loss(self, y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
        """Calculate YOLO loss with coordinate, confidence, and classification components"""
        
        # y_true shape: [batch, grid_size, grid_size, num_boxes, 5 + num_classes]
        # y_pred shape: [batch, grid_size, grid_size, num_boxes, 5 + num_classes]
        # Format: [x, y, w, h, confidence, class_probs...]
        
        # Extract components
        true_xy = y_true[..., 0:2]  # Center coordinates
        true_wh = y_true[..., 2:4]  # Width and height
        true_confidence = y_true[..., 4:5]  # Objectness score
        true_class_probs = y_true[..., 5:]  # Class probabilities
        
        pred_xy = tf.sigmoid(y_pred[..., 0:2])  # Sigmoid for coordinates
        pred_wh = tf.exp(y_pred[..., 2:4])  # Exponential for dimensions
        pred_confidence = tf.sigmoid(y_pred[..., 4:5])  # Sigmoid for confidence
        pred_class_logits = y_pred[..., 5:]  # Raw logits for classes
        
        # Mask for cells containing objects
        object_mask = true_confidence
        no_object_mask = 1.0 - object_mask
        
        # Coordinate loss (only for cells with objects)
        coord_loss = tf.reduce_sum(
            object_mask * tf.square(true_xy - pred_xy)
        ) + tf.reduce_sum(
            object_mask * tf.square(tf.sqrt(true_wh + 1e-7) - tf.sqrt(pred_wh + 1e-7))
        )
        
        # Confidence loss
        confidence_loss = tf.reduce_sum(
            object_mask * tf.square(true_confidence - pred_confidence)
        ) + self.config.noobj_scale * tf.reduce_sum(
            no_object_mask * tf.square(true_confidence - pred_confidence)
        )
        
        # Classification loss (only for cells with objects)
        class_loss = tf.reduce_sum(
            object_mask * tf.nn.softmax_cross_entropy_with_logits(
                labels=true_class_probs,
                logits=pred_class_logits
            )[..., tf.newaxis]
        )
        
        # Total loss
        total_loss = (
            self.config.coord_scale * coord_loss +
            confidence_loss +
            class_loss
        )
        
        return total_loss


class YOLOPostprocessor:
    """Post-processing for YOLO predictions"""
    
    def __init__(self, config: YOLOConfig):
        self.config = config
    
    def decode_predictions(self, predictions: np.ndarray) -> List[Dict]:
        """Decode YOLO predictions to bounding boxes"""
        
        batch_size = predictions.shape[0]
        results = []
        
        for batch_idx in range(batch_size):
            pred = predictions[batch_idx]  # [grid_size, grid_size, num_boxes, 5 + num_classes]
            
            boxes = []
            confidences = []
            class_ids = []
            
            for row in range(self.config.grid_size):
                for col in range(self.config.grid_size):
                    for box_idx in range(self.config.num_boxes):
                        box_pred = pred[row, col, box_idx]
                        
                        # Extract components
                        x_offset, y_offset = box_pred[0], box_pred[1]
                        w, h = box_pred[2], box_pred[3]
                        confidence = box_pred[4]
                        class_probs = box_pred[5:]
                        
                        if confidence > self.config.confidence_threshold:
                            # Convert to absolute coordinates
                            center_x = (col + x_offset) / self.config.grid_size
                            center_y = (row + y_offset) / self.config.grid_size
                            
                            # Scale to image size
                            center_x *= self.config.input_size
                            center_y *= self.config.input_size
                            width = w * self.config.input_size
                            height = h * self.config.input_size
                            
                            # Convert to corner format
                            x1 = center_x - width / 2
                            y1 = center_y - height / 2
                            x2 = center_x + width / 2
                            y2 = center_y + height / 2
                            
                            # Get best class
                            class_id = np.argmax(class_probs)
                            class_confidence = confidence * class_probs[class_id]
                            
                            if class_confidence > self.config.confidence_threshold:
                                boxes.append([x1, y1, x2, y2])
                                confidences.append(float(class_confidence))
                                class_ids.append(int(class_id))
            
            results.append({
                'boxes': boxes,
                'confidences': confidences,
                'class_ids': class_ids
            })
        
        return results
    
    def apply_nms(self, detections: List[Dict]) -> List[Dict]:
        """Apply Non-Maximum Suppression to detections"""
        
        processed_results = []
        
        for detection in detections:
            if not detection['boxes']:
                processed_results.append(detection)
                continue
            
            boxes = np.array(detection['boxes'])
            confidences = np.array(detection['confidences'])
            class_ids = np.array(detection['class_ids'])
            
            # Apply NMS using TensorFlow (or implement custom NMS)
            indices = tf.image.non_max_suppression(
                boxes, confidences,
                max_output_size=100,
                iou_threshold=self.config.nms_threshold
            ).numpy()
            
            # Filter detections
            nms_boxes = boxes[indices].tolist()
            nms_confidences = confidences[indices].tolist()
            nms_class_ids = class_ids[indices].tolist()
            
            processed_results.append({
                'boxes': nms_boxes,
                'confidences': nms_confidences,
                'class_ids': nms_class_ids
            })
        
        return processed_results


class YOLOTrainer:
    """Training pipeline for YOLO model"""
    
    def __init__(self, config: YOLOConfig):
        self.config = config
        self.model = YOLOArchitecture.build_yolo_model(config)
        self.loss_fn = YOLOLoss(config)
        self.postprocessor = YOLOPostprocessor(config)
    
    def compile_model(self):
        """Compile model with optimizer and loss"""
        
        self.model.compile(
            optimizer=optimizers.Adam(learning_rate=self.config.learning_rate),
            loss=self.loss_fn.yolo_loss,
            metrics=['accuracy']
        )
    
    def create_callbacks(self) -> List[callbacks.Callback]:
        """Create training callbacks"""
        
        return [
            callbacks.EarlyStopping(
                monitor='val_loss', patience=10, restore_best_weights=True
            ),
            callbacks.ReduceLROnPlateau(
                monitor='val_loss', patience=5, factor=0.1, min_lr=1e-7
            ),
            callbacks.ModelCheckpoint(
                'best_yolo_model.h5',
                save_best_only=True, monitor='val_loss'
            )
        ]
    
    def train(self, train_data, validation_data) -> tf.keras.callbacks.History:
        """Train the YOLO model"""
        
        logger.info("Compiling YOLO model...")
        self.compile_model()
        
        logger.info(f"Model parameters: {self.model.count_params():,}")
        
        callbacks_list = self.create_callbacks()
        
        # Train model
        history = self.model.fit(
            train_data,
            validation_data=validation_data,
            epochs=self.config.epochs,
            batch_size=self.config.batch_size,
            callbacks=callbacks_list,
            verbose=1
        )
        
        return history


class YOLOEvaluator:
    """Evaluation metrics for YOLO model"""
    
    def __init__(self, config: YOLOConfig):
        self.config = config
        self.postprocessor = YOLOPostprocessor(config)
    
    def calculate_map(self, predictions: List[Dict], 
                     ground_truths: List[Dict],
                     iou_threshold: float = 0.5) -> float:
        """Calculate Mean Average Precision (mAP)"""
        
        all_pred_boxes = []
        all_pred_scores = []
        all_true_boxes = []
        
        for pred, gt in zip(predictions, ground_truths):
            # Process predictions
            pred_boxes = np.array(pred['boxes']) if pred['boxes'] else np.empty((0, 4))
            pred_scores = np.array(pred['confidences']) if pred['confidences'] else np.empty((0,))
            
            # Process ground truths
            gt_boxes = np.array(gt['boxes']) if gt['boxes'] else np.empty((0, 4))
            
            all_pred_boxes.append(pred_boxes)
            all_pred_scores.append(pred_scores)
            all_true_boxes.append(gt_boxes)
        
        # Calculate mAP (simplified version)
        aps = []
        
        # For each class
        for class_id in range(self.config.num_classes):
            # Collect predictions and ground truths for this class
            class_predictions = []
            class_ground_truths = []
            
            for i, (pred, gt) in enumerate(zip(predictions, ground_truths)):
                # Filter by class
                pred_mask = np.array(pred['class_ids']) == class_id if pred['class_ids'] else []
                gt_mask = np.array(gt['class_ids']) == class_id if gt['class_ids'] else []
                
                if len(pred_mask) > 0 and np.any(pred_mask):
                    class_pred_boxes = np.array(pred['boxes'])[pred_mask]
                    class_pred_scores = np.array(pred['confidences'])[pred_mask]
                    class_predictions.extend(list(zip(class_pred_boxes, class_pred_scores, [i]*len(class_pred_boxes))))
                
                if len(gt_mask) > 0 and np.any(gt_mask):
                    class_gt_boxes = np.array(gt['boxes'])[gt_mask]
                    class_ground_truths.extend([(box, i) for box in class_gt_boxes])
            
            if len(class_predictions) == 0 and len(class_ground_truths) == 0:
                continue
            elif len(class_predictions) == 0:
                aps.append(0.0)
                continue
            elif len(class_ground_truths) == 0:
                aps.append(0.0)
                continue
            
            # Sort predictions by confidence
            class_predictions.sort(key=lambda x: x[1], reverse=True)
            
            # Calculate precision and recall
            tp = 0
            fp = 0
            total_gt = len(class_ground_truths)
            
            precisions = []
            recalls = []
            
            for pred_box, score, img_idx in class_predictions:
                # Find matching ground truth
                best_iou = 0.0
                best_gt_idx = -1
                
                for gt_idx, (gt_box, gt_img_idx) in enumerate(class_ground_truths):
                    if gt_img_idx != img_idx:
                        continue
                    
                    # Calculate IoU
                    iou = self._calculate_iou(pred_box, gt_box)
                    if iou > best_iou:
                        best_iou = iou
                        best_gt_idx = gt_idx
                
                if best_iou >= iou_threshold and best_gt_idx >= 0:
                    tp += 1
                    # Remove matched ground truth
                    class_ground_truths.pop(best_gt_idx)
                else:
                    fp += 1
                
                precision = tp / (tp + fp)
                recall = tp / total_gt if total_gt > 0 else 0.0
                
                precisions.append(precision)
                recalls.append(recall)
            
            # Calculate AP using 11-point interpolation
            ap = self._calculate_ap(precisions, recalls)
            aps.append(ap)
        
        mean_ap = np.mean(aps) if aps else 0.0
        return mean_ap
    
    def _calculate_iou(self, box1: np.ndarray, box2: np.ndarray) -> float:
        """Calculate IoU between two boxes"""
        
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])
        
        if x2 <= x1 or y2 <= y1:
            return 0.0
        
        intersection = (x2 - x1) * (y2 - y1)
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union = area1 + area2 - intersection
        
        return intersection / union if union > 0 else 0.0
    
    def _calculate_ap(self, precisions: List[float], recalls: List[float]) -> float:
        """Calculate Average Precision using 11-point interpolation"""
        
        if not precisions or not recalls:
            return 0.0
        
        # 11-point interpolation
        recall_levels = np.linspace(0, 1, 11)
        interpolated_precisions = []
        
        for r_level in recall_levels:
            # Find precisions at recall >= r_level
            valid_precisions = [p for p, r in zip(precisions, recalls) if r >= r_level]
            
            if valid_precisions:
                interpolated_precisions.append(max(valid_precisions))
            else:
                interpolated_precisions.append(0.0)
        
        return np.mean(interpolated_precisions)


class YOLOVisualizer:
    """Visualization utilities for YOLO results"""
    
    def __init__(self, class_names: Optional[List[str]] = None):
        self.class_names = class_names or [f'Class_{i}' for i in range(20)]
        self.colors = plt.cm.Set1(np.linspace(0, 1, len(self.class_names)))
    
    def draw_detections(self, image: np.ndarray, 
                       detections: Dict,
                       confidence_threshold: float = 0.5) -> np.ndarray:
        """Draw bounding boxes on image"""
        
        image_copy = image.copy()
        
        if not detections['boxes']:
            return image_copy
        
        for box, conf, class_id in zip(
            detections['boxes'], 
            detections['confidences'], 
            detections['class_ids']
        ):
            if conf < confidence_threshold:
                continue
            
            x1, y1, x2, y2 = map(int, box)
            color = self.colors[class_id % len(self.colors)]
            
            # Draw bounding box
            cv2.rectangle(image_copy, (x1, y1), (x2, y2), 
                         tuple(int(c * 255) for c in color[:3]), 2)
            
            # Draw label
            label = f'{self.class_names[class_id]}: {conf:.2f}'
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0]
            
            cv2.rectangle(image_copy, (x1, y1 - label_size[1] - 10),
                         (x1 + label_size[0], y1), 
                         tuple(int(c * 255) for c in color[:3]), -1)
            
            cv2.putText(image_copy, label, (x1, y1 - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        return image_copy
    
    def plot_detection_results(self, images: List[np.ndarray],
                             detections: List[Dict],
                             num_images: int = 4):
        """Plot detection results"""
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 12))
        axes = axes.flatten()
        
        for i in range(min(num_images, len(images))):
            image_with_boxes = self.draw_detections(images[i], detections[i])
            
            axes[i].imshow(image_with_boxes)
            axes[i].set_title(f'Detection Results {i+1}\\n'
                            f'{len(detections[i]["boxes"])} objects detected')
            axes[i].axis('off')
        
        plt.tight_layout()
        plt.show()


def main():
    """Execute comprehensive YOLO object detection"""
    print("=== Advanced YOLO Object Detection Framework ===\\n")
    
    # Configuration
    config = YOLOConfig(
        input_size=416,
        grid_size=13,
        num_boxes=2,
        num_classes=20,
        confidence_threshold=0.5,
        nms_threshold=0.4,
        learning_rate=1e-4,
        batch_size=8,  # Reduced for demo
        epochs=10      # Reduced for demo
    )
    
    # Initialize components
    trainer = YOLOTrainer(config)
    evaluator = YOLOEvaluator(config)
    visualizer = YOLOVisualizer()
    
    logger.info("Building YOLO model...")
    model = trainer.model
    logger.info(f"Model parameters: {model.count_params():,}")
    
    # Create synthetic training data
    logger.info("Creating synthetic dataset...")
    def create_synthetic_data(num_samples: int = 100):
        # Generate random images
        images = np.random.rand(num_samples, config.input_size, config.input_size, 3)
        
        # Generate random labels (simplified)
        labels = np.random.rand(num_samples, config.grid_size, config.grid_size, 
                              config.num_boxes, 5 + config.num_classes)
        
        return images, labels
    
    train_images, train_labels = create_synthetic_data(200)
    val_images, val_labels = create_synthetic_data(50)
    
    # Create tf.data datasets
    train_dataset = tf.data.Dataset.from_tensor_slices((train_images, train_labels))
    train_dataset = train_dataset.batch(config.batch_size).prefetch(tf.data.AUTOTUNE)
    
    val_dataset = tf.data.Dataset.from_tensor_slices((val_images, val_labels))
    val_dataset = val_dataset.batch(config.batch_size).prefetch(tf.data.AUTOTUNE)
    
    # Train model (simplified for demo)
    logger.info("\\n=== Training YOLO Model ===")
    trainer.compile_model()
    
    # Make sample predictions
    logger.info("\\n=== Making Predictions ===")
    sample_images = val_images[:4]
    predictions = model.predict(sample_images, verbose=0)
    
    # Post-process predictions
    logger.info("Post-processing predictions...")
    raw_detections = trainer.postprocessor.decode_predictions(predictions)
    final_detections = trainer.postprocessor.apply_nms(raw_detections)
    
    # Visualize results
    logger.info("\\n=== Generating Visualizations ===")
    visualizer.plot_detection_results(sample_images, final_detections, 4)
    
    # Print model summary
    logger.info("\\n=== Model Architecture Summary ===")
    model.summary(line_length=100)
    
    logger.info("\\n=== YOLO Configuration ===")
    logger.info(f"Input size: {config.input_size}x{config.input_size}")
    logger.info(f"Grid size: {config.grid_size}x{config.grid_size}")
    logger.info(f"Anchor boxes: {config.num_boxes}")
    logger.info(f"Classes: {config.num_classes}")
    logger.info(f"Confidence threshold: {config.confidence_threshold}")
    logger.info(f"NMS threshold: {config.nms_threshold}")


if __name__ == "__main__":
    main()