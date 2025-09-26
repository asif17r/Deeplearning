#!/usr/bin/env python3
"""
Face Verification Loss Function Analysis
Compares Binary Cross-Entropy, Contrastive, and Triplet Loss for face verification
"""

import os
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import logging
from typing import Tuple, List, Dict, Optional
from dataclasses import dataclass
from PIL import Image
import warnings

import tensorflow as tf
from keras import layers, Model, optimizers, metrics, backend as K
from keras.applications.resnet_v2 import preprocess_input
import keras

warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


@dataclass
class ExperimentConfig:
    """Configuration for face verification experiments"""
    image_size: Tuple[int, int] = (128, 128)
    embedding_dim: int = 256
    batch_size: int = 32
    epochs: int = 10
    learning_rate: float = 0.0001
    triplet_margin: float = 0.5
    contrastive_margin: float = 1.0


class FaceDataProcessor:
    """Handles face dataset loading and preprocessing"""
    
    def __init__(self, config: ExperimentConfig):
        self.config = config
        self.input_shape = (*config.image_size, 3)
    
    def load_pairs_from_file(self, data_directory: str, pairs_file: str) -> Tuple[np.ndarray, np.ndarray]:
        """Load face pairs and labels from CSV file"""
        paired_images = []
        labels = []
        
        same_person_pairs = []
        different_person_pairs = []
        
        try:
            with open(pairs_file, 'r') as file:
                next(file)  # Skip header
                
                for line in file:
                    parts = line.strip().split(',')
                    
                    if len(parts) == 3 or (len(parts) == 4 and parts[3] == ''):
                        # Same person pair
                        person_id = parts[0]
                        img_num1, img_num2 = int(parts[1]), int(parts[2])
                        
                        path1 = os.path.join(data_directory, person_id, f"{person_id}_{img_num1:04d}.jpg")
                        path2 = os.path.join(data_directory, person_id, f"{person_id}_{img_num2:04d}.jpg")
                        same_person_pairs.append([path1, path2])
                        
                    elif len(parts) == 4:
                        # Different person pair
                        person1, img1_num, person2, img2_num = parts[0], int(parts[1]), parts[2], int(parts[3])
                        
                        path1 = os.path.join(data_directory, person1, f"{person1}_{img1_num:04d}.jpg")
                        path2 = os.path.join(data_directory, person2, f"{person2}_{img2_num:04d}.jpg")
                        different_person_pairs.append([path1, path2])
            
            all_pairs = same_person_pairs + different_person_pairs
            all_labels = [1] * len(same_person_pairs) + [0] * len(different_person_pairs)
            
            logger.info(f"Found {len(same_person_pairs)} same-person pairs, {len(different_person_pairs)} different-person pairs")
            
            # Load and process images
            for i, (path1, path2) in enumerate(all_pairs):
                try:
                    img1 = Image.open(path1).convert("RGB").resize(self.config.image_size)
                    img2 = Image.open(path2).convert("RGB").resize(self.config.image_size)
                    
                    arr1 = np.array(img1, dtype="float32")
                    arr2 = np.array(img2, dtype="float32")
                    
                    paired_images.append([arr1, arr2])
                    labels.append(all_labels[i])
                    
                except (FileNotFoundError, IOError) as e:
                    logger.warning(f"Failed to load pair {i}: {e}")
                    continue
            
            logger.info(f"Successfully loaded {len(paired_images)} image pairs")
            return np.array(paired_images), np.array(labels, dtype="float32")
            
        except Exception as e:
            logger.error(f"Error loading pairs: {e}")
            return np.array([]), np.array([])
    
    def generate_triplet_data(self, data_directory: str, pairs_file: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Generate triplet data (anchor, positive, negative) for triplet loss"""
        anchors, positives, negatives = [], [], []
        
        # Collect all available images for negative sampling
        all_images = []
        for root, _, files in os.walk(data_directory):
            for file in files:
                if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                    all_images.append(os.path.join(root, file))
        
        # Parse same-person pairs
        same_pairs = []
        with open(pairs_file, 'r') as file:
            next(file)  # Skip header
            
            for line in file:
                parts = line.strip().split(',')
                
                if len(parts) == 3 or (len(parts) == 4 and parts[3] == ''):
                    person_id = parts[0]
                    img1_num, img2_num = int(parts[1]), int(parts[2])
                    
                    path1 = os.path.join(data_directory, person_id, f"{person_id}_{img1_num:04d}.jpg")
                    path2 = os.path.join(data_directory, person_id, f"{person_id}_{img2_num:04d}.jpg")
                    same_pairs.append((path1, path2, person_id))
        
        logger.info(f"Generating triplets from {len(same_pairs)} same-person pairs")
        
        for anchor_path, positive_path, person_id in same_pairs:
            try:
                # Find negative sample (different person)
                negative_path = random.choice(all_images)
                while person_id in negative_path:
                    negative_path = random.choice(all_images)
                
                # Load images
                anchor_img = np.array(Image.open(anchor_path).convert("RGB").resize(self.config.image_size), dtype="float32")
                positive_img = np.array(Image.open(positive_path).convert("RGB").resize(self.config.image_size), dtype="float32")
                negative_img = np.array(Image.open(negative_path).convert("RGB").resize(self.config.image_size), dtype="float32")
                
                anchors.append(anchor_img)
                positives.append(positive_img)
                negatives.append(negative_img)
                
            except (FileNotFoundError, IOError) as e:
                logger.warning(f"Failed to load triplet for {person_id}: {e}")
                continue
        
        logger.info(f"Generated {len(anchors)} triplets")
        return np.array(anchors), np.array(positives), np.array(negatives)


class EmbeddingNetworkBuilder:
    """Builds embedding networks based on ResNet50V2"""
    
    @staticmethod
    def create_face_encoder(input_shape: Tuple[int, int, int], embedding_dim: int = 256) -> Model:
        """Create face embedding network using ResNet50V2 backbone"""
        
        # ResNet50V2 backbone
        backbone = keras.applications.ResNet50V2(
            weights="imagenet",
            input_shape=input_shape,
            include_top=False,
        )
        
        # Fine-tune from conv5_block1_out layer
        trainable = False
        for layer in backbone.layers:
            if layer.name == "conv5_block1_out":
                trainable = True
            layer.trainable = trainable
        
        # Custom embedding head
        x = layers.Flatten()(backbone.output)
        x = layers.Dense(512, activation="relu")(x)
        x = layers.BatchNormalization()(x)
        embeddings = layers.Dense(embedding_dim, name="face_embeddings")(x)
        
        encoder = Model(backbone.input, embeddings, name="FaceEncoder")
        logger.info(f"Built face encoder with {embedding_dim}-dim embeddings")
        
        return encoder


class LossFunctions:
    """Collection of loss functions for face verification"""
    
    @staticmethod
    def euclidean_distance(embeddings):
        """Calculate Euclidean distance between embedding pairs"""
        embed1, embed2 = embeddings
        squared_diff = K.square(embed1 - embed2)
        sum_squared = K.sum(squared_diff, axis=1, keepdims=True)
        return K.sqrt(K.maximum(sum_squared, K.epsilon()))
    
    @staticmethod
    def contrastive_loss_function(margin: float = 1.0):
        """Contrastive loss with specified margin"""
        def contrastive_loss(y_true, y_pred):
            square_pred = K.square(y_pred)
            margin_square = K.square(K.maximum(margin - y_pred, 0))
            return K.mean((1 - y_true) * square_pred + y_true * margin_square)
        return contrastive_loss


class SiameseTripletModel(Model):
    """Custom Siamese model for triplet loss training"""
    
    def __init__(self, encoder_network: Model, margin: float = 0.5):
        super().__init__()
        self.encoder = encoder_network
        self.margin = margin
        self.loss_tracker = metrics.Mean(name="loss")
    
    def call(self, inputs, training=None):
        return self.encoder(inputs, training=training)
    
    def train_step(self, data):
        triplet_batch = data[0]
        
        with tf.GradientTape() as tape:
            loss_value = self._compute_triplet_loss(triplet_batch)
        
        gradients = tape.gradient(loss_value, self.encoder.trainable_weights)
        self.optimizer.apply_gradients(zip(gradients, self.encoder.trainable_weights))
        
        self.loss_tracker.update_state(loss_value)
        return {"loss": self.loss_tracker.result()}
    
    def test_step(self, data):
        triplet_batch = data[0]
        loss_value = self._compute_triplet_loss(triplet_batch)
        self.loss_tracker.update_state(loss_value)
        return {"loss": self.loss_tracker.result()}
    
    def _compute_triplet_loss(self, batch):
        """Compute triplet loss for a batch"""
        anchor, positive, negative = batch
        
        anchor_embed = self.encoder(anchor, training=True)
        positive_embed = self.encoder(positive, training=True)
        negative_embed = self.encoder(negative, training=True)
        
        positive_dist = tf.reduce_sum(tf.square(anchor_embed - positive_embed), axis=-1)
        negative_dist = tf.reduce_sum(tf.square(anchor_embed - negative_embed), axis=-1)
        
        triplet_loss = tf.maximum(positive_dist - negative_dist + self.margin, 0.0)
        return tf.reduce_mean(triplet_loss)
    
    @property
    def metrics(self):
        return [self.loss_tracker]


class ModelTrainer:
    """Handles training of different face verification models"""
    
    def __init__(self, config: ExperimentConfig):
        self.config = config
        self.training_histories = {}
        self.models = {}
    
    def train_bce_model(self, x_train: List[np.ndarray], y_train: np.ndarray, 
                       x_val: List[np.ndarray], y_val: np.ndarray) -> Model:
        """Train Siamese network with Binary Cross-Entropy loss"""
        
        encoder = EmbeddingNetworkBuilder.create_face_encoder(
            self.config.input_shape, self.config.embedding_dim
        )
        
        # Siamese architecture
        input1 = layers.Input(self.config.input_shape, name="input1")
        input2 = layers.Input(self.config.input_shape, name="input2")
        
        embedding1 = encoder(input1)
        embedding2 = encoder(input2)
        
        # Distance calculation
        distance = layers.Lambda(LossFunctions.euclidean_distance, output_shape=(1,))([embedding1, embedding2])
        distance_norm = layers.BatchNormalization()(distance)
        
        # Binary classification
        prediction = layers.Dense(1, activation="sigmoid")(distance_norm)
        
        model = Model(inputs=[input1, input2], outputs=prediction, name="SiameseBCE")
        model.compile(
            loss="binary_crossentropy",
            optimizer=optimizers.Adam(self.config.learning_rate),
            metrics=["accuracy"]
        )
        
        # Train model
        history = model.fit(
            x_train, y_train,
            validation_data=(x_val, y_val),
            batch_size=self.config.batch_size,
            epochs=self.config.epochs,
            verbose=1
        )
        
        self.training_histories["BCE"] = history
        self.models["BCE"] = model
        
        logger.info("BCE model training completed")
        return model
    
    def train_contrastive_model(self, x_train: List[np.ndarray], y_train: np.ndarray,
                               x_val: List[np.ndarray], y_val: np.ndarray) -> Model:
        """Train Siamese network with Contrastive loss"""
        
        encoder = EmbeddingNetworkBuilder.create_face_encoder(
            self.config.input_shape, self.config.embedding_dim
        )
        
        # Siamese architecture (similar to BCE)
        input1 = layers.Input(self.config.input_shape, name="input1")
        input2 = layers.Input(self.config.input_shape, name="input2")
        
        embedding1 = encoder(input1)
        embedding2 = encoder(input2)
        
        distance = layers.Lambda(LossFunctions.euclidean_distance, output_shape=(1,))([embedding1, embedding2])
        distance_norm = layers.BatchNormalization()(distance)
        output = layers.Dense(1, activation="sigmoid")(distance_norm)
        
        model = Model(inputs=[input1, input2], outputs=output, name="SiameseContrastive")
        model.compile(
            loss=LossFunctions.contrastive_loss_function(self.config.contrastive_margin),
            optimizer=optimizers.Adam(self.config.learning_rate),
            metrics=["accuracy"]
        )
        
        # Train model
        history = model.fit(
            x_train, y_train,
            validation_data=(x_val, y_val),
            batch_size=self.config.batch_size,
            epochs=self.config.epochs,
            verbose=1
        )
        
        self.training_histories["Contrastive"] = history
        self.models["Contrastive"] = model
        
        logger.info("Contrastive model training completed")
        return model
    
    def train_triplet_model(self, anchors: np.ndarray, positives: np.ndarray, 
                           negatives: np.ndarray, val_split: float = 0.2) -> SiameseTripletModel:
        """Train Siamese network with Triplet loss"""
        
        # Split data
        split_idx = int((1 - val_split) * len(anchors))
        
        anchor_train, anchor_val = anchors[:split_idx], anchors[split_idx:]
        positive_train, positive_val = positives[:split_idx], positives[split_idx:]
        negative_train, negative_val = negatives[:split_idx], negatives[split_idx:]
        
        # Preprocess data
        anchor_train = preprocess_input(anchor_train.astype("float32"))
        positive_train = preprocess_input(positive_train.astype("float32"))
        negative_train = preprocess_input(negative_train.astype("float32"))
        
        anchor_val = preprocess_input(anchor_val.astype("float32"))
        positive_val = preprocess_input(positive_val.astype("float32"))
        negative_val = preprocess_input(negative_val.astype("float32"))
        
        # Create encoder
        encoder = EmbeddingNetworkBuilder.create_face_encoder(
            self.config.input_shape, self.config.embedding_dim
        )
        
        # Build triplet model
        triplet_model = SiameseTripletModel(encoder, self.config.triplet_margin)
        triplet_model.compile(optimizer=optimizers.Adam(self.config.learning_rate))
        
        # Train model
        history = triplet_model.fit(
            x=[anchor_train, positive_train, negative_train],
            y=None,
            validation_data=([anchor_val, positive_val, negative_val], None),
            batch_size=self.config.batch_size,
            epochs=self.config.epochs,
            verbose=1
        )
        
        self.training_histories["Triplet"] = history
        self.models["Triplet"] = triplet_model
        
        logger.info("Triplet model training completed")
        return triplet_model


class ResultsVisualizer:
    """Handles visualization of training results and model comparisons"""
    
    @staticmethod
    def plot_training_metrics(histories: Dict, metric: str = "loss"):
        """Plot training metrics for comparison"""
        plt.figure(figsize=(12, 5))
        
        # Training curves
        plt.subplot(1, 2, 1)
        for model_name, history in histories.items():
            if hasattr(history, 'history'):
                epochs = range(1, len(history.history[metric]) + 1)
                plt.plot(epochs, history.history[metric], label=f"{model_name} Train")
                
                val_metric = f"val_{metric}"
                if val_metric in history.history:
                    plt.plot(epochs, history.history[val_metric], label=f"{model_name} Val", linestyle='--')
        
        plt.title(f"Training {metric.capitalize()}")
        plt.xlabel("Epoch")
        plt.ylabel(metric.capitalize())
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Final performance comparison
        plt.subplot(1, 2, 2)
        model_names = []
        final_losses = []
        
        for model_name, history in histories.items():
            if hasattr(history, 'history') and metric in history.history:
                model_names.append(model_name)
                final_losses.append(history.history[metric][-1])
        
        bars = plt.bar(model_names, final_losses, color=['skyblue', 'lightcoral', 'lightgreen'])
        plt.title(f"Final {metric.capitalize()} Comparison")
        plt.ylabel(f"Final {metric.capitalize()}")
        
        # Add value labels
        for bar, loss in zip(bars, final_losses):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(final_losses)*0.01,
                    f'{loss:.4f}', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.show()
    
    @staticmethod
    def display_sample_pairs(pairs: np.ndarray, labels: np.ndarray, 
                           predictions: Optional[np.ndarray] = None, num_samples: int = 6):
        """Display sample face pairs with predictions"""
        cols = 3
        rows = (num_samples + cols - 1) // cols
        
        fig, axes = plt.subplots(rows, cols, figsize=(15, 5 * rows))
        if num_samples == 1:
            axes = [axes]
        if rows > 1:
            axes = axes.flatten()
        
        for i in range(num_samples):
            if i >= len(pairs):
                break
                
            ax = axes[i]
            
            # Normalize images for display
            img_pair = (pairs[i] / 255.0).clip(0, 1)
            combined_img = np.concatenate([img_pair[0], img_pair[1]], axis=1)
            
            ax.imshow(combined_img)
            ax.axis('off')
            
            if predictions is not None:
                title = f"True: {int(labels[i])} | Pred: {predictions[i][0]:.3f}"
            else:
                title = f"Label: {int(labels[i])}"
            ax.set_title(title)
        
        plt.tight_layout()
        plt.show()


def create_synthetic_lfw_data(num_samples: int = 1000) -> Tuple[np.ndarray, np.ndarray]:
    """Create synthetic face pair data for demonstration"""
    logger.info(f"Creating {num_samples} synthetic face pairs for demonstration")
    
    pairs = []
    labels = []
    
    for i in range(num_samples):
        # Generate random face-like images
        img1 = np.random.randint(50, 200, (128, 128, 3), dtype=np.uint8)
        img2 = np.random.randint(50, 200, (128, 128, 3), dtype=np.uint8)
        
        pairs.append([img1.astype(np.float32), img2.astype(np.float32)])
        labels.append(random.choice([0, 1]))  # Random same/different labels
    
    return np.array(pairs), np.array(labels, dtype=np.float32)


def main():
    """Execute comprehensive face verification loss comparison"""
    print("=== Face Verification Loss Function Analysis ===\\n")
    
    # Configuration
    config = ExperimentConfig(
        image_size=(128, 128),
        embedding_dim=256,
        batch_size=32,
        epochs=5,  # Reduced for demo
        learning_rate=0.0001,
        triplet_margin=0.5,
        contrastive_margin=1.0
    )
    
    # For demonstration, create synthetic data
    # In practice, you would use: data_processor.load_pairs_from_file(IMAGE_DIR, PAIRS_FILE)
    logger.info("Creating synthetic dataset for demonstration...")
    pairs_data, pair_labels = create_synthetic_lfw_data(1000)
    
    # Split data
    train_size = int(0.6 * len(pairs_data))
    val_size = int(0.2 * len(pairs_data))
    
    train_pairs = pairs_data[:train_size]
    train_labels = pair_labels[:train_size]
    val_pairs = pairs_data[train_size:train_size+val_size]
    val_labels = pair_labels[train_size:train_size+val_size]
    test_pairs = pairs_data[train_size+val_size:]
    test_labels = pair_labels[train_size+val_size:]
    
    # Preprocess for BCE and Contrastive
    x_train = [preprocess_input(train_pairs[:, 0]), preprocess_input(train_pairs[:, 1])]
    x_val = [preprocess_input(val_pairs[:, 0]), preprocess_input(val_pairs[:, 1])]
    x_test = [preprocess_input(test_pairs[:, 0]), preprocess_input(test_pairs[:, 1])]
    
    # Initialize trainer
    trainer = ModelTrainer(config)
    
    # Train all models
    logger.info("Training BCE model...")
    bce_model = trainer.train_bce_model(x_train, train_labels, x_val, val_labels)
    
    logger.info("Training Contrastive model...")
    contrastive_model = trainer.train_contrastive_model(x_train, train_labels, x_val, val_labels)
    
    # For triplet loss, create triplet data
    logger.info("Creating triplet data...")
    anchors = train_pairs[:, 0]
    positives = train_pairs[:, 1]
    # Create negatives by shuffling
    negatives = np.roll(train_pairs[:, 1], shift=len(train_pairs)//3, axis=0)
    
    logger.info("Training Triplet model...")
    triplet_model = trainer.train_triplet_model(anchors, positives, negatives)
    
    # Visualize results
    logger.info("Generating comparison visualizations...")
    ResultsVisualizer.plot_training_metrics(trainer.training_histories, "loss")
    
    # Test model performance
    logger.info("\\n=== Model Evaluation ===")
    
    if "BCE" in trainer.models:
        bce_results = trainer.models["BCE"].evaluate(x_test, test_labels, verbose=0)
        logger.info(f"BCE Test - Loss: {bce_results[0]:.4f}, Accuracy: {bce_results[1]:.4f}")
    
    if "Contrastive" in trainer.models:
        cont_results = trainer.models["Contrastive"].evaluate(x_test, test_labels, verbose=0)
        logger.info(f"Contrastive Test - Loss: {cont_results[0]:.4f}, Accuracy: {cont_results[1]:.4f}")
    
    # Display sample predictions
    if "BCE" in trainer.models:
        predictions = trainer.models["BCE"].predict(x_test, verbose=0)
        ResultsVisualizer.display_sample_pairs(test_pairs, test_labels, predictions, num_samples=6)


if __name__ == "__main__":
    main()