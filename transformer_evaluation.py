#!/usr/bin/env python3
"""
Transformer Architecture Evaluation Framework
Compares different BERT-like configurations for masked language modeling
"""

import os
os.environ["KERAS_BACKEND"] = "tensorflow"

import keras
from keras import layers
from keras.layers import TextVectorization
from keras.callbacks import EarlyStopping
import tensorflow as tf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional
import logging
import glob
import re
from pathlib import Path
import urllib.request
import tarfile

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


@dataclass
class TransformerConfig:
    """Configuration for transformer model variants"""
    sequence_length: int
    batch_size: int
    learning_rate: float
    vocabulary_size: int
    embedding_dimension: int
    attention_heads: int
    feedforward_dimension: int
    encoder_layers: int
    name: str = ""
    
    def __post_init__(self):
        if not self.name:
            self.name = f"emb{self.embedding_dimension}_lay{self.encoder_layers}"


class DatasetManager:
    """Handles dataset loading and preprocessing for language modeling"""
    
    def __init__(self, data_dir: str = "data"):
        self.data_dir = Path(data_dir)
        self.vocab_processor = None
        self.special_tokens = ["[cls]", "[sep]", "[mask]"]
        
    def download_imdb_dataset(self):
        """Download and extract IMDB dataset"""
        imdb_url = "https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz"
        archive_path = self.data_dir / "aclImdb_v1.tar.gz"
        extract_path = self.data_dir / "aclImdb"
        
        if extract_path.exists():
            logger.info("IMDB dataset already exists")
            return str(extract_path)
        
        self.data_dir.mkdir(exist_ok=True)
        
        logger.info("Downloading IMDB dataset...")
        urllib.request.urlretrieve(imdb_url, archive_path)
        
        logger.info("Extracting archive...")
        with tarfile.open(archive_path, 'r:gz') as tar:
            tar.extractall(self.data_dir)
        
        return str(extract_path)
    
    def load_text_files(self, file_paths: List[str]) -> List[str]:
        """Load text content from multiple files"""
        texts = []
        for path in file_paths:
            try:
                with open(path, 'r', encoding='utf-8') as file:
                    texts.append(file.read().strip())
            except Exception as e:
                logger.warning(f"Failed to read {path}: {e}")
        return texts
    
    def process_imdb_reviews(self, dataset_path: str) -> pd.DataFrame:
        """Process IMDB reviews into DataFrame"""
        train_pos_files = glob.glob(f"{dataset_path}/train/pos/*.txt")
        train_neg_files = glob.glob(f"{dataset_path}/train/neg/*.txt")
        test_pos_files = glob.glob(f"{dataset_path}/test/pos/*.txt")
        test_neg_files = glob.glob(f"{dataset_path}/test/neg/*.txt")
        
        # Load texts
        train_pos_texts = self.load_text_files(train_pos_files)
        train_neg_texts = self.load_text_files(train_neg_files)
        test_pos_texts = self.load_text_files(test_pos_files)
        test_neg_texts = self.load_text_files(test_neg_files)
        
        # Combine all texts
        all_texts = train_pos_texts + train_neg_texts + test_pos_texts + test_neg_texts
        all_labels = ([0] * len(train_pos_texts) + [1] * len(train_neg_texts) + 
                     [0] * len(test_pos_texts) + [1] * len(test_neg_texts))
        
        # Create DataFrame and shuffle
        df = pd.DataFrame({"text": all_texts, "label": all_labels})
        df = df.sample(frac=1).reset_index(drop=True)
        
        logger.info(f"Processed {len(df)} IMDB reviews")
        return df
    
    def text_preprocessing(self, text_input: tf.Tensor) -> tf.Tensor:
        """Standardize text by removing HTML tags and punctuation"""
        lowercase_text = tf.strings.lower(text_input)
        html_stripped = tf.strings.regex_replace(lowercase_text, "<br />", " ")
        punctuation_removed = tf.strings.regex_replace(
            html_stripped, r"[!#$%&'()*+,-./:;<=>?@\[\\\]^_`{|}~]", ""
        )
        return punctuation_removed
    
    def create_vocabulary_processor(self, texts: List[str], config: TransformerConfig):
        """Create and fit text vectorization layer"""
        vectorizer = TextVectorization(
            max_tokens=config.vocabulary_size,
            output_mode="int",
            standardize=self.text_preprocessing,
            output_sequence_length=config.sequence_length,
        )
        
        vectorizer.adapt(texts)
        
        # Insert special tokens
        vocabulary = vectorizer.get_vocabulary()
        filtered_vocab = vocabulary[2 : config.vocabulary_size - len(self.special_tokens)]
        new_vocabulary = filtered_vocab + self.special_tokens
        vectorizer.set_vocabulary(new_vocabulary)
        
        self.vocab_processor = vectorizer
        logger.info(f"Vocabulary processor created with {len(new_vocabulary)} tokens")
        return vectorizer


class MaskingStrategy:
    """Implements BERT-style masking for pretraining"""
    
    def __init__(self, mask_token_id: int, vocab_size: int, mask_probability: float = 0.15):
        self.mask_token_id = mask_token_id
        self.vocab_size = vocab_size
        self.mask_probability = mask_probability
    
    def apply_random_masking(self, input_sequences: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Apply BERT-style random masking to input sequences"""
        # Identify tokens to mask (15% probability)
        mask_candidates = np.random.rand(*input_sequences.shape) < self.mask_probability
        # Don't mask special tokens (assume first 3 tokens are special)
        mask_candidates[input_sequences <= 2] = False
        
        # Initialize labels (ignored tokens marked as -1)
        target_labels = -1 * np.ones(input_sequences.shape, dtype=int)
        target_labels[mask_candidates] = input_sequences[mask_candidates]
        
        # Create masked input
        masked_sequences = np.copy(input_sequences)
        
        # 90% of masked tokens become [MASK]
        actual_mask = mask_candidates & (np.random.rand(*input_sequences.shape) < 0.90)
        masked_sequences[actual_mask] = self.mask_token_id
        
        # 10% of those become random tokens
        random_replace = actual_mask & (np.random.rand(*input_sequences.shape) < 1/9)
        random_tokens = np.random.randint(3, self.mask_token_id, random_replace.sum())
        masked_sequences[random_replace] = random_tokens
        
        # Sample weights for loss calculation
        sample_weights = np.ones(target_labels.shape)
        sample_weights[target_labels == -1] = 0
        
        original_labels = np.copy(input_sequences)
        
        return masked_sequences, original_labels, sample_weights


class TransformerBlock(layers.Layer):
    """Single transformer encoder block"""
    
    def __init__(self, config: TransformerConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        
        self.attention = layers.MultiHeadAttention(
            num_heads=config.attention_heads,
            key_dim=config.embedding_dimension // config.attention_heads,
            name=f"attention_block_{layer_idx}"
        )
        
        self.attention_dropout = layers.Dropout(0.1)
        self.attention_norm = layers.LayerNormalization(epsilon=1e-6)
        
        self.feed_forward = keras.Sequential([
            layers.Dense(config.feedforward_dimension, activation="relu"),
            layers.Dense(config.embedding_dimension)
        ], name=f"ffn_block_{layer_idx}")
        
        self.ffn_dropout = layers.Dropout(0.1)
        self.ffn_norm = layers.LayerNormalization(epsilon=1e-6)
    
    def call(self, inputs, training=None):
        # Multi-head self-attention
        attention_output = self.attention(inputs, inputs, inputs, training=training)
        attention_output = self.attention_dropout(attention_output, training=training)
        attention_output = self.attention_norm(inputs + attention_output)
        
        # Feed-forward network
        ffn_output = self.feed_forward(attention_output, training=training)
        ffn_output = self.ffn_dropout(ffn_output, training=training)
        return self.ffn_norm(attention_output + ffn_output)


class PositionalEmbedding(layers.Layer):
    """Sinusoidal positional encoding"""
    
    def __init__(self, max_length: int, embedding_dim: int):
        super().__init__()
        self.max_length = max_length
        self.embedding_dim = embedding_dim
        
    def build(self, input_shape):
        position_encoding = self.get_positional_encoding_matrix()
        self.position_embedding = layers.Embedding(
            input_dim=self.max_length,
            output_dim=self.embedding_dim,
            weights=[position_encoding],
            trainable=False
        )
        
    def get_positional_encoding_matrix(self) -> np.ndarray:
        """Generate sinusoidal positional encoding matrix"""
        position_enc = np.array([
            [pos / np.power(10000, 2 * (i // 2) / self.embedding_dim) for i in range(self.embedding_dim)]
            if pos != 0 else np.zeros(self.embedding_dim)
            for pos in range(self.max_length)
        ])
        
        position_enc[1:, 0::2] = np.sin(position_enc[1:, 0::2])  # Even dimensions
        position_enc[1:, 1::2] = np.cos(position_enc[1:, 1::2])  # Odd dimensions
        return position_enc.astype('float32')
    
    def call(self, inputs):
        seq_length = tf.shape(inputs)[1]
        positions = tf.range(start=0, limit=seq_length, delta=1)
        return self.position_embedding(positions)


class MaskedLanguageModel(keras.Model):
    """Custom training logic for masked language modeling"""
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.loss_fn = keras.losses.SparseCategoricalCrossentropy(reduction="none")
        self.loss_tracker = keras.metrics.Mean(name="loss")
    
    def train_step(self, data):
        if len(data) == 3:
            inputs, targets, sample_weights = data
        else:
            inputs, targets = data
            sample_weights = None
        
        with tf.GradientTape() as tape:
            predictions = self(inputs, training=True)
            loss = self.loss_fn(targets, predictions, sample_weight=sample_weights)
        
        # Compute and apply gradients
        gradients = tape.gradient(loss, self.trainable_variables)
        self.optimizer.apply_gradients(zip(gradients, self.trainable_variables))
        
        # Update metrics
        self.loss_tracker.update_state(loss, sample_weight=sample_weights)
        return {"loss": self.loss_tracker.result()}
    
    @property
    def metrics(self):
        return [self.loss_tracker]


class TransformerModelBuilder:
    """Builds transformer models with different configurations"""
    
    @staticmethod
    def create_masked_language_model(config: TransformerConfig) -> MaskedLanguageModel:
        """Build complete transformer model for MLM pretraining"""
        
        # Input layer
        inputs = layers.Input(shape=(config.sequence_length,), dtype="int64")
        
        # Token embeddings
        token_embeddings = layers.Embedding(
            input_dim=config.vocabulary_size,
            output_dim=config.embedding_dimension,
            name="token_embedding"
        )(inputs)
        
        # Positional embeddings
        pos_embedding = PositionalEmbedding(config.sequence_length, config.embedding_dimension)
        positional_encodings = pos_embedding(inputs)
        
        # Combine embeddings
        embeddings = token_embeddings + positional_encodings
        
        # Stack transformer blocks
        encoder_output = embeddings
        for i in range(config.encoder_layers):
            encoder_output = TransformerBlock(config, i)(encoder_output)
        
        # MLM prediction head
        mlm_predictions = layers.Dense(
            config.vocabulary_size,
            activation="softmax",
            name="mlm_head"
        )(encoder_output)
        
        # Create model
        model = MaskedLanguageModel(inputs, mlm_predictions, name=f"transformer_{config.name}")
        
        # Compile with optimizer
        optimizer = keras.optimizers.Adam(learning_rate=config.learning_rate)
        model.compile(optimizer=optimizer)
        
        return model


class ModelEvaluator:
    """Evaluates and compares different model configurations"""
    
    def __init__(self, configs: List[TransformerConfig], dataset_manager: DatasetManager):
        self.configurations = configs
        self.dataset_manager = dataset_manager
        self.training_histories = {}
        self.models = {}
    
    def run_comparative_training(self, training_texts: List[str], epochs: int = 10):
        """Train models with different configurations and compare results"""
        
        # Prepare vocabulary processor
        base_config = self.configurations[0]  # Use first config for vocabulary
        vectorizer = self.dataset_manager.create_vocabulary_processor(training_texts, base_config)
        
        # Get special token IDs
        mask_token_id = vectorizer(["[mask]"]).numpy()[0][0]
        
        # Encode all texts
        encoded_texts = vectorizer(training_texts).numpy()
        
        # Apply masking
        masking_strategy = MaskingStrategy(mask_token_id, base_config.vocabulary_size)
        masked_inputs, target_labels, sample_weights = masking_strategy.apply_random_masking(encoded_texts)
        
        # Train each configuration
        for config in self.configurations:
            logger.info(f"Training model: {config.name}")
            
            # Create dataset
            dataset = tf.data.Dataset.from_tensor_slices((
                masked_inputs, target_labels, sample_weights
            )).shuffle(1000).batch(config.batch_size)
            
            # Build and train model
            model = TransformerModelBuilder.create_masked_language_model(config)
            
            history = model.fit(
                dataset,
                epochs=epochs,
                verbose=1
            )
            
            # Store results
            self.training_histories[config.name] = history.history['loss']
            self.models[config.name] = model
            
            logger.info(f"Completed training {config.name}, final loss: {history.history['loss'][-1]:.4f}")
    
    def visualize_training_comparison(self):
        """Generate comparison plots for different configurations"""
        
        # Loss progression plot
        plt.figure(figsize=(12, 6))
        for config_name, loss_history in self.training_histories.items():
            plt.plot(loss_history, label=config_name, linewidth=2)
        
        plt.title('Masked Language Model Training Loss Comparison', fontsize=14, fontweight='bold')
        plt.xlabel('Epoch')
        plt.ylabel('Training Loss')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()
        
        # Final loss comparison bar plot
        final_losses = [losses[-1] for losses in self.training_histories.values()]
        config_names = list(self.training_histories.keys())
        
        plt.figure(figsize=(10, 6))
        bars = plt.bar(config_names, final_losses, color='steelblue', alpha=0.7)
        plt.title('Final Training Loss by Configuration', fontsize=14, fontweight='bold')
        plt.xlabel('Model Configuration')
        plt.ylabel('Final Loss')
        plt.xticks(rotation=45, ha='right')
        plt.grid(axis='y', alpha=0.3)
        
        # Add value labels on bars
        for bar, loss in zip(bars, final_losses):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001,
                    f'{loss:.4f}', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.show()
    
    def print_architecture_summary(self):
        """Print simplified architecture diagrams"""
        print("\\n=== Model Architecture Comparison ===")
        for config in self.configurations:
            print(f"\\nConfiguration: {config.name}")
            print(f"Input Sequence Length: {config.sequence_length}")
            print(f"Token Embedding: {config.embedding_dimension} dimensions")
            print(f"Positional Encoding: {config.embedding_dimension} dimensions")
            
            for layer_idx in range(config.encoder_layers):
                print(f"  Transformer Block {layer_idx + 1}:")
                print(f"    - Multi-Head Attention: {config.attention_heads} heads")
                print(f"    - Feed-Forward Network: {config.feedforward_dimension} hidden units")
            
            print(f"MLM Head: {config.vocabulary_size} vocabulary size")


def main():
    """Execute comprehensive transformer model comparison"""
    print("=== Transformer Architecture Evaluation Framework ===\\n")
    
    # Define configurations for comparison
    model_configs = [
        TransformerConfig(256, 64, 0.001, 30000, 128, 8, 128, 1, "base_small"),
        TransformerConfig(256, 64, 0.001, 30000, 256, 8, 256, 1, "larger_embed"),
        TransformerConfig(256, 64, 0.001, 30000, 512, 8, 512, 1, "xlarge_embed"),
        TransformerConfig(256, 64, 0.001, 30000, 128, 8, 128, 2, "deeper_2layer"),
        TransformerConfig(256, 64, 0.001, 30000, 128, 8, 128, 4, "deeper_4layer"),
    ]
    
    # Initialize components
    dataset_manager = DatasetManager()
    
    # Load and prepare data
    logger.info("Preparing dataset...")
    dataset_path = dataset_manager.download_imdb_dataset()
    review_data = dataset_manager.process_imdb_reviews(dataset_path)
    
    # Sample subset for faster training (adjust as needed)
    sample_size = min(5000, len(review_data))
    training_texts = review_data['text'].head(sample_size).tolist()
    
    # Run evaluation
    evaluator = ModelEvaluator(model_configs, dataset_manager)
    evaluator.run_comparative_training(training_texts, epochs=10)
    
    # Generate comparison visualizations
    evaluator.visualize_training_comparison()
    evaluator.print_architecture_summary()


if __name__ == "__main__":
    main()