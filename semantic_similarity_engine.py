#!/usr/bin/env python3
"""
Advanced Semantic Similarity Engine
Comprehensive framework for measuring text similarity using modern NLP techniques
"""

import tensorflow as tf
from tensorflow.keras import layers, Model, optimizers, losses, callbacks
import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple, List, Optional, Union, Dict, Any, Callable
from dataclasses import dataclass
import logging
import time
import seaborn as sns
import re
from collections import Counter
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


@dataclass
class SimilarityConfig:
    """Configuration for semantic similarity models"""
    vocab_size: int = 10000
    max_sequence_length: int = 128
    embedding_dim: int = 256
    hidden_dim: int = 512
    num_attention_heads: int = 8
    num_transformer_layers: int = 4
    batch_size: int = 64
    epochs: int = 50
    learning_rate: float = 1e-3
    dropout_rate: float = 0.1
    margin: float = 0.5  # For triplet loss
    temperature: float = 0.07  # For contrastive learning


class SentenceTransformer(layers.Layer):
    """Transformer-based sentence encoder"""
    
    def __init__(self, vocab_size: int, embedding_dim: int, 
                 num_heads: int, num_layers: int, dropout_rate: float = 0.1, **kwargs):
        super().__init__(**kwargs)
        
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        
        # Embedding layers
        self.token_embedding = layers.Embedding(vocab_size, embedding_dim, mask_zero=True)
        self.position_embedding = layers.Embedding(1000, embedding_dim)  # Max 1000 positions
        
        # Transformer layers
        self.transformer_layers = []
        for i in range(num_layers):
            self.transformer_layers.append(
                layers.MultiHeadAttention(num_heads, embedding_dim // num_heads, dropout=dropout_rate)
            )
            self.transformer_layers.append(
                layers.LayerNormalization(epsilon=1e-6)
            )
            self.transformer_layers.append(
                layers.Dense(embedding_dim * 4, activation='relu')
            )
            self.transformer_layers.append(
                layers.Dense(embedding_dim)
            )
            self.transformer_layers.append(
                layers.Dropout(dropout_rate)
            )
            self.transformer_layers.append(
                layers.LayerNormalization(epsilon=1e-6)
            )
        
        self.pooling_layer = layers.GlobalAveragePooling1D()
        self.final_dense = layers.Dense(embedding_dim, activation='tanh')
    
    def call(self, inputs, training=None):
        seq_length = tf.shape(inputs)[1]
        
        # Token embeddings
        token_embeddings = self.token_embedding(inputs)
        
        # Position embeddings
        positions = tf.range(start=0, limit=seq_length, delta=1)
        position_embeddings = self.position_embedding(positions)
        
        # Add embeddings
        x = token_embeddings + position_embeddings
        
        # Apply transformer layers
        for i in range(0, len(self.transformer_layers), 6):
            # Multi-head attention
            attention_output = self.transformer_layers[i](x, x, training=training)
            x = self.transformer_layers[i + 1](x + attention_output)
            
            # Feed-forward
            ff_output = self.transformer_layers[i + 2](x)
            ff_output = self.transformer_layers[i + 3](ff_output)
            ff_output = self.transformer_layers[i + 4](ff_output, training=training)
            x = self.transformer_layers[i + 5](x + ff_output)
        
        # Pooling and final projection
        pooled = self.pooling_layer(x)
        output = self.final_dense(pooled)
        
        return output


class SiameseNetwork(layers.Layer):
    """Siamese network for learning similarity representations"""
    
    def __init__(self, sentence_encoder: layers.Layer, **kwargs):
        super().__init__(**kwargs)
        self.sentence_encoder = sentence_encoder
        
    def call(self, inputs):
        sentence1, sentence2 = inputs
        
        # Encode both sentences using shared encoder
        encoding1 = self.sentence_encoder(sentence1)
        encoding2 = self.sentence_encoder(sentence2)
        
        return encoding1, encoding2


class ContrastiveLoss(losses.Loss):
    """Contrastive loss for siamese networks"""
    
    def __init__(self, margin: float = 1.0, **kwargs):
        super().__init__(**kwargs)
        self.margin = margin
    
    def call(self, y_true, y_pred):
        # y_pred contains [encoding1, encoding2]
        encoding1, encoding2 = y_pred
        
        # Compute euclidean distance
        distance = tf.sqrt(tf.reduce_sum(tf.square(encoding1 - encoding2), axis=1))
        
        # Convert labels to float
        y_true = tf.cast(y_true, tf.float32)
        
        # Contrastive loss
        loss = y_true * tf.square(distance) + (1 - y_true) * tf.square(tf.maximum(self.margin - distance, 0))
        
        return tf.reduce_mean(loss)


class TripletLoss(losses.Loss):
    """Triplet loss for learning similarity embeddings"""
    
    def __init__(self, margin: float = 0.5, **kwargs):
        super().__init__(**kwargs)
        self.margin = margin
    
    def call(self, y_true, y_pred):
        # y_pred contains [anchor, positive, negative]
        anchor, positive, negative = y_pred
        
        # Compute distances
        pos_dist = tf.reduce_sum(tf.square(anchor - positive), axis=1)
        neg_dist = tf.reduce_sum(tf.square(anchor - negative), axis=1)
        
        # Triplet loss
        loss = tf.maximum(0.0, pos_dist - neg_dist + self.margin)
        
        return tf.reduce_mean(loss)


class SemanticSimilarityModels:
    """Collection of semantic similarity models"""
    
    @staticmethod
    def build_siamese_transformer(config: SimilarityConfig) -> Model:
        """Build Siamese network with transformer encoder"""
        
        # Inputs
        input1 = layers.Input(shape=(config.max_sequence_length,), name='sentence1')
        input2 = layers.Input(shape=(config.max_sequence_length,), name='sentence2')
        
        # Sentence encoder
        sentence_encoder = SentenceTransformer(
            config.vocab_size, config.embedding_dim,
            config.num_attention_heads, config.num_transformer_layers,
            config.dropout_rate
        )
        
        # Siamese network
        siamese = SiameseNetwork(sentence_encoder)
        encoding1, encoding2 = siamese([input1, input2])
        
        # Similarity computation
        cosine_similarity = layers.Dot(axes=1, normalize=True)([encoding1, encoding2])
        euclidean_distance = layers.Lambda(
            lambda x: tf.sqrt(tf.reduce_sum(tf.square(x[0] - x[1]), axis=1, keepdims=True))
        )([encoding1, encoding2])
        
        # Combine similarity measures
        combined_similarity = layers.Concatenate()([
            tf.expand_dims(cosine_similarity, axis=1),
            euclidean_distance
        ])
        
        # Final prediction
        similarity_score = layers.Dense(1, activation='sigmoid', name='similarity')(combined_similarity)
        
        model = Model(
            inputs=[input1, input2],
            outputs=similarity_score,
            name='SiameseTransformer'
        )
        
        return model
    
    @staticmethod
    def build_lstm_siamese(config: SimilarityConfig) -> Model:
        """Build Siamese network with LSTM encoder"""
        
        # Inputs
        input1 = layers.Input(shape=(config.max_sequence_length,), name='sentence1')
        input2 = layers.Input(shape=(config.max_sequence_length,), name='sentence2')
        
        # Shared embedding layer
        embedding_layer = layers.Embedding(
            config.vocab_size, config.embedding_dim, 
            mask_zero=True, name='embedding'
        )
        
        # Shared LSTM encoder
        lstm_encoder = layers.Bidirectional(
            layers.LSTM(config.hidden_dim // 2, dropout=config.dropout_rate),
            name='lstm_encoder'
        )
        
        # Process both sentences
        embedded1 = embedding_layer(input1)
        embedded2 = embedding_layer(input2)
        
        encoded1 = lstm_encoder(embedded1)
        encoded2 = lstm_encoder(embedded2)
        
        # Compute similarity features
        absolute_diff = layers.Lambda(lambda x: tf.abs(x[0] - x[1]))([encoded1, encoded2])
        element_wise_product = layers.Multiply()([encoded1, encoded2])
        
        # Concatenate features
        similarity_features = layers.Concatenate()([
            encoded1, encoded2, absolute_diff, element_wise_product
        ])
        
        # Classification layers
        x = layers.Dense(256, activation='relu', name='dense1')(similarity_features)
        x = layers.Dropout(config.dropout_rate, name='dropout1')(x)
        x = layers.Dense(128, activation='relu', name='dense2')(x)
        x = layers.Dropout(config.dropout_rate, name='dropout2')(x)
        
        similarity_score = layers.Dense(1, activation='sigmoid', name='similarity')(x)
        
        model = Model(
            inputs=[input1, input2],
            outputs=similarity_score,
            name='LSTMSiamese'
        )
        
        return model
    
    @staticmethod
    def build_cnn_siamese(config: SimilarityConfig) -> Model:
        """Build Siamese network with CNN encoder"""
        
        # Inputs
        input1 = layers.Input(shape=(config.max_sequence_length,), name='sentence1')
        input2 = layers.Input(shape=(config.max_sequence_length,), name='sentence2')
        
        # Shared embedding layer
        embedding_layer = layers.Embedding(
            config.vocab_size, config.embedding_dim, name='embedding'
        )
        
        # CNN encoder function
        def cnn_encoder(embedded_input):
            # Multiple filter sizes for n-gram features
            conv_outputs = []
            
            for filter_size in [3, 4, 5]:
                conv = layers.Conv1D(
                    128, filter_size, activation='relu', padding='same'
                )(embedded_input)
                pool = layers.GlobalMaxPooling1D()(conv)
                conv_outputs.append(pool)
            
            # Concatenate all conv outputs
            concatenated = layers.Concatenate()(conv_outputs)
            
            # Additional dense layer
            encoded = layers.Dense(config.embedding_dim, activation='relu')(concatenated)
            
            return encoded
        
        # Process both sentences
        embedded1 = embedding_layer(input1)
        embedded2 = embedding_layer(input2)
        
        encoded1 = cnn_encoder(embedded1)
        encoded2 = cnn_encoder(embedded2)
        
        # Compute similarity
        cosine_sim = layers.Dot(axes=1, normalize=True)([encoded1, encoded2])
        manhattan_dist = layers.Lambda(
            lambda x: tf.reduce_sum(tf.abs(x[0] - x[1]), axis=1, keepdims=True)
        )([encoded1, encoded2])
        
        # Combine similarity measures
        similarity_features = layers.Concatenate()([
            tf.expand_dims(cosine_sim, axis=1),
            manhattan_dist
        ])
        
        # Final prediction
        similarity_score = layers.Dense(1, activation='sigmoid', name='similarity')(similarity_features)
        
        model = Model(
            inputs=[input1, input2],
            outputs=similarity_score,
            name='CNNSiamese'
        )
        
        return model
    
    @staticmethod
    def build_universal_sentence_encoder(config: SimilarityConfig) -> Model:
        """Build Universal Sentence Encoder style model"""
        
        input_text = layers.Input(shape=(config.max_sequence_length,), name='text_input')
        
        # Embedding
        embedding = layers.Embedding(
            config.vocab_size, config.embedding_dim, mask_zero=True
        )(input_text)
        
        # Multi-scale CNN features
        cnn_features = []
        
        for kernel_size in [1, 2, 3, 5]:
            conv = layers.Conv1D(
                64, kernel_size, activation='relu', padding='same'
            )(embedding)
            pool = layers.GlobalMaxPooling1D()(conv)
            cnn_features.append(pool)
        
        # LSTM features
        lstm_forward = layers.LSTM(128, return_sequences=False)(embedding)
        lstm_backward = layers.LSTM(128, return_sequences=False, go_backwards=True)(embedding)
        
        # Combine all features
        all_features = layers.Concatenate()(cnn_features + [lstm_forward, lstm_backward])
        
        # Project to final embedding dimension
        sentence_embedding = layers.Dense(
            config.embedding_dim, activation='tanh', name='sentence_embedding'
        )(all_features)
        
        # L2 normalize
        normalized_embedding = layers.Lambda(
            lambda x: tf.nn.l2_normalize(x, axis=1)
        )(sentence_embedding)
        
        model = Model(
            inputs=input_text,
            outputs=normalized_embedding,
            name='UniversalSentenceEncoder'
        )
        
        return model


class TextSimilarityProcessor:
    """Text processing utilities for similarity tasks"""
    
    def __init__(self, vocab_size: int = 10000):
        self.vocab_size = vocab_size
        self.word_to_idx = {}
        self.idx_to_word = {}
    
    def clean_text(self, text: str) -> str:
        """Clean and normalize text"""
        # Convert to lowercase
        text = text.lower()
        
        # Remove extra whitespace
        text = re.sub(r'\\s+', ' ', text)
        
        # Remove special characters but keep basic punctuation
        text = re.sub(r'[^a-zA-Z0-9\\s.,!?;:]', '', text)
        
        return text.strip()
    
    def build_vocabulary(self, texts: List[str]) -> Dict[str, int]:
        """Build vocabulary from texts"""
        logger.info("Building vocabulary for similarity tasks...")
        
        # Clean and tokenize all texts
        all_words = []
        for text in texts:
            clean_text = self.clean_text(text)
            words = clean_text.split()
            all_words.extend(words)
        
        # Count word frequencies
        word_counts = Counter(all_words)
        most_common = word_counts.most_common(self.vocab_size - 2)  # Reserve special tokens
        
        # Build vocabulary
        self.word_to_idx = {
            '<PAD>': 0,
            '<UNK>': 1
        }
        
        for word, _ in most_common:
            self.word_to_idx[word] = len(self.word_to_idx)
        
        self.idx_to_word = {idx: word for word, idx in self.word_to_idx.items()}
        
        logger.info(f"Vocabulary built with {len(self.word_to_idx)} tokens")
        return self.word_to_idx
    
    def text_to_sequence(self, text: str, max_length: int) -> np.ndarray:
        """Convert text to sequence of token IDs"""
        clean_text = self.clean_text(text)
        words = clean_text.split()
        
        sequence = []
        for word in words:
            if word in self.word_to_idx:
                sequence.append(self.word_to_idx[word])
            else:
                sequence.append(self.word_to_idx['<UNK>'])
        
        # Pad or truncate
        if len(sequence) < max_length:
            sequence.extend([self.word_to_idx['<PAD>']] * (max_length - len(sequence)))
        else:
            sequence = sequence[:max_length]
        
        return np.array(sequence, dtype=np.int32)


class SimilarityTrainer:
    """Training pipeline for semantic similarity models"""
    
    def __init__(self, config: SimilarityConfig):
        self.config = config
        self.processor = TextSimilarityProcessor(config.vocab_size)
        self.models = {}
        self.histories = {}
        self.encoders = {}
    
    def train_siamese_model(self, model_name: str, model: Model,
                           train_data: Tuple[np.ndarray, ...],
                           val_data: Tuple[np.ndarray, ...]) -> Dict[str, List[float]]:
        """Train a Siamese network model"""
        
        sentence1_train, sentence2_train, labels_train = train_data
        sentence1_val, sentence2_val, labels_val = val_data
        
        logger.info(f"Training {model_name}...")
        
        # Compile model
        model.compile(
            optimizer=optimizers.Adam(learning_rate=self.config.learning_rate),
            loss='binary_crossentropy',
            metrics=['accuracy', 'mae']
        )
        
        # Callbacks
        early_stopping = callbacks.EarlyStopping(
            monitor='val_accuracy', patience=10, restore_best_weights=True
        )
        lr_scheduler = callbacks.ReduceLROnPlateau(
            monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6
        )
        
        # Train model
        history = model.fit(
            [sentence1_train, sentence2_train], labels_train,
            batch_size=self.config.batch_size,
            epochs=self.config.epochs,
            validation_data=([sentence1_val, sentence2_val], labels_val),
            callbacks=[early_stopping, lr_scheduler],
            verbose=1
        )
        
        self.models[model_name] = model
        self.histories[model_name] = history.history
        
        return history.history
    
    def train_encoder_model(self, model_name: str, encoder: Model,
                          sentences: List[str]) -> Model:
        """Train a sentence encoder model"""
        
        logger.info(f"Training {model_name} encoder...")
        
        # For demonstration, we'll use a contrastive approach
        # In practice, you might use more sophisticated training
        
        # Build vocabulary
        self.processor.build_vocabulary(sentences)
        
        # Convert to sequences
        sequences = []
        for sentence in sentences:
            seq = self.processor.text_to_sequence(sentence, self.config.max_sequence_length)
            sequences.append(seq)
        
        sequences = np.array(sequences)
        
        # Create synthetic similarity pairs for training
        X1, X2, y = self.create_similarity_pairs(sequences)
        
        # Build a siamese network around the encoder
        input1 = layers.Input(shape=(self.config.max_sequence_length,))
        input2 = layers.Input(shape=(self.config.max_sequence_length,))
        
        encoding1 = encoder(input1)
        encoding2 = encoder(input2)
        
        # Similarity prediction
        cosine_sim = layers.Dot(axes=1, normalize=True)([encoding1, encoding2])
        similarity = layers.Lambda(lambda x: (x + 1) / 2)(cosine_sim)  # Scale to [0, 1]
        
        siamese_model = Model([input1, input2], similarity)
        siamese_model.compile(
            optimizer=optimizers.Adam(learning_rate=self.config.learning_rate),
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        
        # Train
        siamese_model.fit(
            [X1, X2], y,
            batch_size=self.config.batch_size,
            epochs=self.config.epochs // 2,  # Shorter training for encoder
            validation_split=0.2,
            verbose=1
        )
        
        self.encoders[model_name] = encoder
        return encoder
    
    def create_similarity_pairs(self, sequences: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Create pairs of sequences with similarity labels"""
        
        num_pairs = min(10000, len(sequences) * 2)  # Limit for demo
        
        X1, X2, y = [], [], []
        
        for _ in range(num_pairs):
            # Positive pairs (similar)
            if np.random.random() < 0.5:
                # Use same sentence or very similar indices
                idx1 = np.random.randint(len(sequences))
                idx2 = idx1  # Same sentence for perfect similarity
                
                # Add some noise occasionally
                if np.random.random() < 0.3 and len(sequences) > 1:
                    idx2 = (idx1 + np.random.randint(1, min(5, len(sequences)))) % len(sequences)
                
                X1.append(sequences[idx1])
                X2.append(sequences[idx2])
                y.append(1.0 if idx1 == idx2 else 0.7)  # High similarity
            
            # Negative pairs (dissimilar)
            else:
                idx1 = np.random.randint(len(sequences))
                idx2 = np.random.randint(len(sequences))
                
                # Ensure they're different
                while idx2 == idx1 and len(sequences) > 1:
                    idx2 = np.random.randint(len(sequences))
                
                X1.append(sequences[idx1])
                X2.append(sequences[idx2])
                y.append(0.1)  # Low similarity
        
        return np.array(X1), np.array(X2), np.array(y)
    
    def evaluate_similarity_models(self, test_data: Tuple[np.ndarray, ...]) -> Dict[str, Dict[str, float]]:
        """Evaluate similarity models"""
        
        sentence1_test, sentence2_test, labels_test = test_data
        results = {}
        
        for model_name, model in self.models.items():
            logger.info(f"Evaluating {model_name}...")
            
            # Predict similarities
            predictions = model.predict(
                [sentence1_test, sentence2_test], batch_size=self.config.batch_size
            )
            predictions = predictions.flatten()
            
            # Binary classification metrics
            binary_predictions = (predictions > 0.5).astype(int)
            binary_labels = (labels_test > 0.5).astype(int)
            
            accuracy = np.mean(binary_predictions == binary_labels)
            
            # Regression metrics
            mae = np.mean(np.abs(predictions - labels_test))
            mse = np.mean((predictions - labels_test) ** 2)
            
            # Correlation
            correlation = np.corrcoef(predictions, labels_test)[0, 1]
            
            results[model_name] = {
                'accuracy': accuracy,
                'mae': mae,
                'mse': mse,
                'correlation': correlation if not np.isnan(correlation) else 0.0
            }
            
            logger.info(f"{model_name} - Accuracy: {accuracy:.4f}, MAE: {mae:.4f}, Corr: {correlation:.4f}")
        
        return results
    
    def visualize_embeddings(self, model_name: str, sentences: List[str], 
                           max_sentences: int = 100):
        """Visualize sentence embeddings using t-SNE"""
        
        if model_name not in self.encoders:
            logger.warning(f"No encoder found for {model_name}")
            return
        
        encoder = self.encoders[model_name]
        
        # Limit number of sentences for visualization
        viz_sentences = sentences[:max_sentences]
        
        # Convert to sequences
        sequences = []
        for sentence in viz_sentences:
            seq = self.processor.text_to_sequence(sentence, self.config.max_sequence_length)
            sequences.append(seq)
        
        sequences = np.array(sequences)
        
        # Get embeddings
        embeddings = encoder.predict(sequences, batch_size=self.config.batch_size)
        
        # Apply t-SNE
        tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, len(embeddings)//4))
        embeddings_2d = tsne.fit_transform(embeddings)
        
        # Plot
        plt.figure(figsize=(12, 8))
        
        # Create color map based on sentence length
        sentence_lengths = [len(sentence.split()) for sentence in viz_sentences]
        scatter = plt.scatter(embeddings_2d[:, 0], embeddings_2d[:, 1], 
                            c=sentence_lengths, cmap='viridis', alpha=0.7)
        
        plt.colorbar(scatter, label='Sentence Length')
        plt.title(f'{model_name} Sentence Embeddings (t-SNE)', fontsize=14, fontweight='bold')
        plt.xlabel('t-SNE Dimension 1')
        plt.ylabel('t-SNE Dimension 2')
        
        # Add some sentence labels
        for i in range(min(10, len(viz_sentences))):
            plt.annotate(viz_sentences[i][:30] + '...', 
                        (embeddings_2d[i, 0], embeddings_2d[i, 1]),
                        fontsize=8, alpha=0.7)
        
        plt.tight_layout()
        plt.show()
        
        return embeddings_2d


def create_synthetic_similarity_dataset(num_pairs: int = 5000) -> Tuple[List[str], List[str], List[float]]:
    """Create synthetic text similarity dataset"""
    
    # Base sentences with variations
    base_sentences = [
        "The weather is really nice today",
        "I love reading books in the evening",
        "Programming can be challenging but rewarding",
        "Music helps me relax after work",
        "Travel broadens your perspective on life",
        "Exercise is important for good health",
        "Technology is changing our world rapidly",
        "Learning new languages opens many doors",
        "Good food brings people together",
        "Nature has incredible healing power"
    ]
    
    # Variation templates
    variations = [
        lambda s: s,  # Original
        lambda s: s.replace("really", "very"),
        lambda s: s.replace("nice", "beautiful"),
        lambda s: s.replace("today", "right now"),
        lambda s: s.replace("love", "enjoy"),
        lambda s: s.replace("challenging", "difficult"),
        lambda s: s.replace("important", "crucial"),
        lambda s: s.replace("incredible", "amazing"),
    ]
    
    sentence1_list = []
    sentence2_list = []
    similarity_scores = []
    
    for _ in range(num_pairs):
        if np.random.random() < 0.4:  # High similarity pairs
            base_idx = np.random.randint(len(base_sentences))
            base_sentence = base_sentences[base_idx]
            
            # Apply variations
            var1_idx = np.random.randint(len(variations))
            var2_idx = np.random.randint(len(variations))
            
            sent1 = variations[var1_idx](base_sentence)
            sent2 = variations[var2_idx](base_sentence)
            
            # Score based on variation difference
            if var1_idx == var2_idx:
                score = 1.0  # Identical
            else:
                score = np.random.uniform(0.7, 0.95)  # High similarity
            
        elif np.random.random() < 0.3:  # Medium similarity pairs
            # Different base sentences but related
            idx1 = np.random.randint(len(base_sentences))
            idx2 = np.random.randint(len(base_sentences))
            
            while idx2 == idx1:
                idx2 = np.random.randint(len(base_sentences))
            
            sent1 = base_sentences[idx1]
            sent2 = base_sentences[idx2]
            
            score = np.random.uniform(0.3, 0.6)  # Medium similarity
            
        else:  # Low similarity pairs
            # Completely different sentences
            sent1 = np.random.choice(base_sentences)
            
            # Create a very different sentence
            different_words = ["quantum", "physics", "mathematics", "algorithm", "database", 
                             "architecture", "philosophy", "economics", "psychology", "biology"]
            
            sent2 = f"The study of {np.random.choice(different_words)} requires dedication and patience"
            
            score = np.random.uniform(0.0, 0.3)  # Low similarity
        
        sentence1_list.append(sent1)
        sentence2_list.append(sent2)
        similarity_scores.append(score)
    
    return sentence1_list, sentence2_list, similarity_scores


def main():
    """Execute comprehensive semantic similarity experiment"""
    print("=== Advanced Semantic Similarity Engine ===\\n")
    
    # Configuration
    config = SimilarityConfig(
        vocab_size=5000,   # Reduced for demo
        max_sequence_length=64,  # Reduced for demo
        embedding_dim=128,   # Reduced for demo
        hidden_dim=256,      # Reduced for demo
        num_attention_heads=4,  # Reduced for demo
        num_transformer_layers=2, # Reduced for demo
        batch_size=32,       # Reduced for demo
        epochs=20,           # Reduced for demo
        learning_rate=1e-3,
        dropout_rate=0.1,
        margin=0.5,
        temperature=0.07
    )
    
    # Create synthetic dataset
    logger.info("Creating synthetic similarity dataset...")
    sentence1_list, sentence2_list, similarity_scores = create_synthetic_similarity_dataset(2000)  # Reduced for demo
    
    # Initialize trainer
    trainer = SimilarityTrainer(config)
    
    # Build vocabulary
    all_sentences = sentence1_list + sentence2_list
    trainer.processor.build_vocabulary(all_sentences)
    
    # Convert to sequences
    sentence1_sequences = []
    sentence2_sequences = []
    
    for sent1, sent2 in zip(sentence1_list, sentence2_list):
        seq1 = trainer.processor.text_to_sequence(sent1, config.max_sequence_length)
        seq2 = trainer.processor.text_to_sequence(sent2, config.max_sequence_length)
        sentence1_sequences.append(seq1)
        sentence2_sequences.append(seq2)
    
    sentence1_sequences = np.array(sentence1_sequences)
    sentence2_sequences = np.array(sentence2_sequences)
    similarity_scores = np.array(similarity_scores)
    
    # Split data
    split_idx = int(0.8 * len(sentence1_sequences))
    val_split_idx = int(0.9 * len(sentence1_sequences))
    
    train_data = (sentence1_sequences[:split_idx], sentence2_sequences[:split_idx], similarity_scores[:split_idx])
    val_data = (sentence1_sequences[split_idx:val_split_idx], sentence2_sequences[split_idx:val_split_idx], 
               similarity_scores[split_idx:val_split_idx])
    test_data = (sentence1_sequences[val_split_idx:], sentence2_sequences[val_split_idx:], 
                similarity_scores[val_split_idx:])
    
    logger.info(f"Data split: Train={len(train_data[0])}, Val={len(val_data[0])}, Test={len(test_data[0])}")
    
    # Build and train models
    models_to_train = {
        'Transformer-Siamese': SemanticSimilarityModels.build_siamese_transformer(config),
        'LSTM-Siamese': SemanticSimilarityModels.build_lstm_siamese(config),
        'CNN-Siamese': SemanticSimilarityModels.build_cnn_siamese(config)
    }
    
    # Train models
    for name, model in models_to_train.items():
        logger.info(f"\\n=== Training {name} ===")
        logger.info(f"Parameters: {model.count_params():,}")
        
        trainer.train_siamese_model(name, model, train_data, val_data)
    
    # Train sentence encoders
    logger.info("\\n=== Training Sentence Encoders ===")
    universal_encoder = SemanticSimilarityModels.build_universal_sentence_encoder(config)
    trainer.train_encoder_model('Universal-Encoder', universal_encoder, all_sentences[:500])  # Reduced for demo
    
    # Evaluate models
    logger.info("\\n=== Model Evaluation ===")
    results = trainer.evaluate_similarity_models(test_data)
    
    # Visualization
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # Training accuracy comparison
    for name, history in trainer.histories.items():
        if 'accuracy' in history:
            axes[0, 0].plot(history['accuracy'], label=name, linewidth=2)
    axes[0, 0].set_title('Training Accuracy', fontsize=14, fontweight='bold')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Accuracy')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Validation accuracy comparison
    for name, history in trainer.histories.items():
        if 'val_accuracy' in history:
            axes[0, 1].plot(history['val_accuracy'], label=name, linewidth=2)
    axes[0, 1].set_title('Validation Accuracy', fontsize=14, fontweight='bold')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Accuracy')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Training loss comparison
    for name, history in trainer.histories.items():
        if 'loss' in history:
            axes[0, 2].plot(history['loss'], label=name, linewidth=2)
    axes[0, 2].set_title('Training Loss', fontsize=14, fontweight='bold')
    axes[0, 2].set_xlabel('Epoch')
    axes[0, 2].set_ylabel('Loss')
    axes[0, 2].legend()
    axes[0, 2].grid(True, alpha=0.3)
    
    # Model performance comparison
    model_names = list(results.keys())
    accuracies = [results[name]['accuracy'] for name in model_names]
    correlations = [results[name]['correlation'] for name in model_names]
    
    x_pos = np.arange(len(model_names))
    width = 0.35
    
    bars1 = axes[1, 0].bar(x_pos - width/2, accuracies, width, 
                          label='Accuracy', alpha=0.8, color='blue')
    bars2 = axes[1, 0].bar(x_pos + width/2, correlations, width, 
                          label='Correlation', alpha=0.8, color='red')
    
    axes[1, 0].set_title('Model Performance', fontsize=14, fontweight='bold')
    axes[1, 0].set_xlabel('Models')
    axes[1, 0].set_ylabel('Score')
    axes[1, 0].set_xticks(x_pos)
    axes[1, 0].set_xticklabels(model_names, rotation=45, ha='right')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # Add value labels
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            axes[1, 0].annotate(f'{height:.3f}',
                               xy=(bar.get_x() + bar.get_width() / 2, height),
                               xytext=(0, 3), textcoords="offset points",
                               ha='center', va='bottom', fontsize=8)
    
    # Model complexity comparison
    param_counts = []
    for name in model_names:
        model = trainer.models[name]
        param_counts.append(model.count_params() / 1e6)
    
    bars = axes[1, 1].bar(model_names, param_counts, alpha=0.7, 
                         color=['green', 'orange', 'purple'])
    axes[1, 1].set_title('Model Complexity', fontsize=14, fontweight='bold')
    axes[1, 1].set_xlabel('Models')
    axes[1, 1].set_ylabel('Parameters (Millions)')
    axes[1, 1].tick_params(axis='x', rotation=45)
    axes[1, 1].grid(True, alpha=0.3)
    
    for bar, value in zip(bars, param_counts):
        axes[1, 1].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.01,
                       f'{value:.2f}M', ha='center', va='bottom', fontweight='bold')
    
    # Error analysis
    mae_scores = [results[name]['mae'] for name in model_names]
    mse_scores = [results[name]['mse'] for name in model_names]
    
    x_pos = np.arange(len(model_names))
    width = 0.35
    
    axes[1, 2].bar(x_pos - width/2, mae_scores, width, 
                  label='MAE', alpha=0.8, color='cyan')
    axes[1, 2].bar(x_pos + width/2, mse_scores, width, 
                  label='MSE', alpha=0.8, color='magenta')
    
    axes[1, 2].set_title('Error Metrics', fontsize=14, fontweight='bold')
    axes[1, 2].set_xlabel('Models')
    axes[1, 2].set_ylabel('Error')
    axes[1, 2].set_xticks(x_pos)
    axes[1, 2].set_xticklabels(model_names, rotation=45, ha='right')
    axes[1, 2].legend()
    axes[1, 2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    # Visualize embeddings if encoder available
    if 'Universal-Encoder' in trainer.encoders:
        logger.info("\\n=== Visualizing Sentence Embeddings ===")
        trainer.visualize_embeddings('Universal-Encoder', all_sentences[:50])  # Reduced for demo
    
    # Print detailed results
    logger.info("\\n=== Detailed Results ===")
    for name, metrics in results.items():
        logger.info(f"\\n{name}:")
        logger.info(f"  Accuracy: {metrics['accuracy']:.4f}")
        logger.info(f"  MAE: {metrics['mae']:.4f}")
        logger.info(f"  MSE: {metrics['mse']:.4f}")
        logger.info(f"  Correlation: {metrics['correlation']:.4f}")
        logger.info(f"  Parameters: {trainer.models[name].count_params():,}")
    
    # Model architecture summary
    logger.info("\\n=== Model Architecture Summary ===")
    logger.info("\\nTransformer-Siamese Model:")
    trainer.models['Transformer-Siamese'].summary(line_length=100)
    
    logger.info("\\n=== Configuration ===")
    logger.info(f"Vocabulary size: {config.vocab_size}")
    logger.info(f"Max sequence length: {config.max_sequence_length}")
    logger.info(f"Embedding dimension: {config.embedding_dim}")
    logger.info(f"Transformer layers: {config.num_transformer_layers}")
    logger.info(f"Attention heads: {config.num_attention_heads}")


if __name__ == "__main__":
    main()