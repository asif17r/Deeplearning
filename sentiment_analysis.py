#!/usr/bin/env python3
"""
Advanced Sentiment Analysis Suite
Comprehensive NLP framework with modern transformers and attention mechanisms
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
import pickle
from collections import Counter
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


@dataclass
class SentimentConfig:
    """Configuration for sentiment analysis models"""
    vocab_size: int = 10000
    max_sequence_length: int = 256
    embedding_dim: int = 128
    num_classes: int = 3  # negative, neutral, positive
    batch_size: int = 64
    epochs: int = 50
    learning_rate: float = 1e-3
    dropout_rate: float = 0.3
    use_pretrained_embeddings: bool = True
    use_attention: bool = True
    use_transformers: bool = True
    transformer_layers: int = 4
    num_heads: int = 8
    feed_forward_dim: int = 512


class PositionalEncoding(layers.Layer):
    """Sinusoidal positional encoding for transformers"""
    
    def __init__(self, max_length: int, embedding_dim: int, **kwargs):
        super().__init__(**kwargs)
        self.max_length = max_length
        self.embedding_dim = embedding_dim
        
        # Pre-compute positional encodings
        self.pos_encoding = self.create_positional_encoding()
    
    def create_positional_encoding(self):
        """Create sinusoidal positional encodings"""
        positions = np.arange(self.max_length)[:, np.newaxis]
        dimensions = np.arange(self.embedding_dim)[np.newaxis, :]
        
        # Apply sin to even dimensions, cos to odd dimensions
        angle_rads = positions / np.power(10000, (2 * (dimensions // 2)) / np.float32(self.embedding_dim))
        
        sines = np.sin(angle_rads[:, 0::2])
        cosines = np.cos(angle_rads[:, 1::2])
        
        pos_encoding = np.zeros((self.max_length, self.embedding_dim))
        pos_encoding[:, 0::2] = sines
        pos_encoding[:, 1::2] = cosines
        
        return tf.constant(pos_encoding, dtype=tf.float32)
    
    def call(self, inputs):
        seq_length = tf.shape(inputs)[1]
        
        # Add positional encoding to embeddings
        return inputs + self.pos_encoding[:seq_length, :]


class MultiHeadSelfAttention(layers.Layer):
    """Multi-head self-attention mechanism"""
    
    def __init__(self, embedding_dim: int, num_heads: int, **kwargs):
        super().__init__(**kwargs)
        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        self.head_dim = embedding_dim // num_heads
        
        assert embedding_dim % num_heads == 0, "Embedding dim must be divisible by num_heads"
        
        self.query_dense = layers.Dense(embedding_dim, name='query')
        self.key_dense = layers.Dense(embedding_dim, name='key')
        self.value_dense = layers.Dense(embedding_dim, name='value')
        
        self.combine_heads = layers.Dense(embedding_dim, name='combine')
        
    def attention(self, query, key, value, mask=None):
        """Scaled dot-product attention"""
        
        # Calculate attention scores
        score = tf.matmul(query, key, transpose_b=True)
        
        # Scale by sqrt(head_dim)
        scaled_score = score / tf.math.sqrt(tf.cast(self.head_dim, tf.float32))
        
        # Apply mask if provided
        if mask is not None:
            scaled_score += (mask * -1e9)
        
        # Softmax
        attention_weights = tf.nn.softmax(scaled_score, axis=-1)
        
        # Apply attention to values
        output = tf.matmul(attention_weights, value)
        
        return output, attention_weights
    
    def separate_heads(self, x, batch_size):
        """Split the last dimension into (num_heads, head_dim)"""
        x = tf.reshape(x, (batch_size, -1, self.num_heads, self.head_dim))
        return tf.transpose(x, perm=[0, 2, 1, 3])
    
    def call(self, inputs, mask=None):
        batch_size = tf.shape(inputs)[0]
        
        # Generate Q, K, V
        query = self.query_dense(inputs)
        key = self.key_dense(inputs)
        value = self.value_dense(inputs)
        
        # Separate heads
        query = self.separate_heads(query, batch_size)
        key = self.separate_heads(key, batch_size)
        value = self.separate_heads(value, batch_size)
        
        # Apply attention
        attention_output, attention_weights = self.attention(query, key, value, mask)
        
        # Concatenate heads
        attention_output = tf.transpose(attention_output, perm=[0, 2, 1, 3])
        concat_attention = tf.reshape(
            attention_output, (batch_size, -1, self.embedding_dim)
        )
        
        # Final linear projection
        output = self.combine_heads(concat_attention)
        
        return output


class TransformerBlock(layers.Layer):
    """Transformer encoder block with self-attention and feed-forward layers"""
    
    def __init__(self, embedding_dim: int, num_heads: int, 
                 feed_forward_dim: int, dropout_rate: float = 0.1, **kwargs):
        super().__init__(**kwargs)
        
        self.attention = MultiHeadSelfAttention(embedding_dim, num_heads)
        self.feed_forward = tf.keras.Sequential([
            layers.Dense(feed_forward_dim, activation='relu'),
            layers.Dense(embedding_dim)
        ])
        
        self.layernorm1 = layers.LayerNormalization(epsilon=1e-6)
        self.layernorm2 = layers.LayerNormalization(epsilon=1e-6)
        
        self.dropout1 = layers.Dropout(dropout_rate)
        self.dropout2 = layers.Dropout(dropout_rate)
    
    def call(self, inputs, training=None, mask=None):
        # Self-attention with residual connection
        attention_output = self.attention(inputs, mask=mask)
        attention_output = self.dropout1(attention_output, training=training)
        out1 = self.layernorm1(inputs + attention_output)
        
        # Feed-forward with residual connection
        feed_forward_output = self.feed_forward(out1)
        feed_forward_output = self.dropout2(feed_forward_output, training=training)
        out2 = self.layernorm2(out1 + feed_forward_output)
        
        return out2


class BiLSTMAttention(layers.Layer):
    """Bidirectional LSTM with attention mechanism"""
    
    def __init__(self, units: int, dropout_rate: float = 0.3, **kwargs):
        super().__init__(**kwargs)
        self.units = units
        
        self.bilstm = layers.Bidirectional(
            layers.LSTM(units, return_sequences=True, dropout=dropout_rate),
            merge_mode='concat'
        )
        
        # Attention mechanism
        self.attention_dense = layers.Dense(1, activation='tanh')
        
    def call(self, inputs, mask=None):
        # BiLSTM encoding
        lstm_output = self.bilstm(inputs, mask=mask)
        
        # Attention weights
        attention_weights = self.attention_dense(lstm_output)
        attention_weights = tf.nn.softmax(attention_weights, axis=1)
        
        # Weighted sum
        context_vector = tf.reduce_sum(lstm_output * attention_weights, axis=1)
        
        return context_vector, attention_weights


class ConvolutionalNLP(layers.Layer):
    """CNN for text classification with multiple filter sizes"""
    
    def __init__(self, filter_sizes: List[int] = [3, 4, 5], 
                 num_filters: int = 128, dropout_rate: float = 0.5, **kwargs):
        super().__init__(**kwargs)
        
        self.filter_sizes = filter_sizes
        self.num_filters = num_filters
        
        # Conv layers for different n-grams
        self.conv_layers = []
        for filter_size in filter_sizes:
            conv = layers.Conv1D(
                num_filters, filter_size, 
                activation='relu', padding='valid'
            )
            self.conv_layers.append(conv)
        
        self.global_max_pools = [layers.GlobalMaxPooling1D() for _ in filter_sizes]
        self.dropout = layers.Dropout(dropout_rate)
    
    def call(self, inputs, training=None):
        # Apply different conv filters
        conv_outputs = []
        for conv_layer, pool_layer in zip(self.conv_layers, self.global_max_pools):
            conv_out = conv_layer(inputs)
            pooled = pool_layer(conv_out)
            conv_outputs.append(pooled)
        
        # Concatenate all features
        concatenated = layers.Concatenate()(conv_outputs)
        output = self.dropout(concatenated, training=training)
        
        return output


class HierarchicalAttention(layers.Layer):
    """Hierarchical attention mechanism for document-level classification"""
    
    def __init__(self, attention_dim: int = 128, **kwargs):
        super().__init__(**kwargs)
        self.attention_dim = attention_dim
        
        # Word-level attention
        self.word_attention = layers.Dense(attention_dim, activation='tanh')
        self.word_context = layers.Dense(1, use_bias=False)
        
        # Sentence-level LSTM
        self.sentence_lstm = layers.GRU(attention_dim, return_sequences=True)
        
        # Sentence-level attention
        self.sentence_attention = layers.Dense(attention_dim, activation='tanh')
        self.sentence_context = layers.Dense(1, use_bias=False)
    
    def word_attention_layer(self, inputs):
        """Apply word-level attention"""
        attention_weights = self.word_attention(inputs)
        attention_weights = self.word_context(attention_weights)
        attention_weights = tf.nn.softmax(attention_weights, axis=1)
        
        attended_words = tf.reduce_sum(inputs * attention_weights, axis=1)
        
        return attended_words, attention_weights
    
    def call(self, inputs):
        # Apply word-level attention to get sentence representations
        sentence_vectors, word_att_weights = self.word_attention_layer(inputs)
        
        # Apply sentence-level LSTM
        sentence_encoded = self.sentence_lstm(tf.expand_dims(sentence_vectors, axis=1))
        
        # Apply sentence-level attention
        sentence_attention = self.sentence_attention(sentence_encoded)
        sentence_attention = self.sentence_context(sentence_attention)
        sentence_attention = tf.nn.softmax(sentence_attention, axis=1)
        
        document_vector = tf.reduce_sum(sentence_encoded * sentence_attention, axis=1)
        
        return document_vector


class SentimentAnalysisModels:
    """Collection of sentiment analysis models"""
    
    @staticmethod
    def build_transformer_model(config: SentimentConfig) -> Model:
        """Build transformer-based sentiment classifier"""
        
        inputs = layers.Input(shape=(config.max_sequence_length,), name='text_input')
        
        # Embedding layer
        embedding = layers.Embedding(
            config.vocab_size, config.embedding_dim, 
            mask_zero=True, name='embedding'
        )(inputs)
        
        # Positional encoding
        embedding = PositionalEncoding(
            config.max_sequence_length, config.embedding_dim
        )(embedding)
        
        # Transformer blocks
        x = embedding
        for i in range(config.transformer_layers):
            x = TransformerBlock(
                config.embedding_dim, config.num_heads,
                config.feed_forward_dim, config.dropout_rate,
                name=f'transformer_block_{i}'
            )(x)
        
        # Global average pooling
        x = layers.GlobalAveragePooling1D()(x)
        
        # Classification head
        x = layers.Dense(256, activation='relu', name='dense1')(x)
        x = layers.Dropout(config.dropout_rate, name='dropout1')(x)
        x = layers.Dense(128, activation='relu', name='dense2')(x)
        x = layers.Dropout(config.dropout_rate, name='dropout2')(x)
        
        outputs = layers.Dense(config.num_classes, activation='softmax', name='predictions')(x)
        
        model = Model(inputs, outputs, name='TransformerSentiment')
        return model
    
    @staticmethod
    def build_bilstm_attention_model(config: SentimentConfig) -> Model:
        """Build BiLSTM with attention mechanism"""
        
        inputs = layers.Input(shape=(config.max_sequence_length,), name='text_input')
        
        # Embedding
        embedding = layers.Embedding(
            config.vocab_size, config.embedding_dim,
            mask_zero=True, name='embedding'
        )(inputs)
        
        # BiLSTM with attention
        context_vector, attention_weights = BiLSTMAttention(
            units=128, dropout_rate=config.dropout_rate, name='bilstm_attention'
        )(embedding)
        
        # Classification head
        x = layers.Dense(256, activation='relu', name='dense1')(context_vector)
        x = layers.Dropout(config.dropout_rate, name='dropout1')(x)
        x = layers.Dense(128, activation='relu', name='dense2')(x)
        x = layers.Dropout(config.dropout_rate, name='dropout2')(x)
        
        outputs = layers.Dense(config.num_classes, activation='softmax', name='predictions')(x)
        
        model = Model(inputs, outputs, name='BiLSTMAttention')
        return model
    
    @staticmethod
    def build_cnn_model(config: SentimentConfig) -> Model:
        """Build CNN-based sentiment classifier"""
        
        inputs = layers.Input(shape=(config.max_sequence_length,), name='text_input')
        
        # Embedding
        embedding = layers.Embedding(
            config.vocab_size, config.embedding_dim, name='embedding'
        )(inputs)
        
        # CNN with multiple filter sizes
        cnn_features = ConvolutionalNLP(
            filter_sizes=[3, 4, 5, 6], num_filters=128,
            dropout_rate=config.dropout_rate, name='conv_nlp'
        )(embedding)
        
        # Classification head
        x = layers.Dense(256, activation='relu', name='dense1')(cnn_features)
        x = layers.Dropout(config.dropout_rate, name='dropout1')(x)
        x = layers.Dense(128, activation='relu', name='dense2')(x)
        x = layers.Dropout(config.dropout_rate, name='dropout2')(x)
        
        outputs = layers.Dense(config.num_classes, activation='softmax', name='predictions')(x)
        
        model = Model(inputs, outputs, name='CNNSentiment')
        return model
    
    @staticmethod
    def build_hybrid_model(config: SentimentConfig) -> Model:
        """Build hybrid model combining CNN, LSTM, and Attention"""
        
        inputs = layers.Input(shape=(config.max_sequence_length,), name='text_input')
        
        # Embedding
        embedding = layers.Embedding(
            config.vocab_size, config.embedding_dim,
            mask_zero=True, name='embedding'
        )(inputs)
        
        # CNN branch
        cnn_features = ConvolutionalNLP(
            filter_sizes=[3, 4, 5], num_filters=64,
            dropout_rate=config.dropout_rate, name='cnn_branch'
        )(embedding)
        
        # LSTM branch
        lstm_context, _ = BiLSTMAttention(
            units=64, dropout_rate=config.dropout_rate, name='lstm_branch'
        )(embedding)
        
        # Combine features
        combined_features = layers.Concatenate(name='feature_fusion')([cnn_features, lstm_context])
        
        # Classification head
        x = layers.Dense(256, activation='relu', name='dense1')(combined_features)
        x = layers.Dropout(config.dropout_rate, name='dropout1')(x)
        x = layers.Dense(128, activation='relu', name='dense2')(x)
        x = layers.Dropout(config.dropout_rate, name='dropout2')(x)
        
        outputs = layers.Dense(config.num_classes, activation='softmax', name='predictions')(x)
        
        model = Model(inputs, outputs, name='HybridSentiment')
        return model


class TextPreprocessor:
    """Advanced text preprocessing for sentiment analysis"""
    
    def __init__(self, vocab_size: int = 10000, max_length: int = 256):
        self.vocab_size = vocab_size
        self.max_length = max_length
        self.tokenizer = None
        self.word_to_idx = {}
        self.idx_to_word = {}
    
    def clean_text(self, text: str) -> str:
        """Clean and normalize text"""
        # Convert to lowercase
        text = text.lower()
        
        # Remove special characters but keep basic punctuation
        text = re.sub(r'[^a-zA-Z0-9\\s.,!?;:]', '', text)
        
        # Remove multiple spaces
        text = re.sub(r'\\s+', ' ', text)
        
        # Remove leading/trailing spaces
        text = text.strip()
        
        return text
    
    def build_vocabulary(self, texts: List[str]) -> Dict[str, int]:
        """Build vocabulary from texts"""
        logger.info("Building vocabulary...")
        
        # Clean texts and tokenize
        cleaned_texts = [self.clean_text(text) for text in texts]
        all_words = []
        
        for text in cleaned_texts:
            words = text.split()
            all_words.extend(words)
        
        # Count word frequencies
        word_counts = Counter(all_words)
        
        # Create vocabulary with most frequent words
        vocab_words = word_counts.most_common(self.vocab_size - 2)  # Reserve 2 for special tokens
        
        # Build word mappings
        self.word_to_idx = {
            '<PAD>': 0,
            '<UNK>': 1
        }
        
        for word, _ in vocab_words:
            self.word_to_idx[word] = len(self.word_to_idx)
        
        self.idx_to_word = {idx: word for word, idx in self.word_to_idx.items()}
        
        logger.info(f"Vocabulary built with {len(self.word_to_idx)} tokens")
        
        return self.word_to_idx
    
    def texts_to_sequences(self, texts: List[str]) -> np.ndarray:
        """Convert texts to sequences of token IDs"""
        if not self.word_to_idx:
            raise ValueError("Vocabulary not built. Call build_vocabulary first.")
        
        sequences = []
        
        for text in texts:
            cleaned_text = self.clean_text(text)
            words = cleaned_text.split()
            
            # Convert words to indices
            sequence = []
            for word in words:
                if word in self.word_to_idx:
                    sequence.append(self.word_to_idx[word])
                else:
                    sequence.append(self.word_to_idx['<UNK>'])
            
            sequences.append(sequence)
        
        # Pad sequences
        padded_sequences = tf.keras.preprocessing.sequence.pad_sequences(
            sequences, maxlen=self.max_length, padding='post', truncating='post'
        )
        
        return padded_sequences


class SentimentAnalysisTrainer:
    """Comprehensive sentiment analysis training pipeline"""
    
    def __init__(self, config: SentimentConfig):
        self.config = config
        self.preprocessor = TextPreprocessor(config.vocab_size, config.max_sequence_length)
        self.models = {}
        self.histories = {}
        
    def train_model(self, model_name: str, model: Model, 
                   train_data: Tuple[np.ndarray, np.ndarray],
                   val_data: Tuple[np.ndarray, np.ndarray]) -> Dict[str, List[float]]:
        """Train a sentiment analysis model"""
        
        X_train, y_train = train_data
        X_val, y_val = val_data
        
        logger.info(f"Training {model_name}...")
        
        # Compile model
        model.compile(
            optimizer=optimizers.Adam(learning_rate=self.config.learning_rate),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy', 'sparse_categorical_crossentropy']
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
            X_train, y_train,
            batch_size=self.config.batch_size,
            epochs=self.config.epochs,
            validation_data=(X_val, y_val),
            callbacks=[early_stopping, lr_scheduler],
            verbose=1
        )
        
        self.models[model_name] = model
        self.histories[model_name] = history.history
        
        return history.history
    
    def evaluate_models(self, test_data: Tuple[np.ndarray, np.ndarray]) -> Dict[str, Dict[str, float]]:
        """Evaluate all trained models"""
        
        X_test, y_test = test_data
        results = {}
        
        for model_name, model in self.models.items():
            logger.info(f"Evaluating {model_name}...")
            
            # Predictions
            predictions = model.predict(X_test, batch_size=self.config.batch_size)
            predicted_classes = np.argmax(predictions, axis=1)
            
            # Metrics
            accuracy = np.mean(predicted_classes == y_test)
            
            # Per-class metrics
            from sklearn.metrics import classification_report, confusion_matrix
            
            report = classification_report(
                y_test, predicted_classes, 
                target_names=['Negative', 'Neutral', 'Positive'],
                output_dict=True
            )
            
            results[model_name] = {
                'accuracy': accuracy,
                'precision': report['weighted avg']['precision'],
                'recall': report['weighted avg']['recall'],
                'f1_score': report['weighted avg']['f1-score']
            }
            
            logger.info(f"{model_name} - Accuracy: {accuracy:.4f}, F1: {report['weighted avg']['f1-score']:.4f}")
        
        return results
    
    def analyze_attention(self, model: Model, texts: List[str], labels: List[int]):
        """Analyze attention weights for interpretability"""
        
        # Convert texts to sequences
        sequences = self.preprocessor.texts_to_sequences(texts)
        
        # Get attention weights (if model has attention)
        if hasattr(model, 'layers'):
            attention_layers = []
            for layer in model.layers:
                if isinstance(layer, (MultiHeadSelfAttention, BiLSTMAttention)):
                    attention_layers.append(layer)
            
            if attention_layers:
                logger.info(f"Found {len(attention_layers)} attention layers")
                
                # Create a model that outputs attention weights
                attention_outputs = []
                for layer in attention_layers:
                    attention_outputs.append(layer.output)
                
                attention_model = Model(model.input, attention_outputs + [model.output])
                
                # Get attention weights for sample texts
                results = attention_model.predict(sequences[:5])
                
                return results
        
        return None


def create_synthetic_sentiment_dataset(num_samples: int = 10000) -> Tuple[List[str], List[int]]:
    """Create synthetic sentiment analysis dataset"""
    
    # Positive words/phrases
    positive_words = [
        "excellent", "amazing", "wonderful", "fantastic", "great", "awesome",
        "brilliant", "outstanding", "superb", "perfect", "incredible", "magnificent",
        "love", "enjoy", "happy", "pleased", "satisfied", "delighted", "thrilled"
    ]
    
    # Negative words/phrases
    negative_words = [
        "terrible", "awful", "horrible", "bad", "worst", "disappointing",
        "useless", "pathetic", "disgusting", "hate", "annoying", "frustrating",
        "angry", "upset", "sad", "disappointed", "dissatisfied", "unhappy"
    ]
    
    # Neutral words/phrases
    neutral_words = [
        "okay", "fine", "average", "normal", "standard", "typical",
        "regular", "usual", "common", "ordinary", "fair", "decent",
        "reasonable", "acceptable", "moderate", "adequate"
    ]
    
    # Sentence templates
    templates = [
        "This product is {}.",
        "I think this is {} quality.",
        "The service was {} today.",
        "My experience was {}.",
        "Overall, it was {} for me.",
        "I would say this is {}.",
        "The quality seems {}.",
        "This feels {} to me.",
        "I find this {}.",
        "It appears to be {}."
    ]
    
    texts = []
    labels = []
    
    for i in range(num_samples):
        # Choose sentiment
        if i % 3 == 0:  # Positive
            word_list = positive_words
            label = 2
        elif i % 3 == 1:  # Negative
            word_list = negative_words
            label = 0
        else:  # Neutral
            word_list = neutral_words
            label = 1
        
        # Generate text
        template = np.random.choice(templates)
        words = np.random.choice(word_list, size=np.random.randint(1, 4))
        word_string = " and ".join(words)
        
        text = template.format(word_string)
        
        # Add some complexity
        if np.random.random() < 0.3:  # Add additional sentence
            additional_templates = [
                " It really made my day.",
                " I would recommend it.",
                " Not worth the money.",
                " Could be better.",
                " Nothing special about it.",
                " Exactly what I expected."
            ]
            if label == 2:  # Positive
                additional = np.random.choice(additional_templates[:2])
            elif label == 0:  # Negative
                additional = np.random.choice(additional_templates[2:4])
            else:  # Neutral
                additional = np.random.choice(additional_templates[4:])
            
            text += additional
        
        texts.append(text)
        labels.append(label)
    
    return texts, labels


def main():
    """Execute comprehensive sentiment analysis experiment"""
    print("=== Advanced Sentiment Analysis Suite ===\\n")
    
    # Configuration
    config = SentimentConfig(
        vocab_size=5000,  # Reduced for demo
        max_sequence_length=128,
        embedding_dim=128,
        num_classes=3,
        batch_size=32,  # Reduced for demo
        epochs=15,      # Reduced for demo
        learning_rate=1e-3,
        dropout_rate=0.3,
        use_pretrained_embeddings=False,
        use_attention=True,
        use_transformers=True,
        transformer_layers=2,  # Reduced for demo
        num_heads=4,          # Reduced for demo
        feed_forward_dim=256   # Reduced for demo
    )
    
    # Create synthetic dataset
    logger.info("Creating synthetic sentiment dataset...")
    texts, labels = create_synthetic_sentiment_dataset(num_samples=3000)  # Reduced for demo
    
    # Initialize trainer
    trainer = SentimentAnalysisTrainer(config)
    
    # Preprocess data
    logger.info("Preprocessing text data...")
    trainer.preprocessor.build_vocabulary(texts)
    sequences = trainer.preprocessor.texts_to_sequences(texts)
    labels = np.array(labels)
    
    # Split data
    split_idx = int(0.8 * len(sequences))
    val_split_idx = int(0.9 * len(sequences))
    
    X_train, y_train = sequences[:split_idx], labels[:split_idx]
    X_val, y_val = sequences[split_idx:val_split_idx], labels[split_idx:val_split_idx]
    X_test, y_test = sequences[val_split_idx:], labels[val_split_idx:]
    
    logger.info(f"Dataset split: Train={len(X_train)}, Val={len(X_val)}, Test={len(X_test)}")
    
    # Build and train models
    models_to_train = {
        'Transformer': SentimentAnalysisModels.build_transformer_model(config),
        'BiLSTM-Attention': SentimentAnalysisModels.build_bilstm_attention_model(config),
        'CNN': SentimentAnalysisModels.build_cnn_model(config),
        'Hybrid': SentimentAnalysisModels.build_hybrid_model(config)
    }
    
    # Train all models
    for name, model in models_to_train.items():
        logger.info(f"\\n=== Training {name} Model ===")
        logger.info(f"Parameters: {model.count_params():,}")
        
        trainer.train_model(name, model, (X_train, y_train), (X_val, y_val))
    
    # Evaluate models
    logger.info("\\n=== Model Evaluation ===")
    results = trainer.evaluate_models((X_test, y_test))
    
    # Visualization
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # Training accuracy comparison
    for name, history in trainer.histories.items():
        axes[0, 0].plot(history['accuracy'], label=f'{name}', linewidth=2)
    axes[0, 0].set_title('Training Accuracy', fontsize=14, fontweight='bold')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Accuracy')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Validation accuracy comparison
    for name, history in trainer.histories.items():
        axes[0, 1].plot(history['val_accuracy'], label=f'{name}', linewidth=2)
    axes[0, 1].set_title('Validation Accuracy', fontsize=14, fontweight='bold')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Accuracy')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Training loss comparison
    for name, history in trainer.histories.items():
        axes[0, 2].plot(history['loss'], label=f'{name}', linewidth=2)
    axes[0, 2].set_title('Training Loss', fontsize=14, fontweight='bold')
    axes[0, 2].set_xlabel('Epoch')
    axes[0, 2].set_ylabel('Loss')
    axes[0, 2].legend()
    axes[0, 2].grid(True, alpha=0.3)
    
    # Model comparison metrics
    model_names = list(results.keys())
    accuracies = [results[name]['accuracy'] for name in model_names]
    f1_scores = [results[name]['f1_score'] for name in model_names]
    
    x_pos = np.arange(len(model_names))
    width = 0.35
    
    bars1 = axes[1, 0].bar(x_pos - width/2, accuracies, width, label='Accuracy', alpha=0.8)
    bars2 = axes[1, 0].bar(x_pos + width/2, f1_scores, width, label='F1-Score', alpha=0.8)
    
    axes[1, 0].set_title('Model Performance Comparison', fontsize=14, fontweight='bold')
    axes[1, 0].set_xlabel('Models')
    axes[1, 0].set_ylabel('Score')
    axes[1, 0].set_xticks(x_pos)
    axes[1, 0].set_xticklabels(model_names, rotation=45)
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # Add value labels on bars
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            axes[1, 0].annotate(f'{height:.3f}',
                               xy=(bar.get_x() + bar.get_width() / 2, height),
                               xytext=(0, 3),
                               textcoords="offset points",
                               ha='center', va='bottom', fontsize=8)
    
    # Model complexity comparison
    param_counts = []
    for name in model_names:
        model = trainer.models[name]
        param_counts.append(model.count_params() / 1e6)  # In millions
    
    bars = axes[1, 1].bar(model_names, param_counts, alpha=0.7, 
                         color=['blue', 'green', 'red', 'purple'])
    axes[1, 1].set_title('Model Complexity (Parameters)', fontsize=14, fontweight='bold')
    axes[1, 1].set_xlabel('Models')
    axes[1, 1].set_ylabel('Parameters (Millions)')
    axes[1, 1].tick_params(axis='x', rotation=45)
    axes[1, 1].grid(True, alpha=0.3)
    
    # Add value labels
    for bar, value in zip(bars, param_counts):
        axes[1, 1].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.01,
                       f'{value:.2f}M', ha='center', va='bottom', fontweight='bold')
    
    # Efficiency ratio (Performance / Complexity)
    efficiency = [acc / (params + 0.1) for acc, params in zip(accuracies, param_counts)]
    
    bars = axes[1, 2].bar(model_names, efficiency, alpha=0.7,
                         color=['orange', 'cyan', 'magenta', 'yellow'])
    axes[1, 2].set_title('Efficiency Ratio (Acc/Params)', fontsize=14, fontweight='bold')
    axes[1, 2].set_xlabel('Models')
    axes[1, 2].set_ylabel('Efficiency Score')
    axes[1, 2].tick_params(axis='x', rotation=45)
    axes[1, 2].grid(True, alpha=0.3)
    
    # Add value labels
    for bar, value in zip(bars, efficiency):
        axes[1, 2].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.001,
                       f'{value:.3f}', ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.show()
    
    # Print detailed results
    logger.info("\\n=== Detailed Results ===")
    for name, metrics in results.items():
        logger.info(f"\\n{name} Model:")
        logger.info(f"  Accuracy: {metrics['accuracy']:.4f}")
        logger.info(f"  Precision: {metrics['precision']:.4f}")
        logger.info(f"  Recall: {metrics['recall']:.4f}")
        logger.info(f"  F1-Score: {metrics['f1_score']:.4f}")
        logger.info(f"  Parameters: {trainer.models[name].count_params():,}")
    
    # Model summaries
    logger.info("\\n=== Model Architecture Examples ===")
    logger.info("\\nTransformer Model Summary:")
    trainer.models['Transformer'].summary(line_length=100)
    
    logger.info("\\n=== Configuration ===")
    logger.info(f"Vocabulary size: {config.vocab_size}")
    logger.info(f"Max sequence length: {config.max_sequence_length}")
    logger.info(f"Embedding dimension: {config.embedding_dim}")
    logger.info(f"Transformer layers: {config.transformer_layers}")
    logger.info(f"Attention heads: {config.num_heads}")


if __name__ == "__main__":
    main()