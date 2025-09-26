#!/usr/bin/env python3
"""
Advanced Question Answering System
Comprehensive QA framework with reading comprehension and retrieval capabilities
"""

import tensorflow as tf
from tensorflow.keras import layers, Model, optimizers, losses, callbacks
import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple, List, Optional, Union, Dict, Any, Callable
from dataclasses import dataclass
import logging
import time
import json
import re
import string
from collections import defaultdict, Counter
import pickle
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


@dataclass
class QAConfig:
    """Configuration for question answering models"""
    vocab_size: int = 15000
    max_context_length: int = 512
    max_question_length: int = 64
    embedding_dim: int = 128
    hidden_dim: int = 256
    num_attention_heads: int = 8
    num_transformer_layers: int = 6
    batch_size: int = 32
    epochs: int = 50
    learning_rate: float = 2e-4
    dropout_rate: float = 0.1
    use_positional_encoding: bool = True
    use_cross_attention: bool = True


class PositionalEncoding(layers.Layer):
    """Sinusoidal positional encoding for transformer models"""
    
    def __init__(self, max_length: int, embedding_dim: int, **kwargs):
        super().__init__(**kwargs)
        self.max_length = max_length
        self.embedding_dim = embedding_dim
        
        # Pre-compute positional encodings
        positions = np.arange(max_length)[:, np.newaxis]
        dimensions = np.arange(embedding_dim)[np.newaxis, :]
        
        angle_rads = positions / np.power(10000, (2 * (dimensions // 2)) / np.float32(embedding_dim))
        
        sines = np.sin(angle_rads[:, 0::2])
        cosines = np.cos(angle_rads[:, 1::2])
        
        pos_encoding = np.zeros((max_length, embedding_dim))
        pos_encoding[:, 0::2] = sines
        pos_encoding[:, 1::2] = cosines
        
        self.pos_encoding = tf.constant(pos_encoding, dtype=tf.float32)
    
    def call(self, inputs):
        seq_length = tf.shape(inputs)[1]
        return inputs + self.pos_encoding[:seq_length, :]


class MultiHeadAttention(layers.Layer):
    """Multi-head attention mechanism for transformer models"""
    
    def __init__(self, embedding_dim: int, num_heads: int, **kwargs):
        super().__init__(**kwargs)
        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        self.head_dim = embedding_dim // num_heads
        
        assert embedding_dim % num_heads == 0
        
        self.query_dense = layers.Dense(embedding_dim, use_bias=False)
        self.key_dense = layers.Dense(embedding_dim, use_bias=False)
        self.value_dense = layers.Dense(embedding_dim, use_bias=False)
        self.combine_heads = layers.Dense(embedding_dim)
    
    def attention(self, query, key, value, mask=None):
        """Scaled dot-product attention"""
        batch_size = tf.shape(query)[0]
        
        # Reshape for multi-head attention
        query = tf.reshape(query, [batch_size, -1, self.num_heads, self.head_dim])
        key = tf.reshape(key, [batch_size, -1, self.num_heads, self.head_dim])
        value = tf.reshape(value, [batch_size, -1, self.num_heads, self.head_dim])
        
        query = tf.transpose(query, [0, 2, 1, 3])
        key = tf.transpose(key, [0, 2, 1, 3])
        value = tf.transpose(value, [0, 2, 1, 3])
        
        # Compute attention
        scores = tf.matmul(query, key, transpose_b=True)
        scores = scores / tf.math.sqrt(tf.cast(self.head_dim, tf.float32))
        
        if mask is not None:
            scores += (mask * -1e9)
        
        attention_weights = tf.nn.softmax(scores, axis=-1)
        attention = tf.matmul(attention_weights, value)
        
        # Reshape and combine heads
        attention = tf.transpose(attention, [0, 2, 1, 3])
        attention = tf.reshape(attention, [batch_size, -1, self.embedding_dim])
        
        return attention, attention_weights
    
    def call(self, inputs, context=None, mask=None):
        if context is None:
            context = inputs
            
        query = self.query_dense(inputs)
        key = self.key_dense(context)
        value = self.value_dense(context)
        
        attention, attention_weights = self.attention(query, key, value, mask)
        output = self.combine_heads(attention)
        
        return output, attention_weights


class TransformerBlock(layers.Layer):
    """Transformer encoder/decoder block"""
    
    def __init__(self, embedding_dim: int, num_heads: int, 
                 feed_forward_dim: int, dropout_rate: float = 0.1, **kwargs):
        super().__init__(**kwargs)
        
        self.attention = MultiHeadAttention(embedding_dim, num_heads)
        self.cross_attention = MultiHeadAttention(embedding_dim, num_heads)
        
        self.feed_forward = tf.keras.Sequential([
            layers.Dense(feed_forward_dim, activation='relu'),
            layers.Dense(embedding_dim)
        ])
        
        self.layernorm1 = layers.LayerNormalization(epsilon=1e-6)
        self.layernorm2 = layers.LayerNormalization(epsilon=1e-6)
        self.layernorm3 = layers.LayerNormalization(epsilon=1e-6)
        
        self.dropout1 = layers.Dropout(dropout_rate)
        self.dropout2 = layers.Dropout(dropout_rate)
        self.dropout3 = layers.Dropout(dropout_rate)
    
    def call(self, inputs, context=None, training=None, mask=None, context_mask=None):
        # Self-attention
        attention_output, self_attention_weights = self.attention(inputs, mask=mask)
        attention_output = self.dropout1(attention_output, training=training)
        out1 = self.layernorm1(inputs + attention_output)
        
        # Cross-attention (if context provided)
        if context is not None:
            cross_attention_output, cross_attention_weights = self.cross_attention(
                out1, context, mask=context_mask
            )
            cross_attention_output = self.dropout2(cross_attention_output, training=training)
            out2 = self.layernorm2(out1 + cross_attention_output)
        else:
            out2 = out1
            cross_attention_weights = None
        
        # Feed-forward
        feed_forward_output = self.feed_forward(out2)
        feed_forward_output = self.dropout3(feed_forward_output, training=training)
        final_output = self.layernorm3(out2 + feed_forward_output)
        
        return final_output, self_attention_weights, cross_attention_weights


class BiDAF(layers.Layer):
    """Bidirectional Attention Flow for question answering"""
    
    def __init__(self, hidden_dim: int, **kwargs):
        super().__init__(**kwargs)
        self.hidden_dim = hidden_dim
        
        # Bidirectional LSTMs
        self.context_lstm = layers.Bidirectional(
            layers.LSTM(hidden_dim // 2, return_sequences=True)
        )
        self.question_lstm = layers.Bidirectional(
            layers.LSTM(hidden_dim // 2, return_sequences=True)
        )
        
        # Attention computation layers
        self.attention_dense = layers.Dense(1, use_bias=False)
        
    def similarity_function(self, context, question):
        """Compute similarity between context and question"""
        
        # Expand dimensions for broadcasting
        context_expanded = tf.expand_dims(context, axis=2)  # [batch, context_len, 1, hidden]
        question_expanded = tf.expand_dims(question, axis=1)  # [batch, 1, question_len, hidden]
        
        # Element-wise product
        element_wise = context_expanded * question_expanded  # [batch, context_len, question_len, hidden]
        
        # Concatenate features
        tiled_context = tf.tile(context_expanded, [1, 1, tf.shape(question)[1], 1])
        tiled_question = tf.tile(question_expanded, [1, tf.shape(context)[1], 1, 1])
        
        similarity_input = tf.concat([
            tiled_context, tiled_question, element_wise
        ], axis=-1)
        
        # Compute similarity scores
        similarity = self.attention_dense(similarity_input)
        similarity = tf.squeeze(similarity, axis=-1)  # [batch, context_len, question_len]
        
        return similarity
    
    def call(self, context, question, context_mask=None, question_mask=None):
        # Encode context and question
        context_encoded = self.context_lstm(context, mask=context_mask)
        question_encoded = self.question_lstm(question, mask=question_mask)
        
        # Compute similarity matrix
        similarity = self.similarity_function(context_encoded, question_encoded)
        
        # Context-to-Question attention
        c2q_attention = tf.nn.softmax(similarity, axis=-1)
        attended_question = tf.matmul(c2q_attention, question_encoded)
        
        # Question-to-Context attention
        max_similarity = tf.reduce_max(similarity, axis=-1)  # [batch, context_len]
        q2c_attention = tf.nn.softmax(max_similarity, axis=-1)
        q2c_attention = tf.expand_dims(q2c_attention, axis=-1)  # [batch, context_len, 1]
        attended_context = tf.reduce_sum(q2c_attention * context_encoded, axis=1, keepdims=True)
        attended_context = tf.tile(attended_context, [1, tf.shape(context_encoded)[1], 1])
        
        # Combine attended representations
        combined = tf.concat([
            context_encoded,
            attended_question,
            context_encoded * attended_question,
            context_encoded * attended_context
        ], axis=-1)
        
        return combined, c2q_attention, q2c_attention


class QuestionAnsweringModels:
    """Collection of question answering models"""
    
    @staticmethod
    def build_transformer_qa_model(config: QAConfig) -> Model:
        """Build transformer-based QA model"""
        
        # Inputs
        context_input = layers.Input(shape=(config.max_context_length,), name='context')
        question_input = layers.Input(shape=(config.max_question_length,), name='question')
        
        # Embeddings
        shared_embedding = layers.Embedding(
            config.vocab_size, config.embedding_dim, mask_zero=True
        )
        
        context_embedding = shared_embedding(context_input)
        question_embedding = shared_embedding(question_input)
        
        # Positional encoding
        if config.use_positional_encoding:
            context_pos_encoding = PositionalEncoding(
                config.max_context_length, config.embedding_dim
            )(context_embedding)
            question_pos_encoding = PositionalEncoding(
                config.max_question_length, config.embedding_dim
            )(question_embedding)
        else:
            context_pos_encoding = context_embedding
            question_pos_encoding = question_embedding
        
        # Transformer layers
        context_encoded = context_pos_encoding
        question_encoded = question_pos_encoding
        
        for i in range(config.num_transformer_layers):
            # Context encoding
            context_encoded, _, _ = TransformerBlock(
                config.embedding_dim, config.num_attention_heads,
                config.hidden_dim, config.dropout_rate,
                name=f'context_transformer_{i}'
            )(context_encoded)
            
            # Question encoding
            question_encoded, _, _ = TransformerBlock(
                config.embedding_dim, config.num_attention_heads,
                config.hidden_dim, config.dropout_rate,
                name=f'question_transformer_{i}'
            )(question_encoded)
        
        # Cross-attention between question and context
        if config.use_cross_attention:
            attended_context, _, cross_attention_weights = TransformerBlock(
                config.embedding_dim, config.num_attention_heads,
                config.hidden_dim, config.dropout_rate,
                name='cross_attention'
            )(context_encoded, context=question_encoded)
        else:
            attended_context = context_encoded
            cross_attention_weights = None
        
        # Answer span prediction
        start_logits = layers.Dense(1, name='start_logits')(attended_context)
        start_logits = layers.Flatten()(start_logits)
        
        end_logits = layers.Dense(1, name='end_logits')(attended_context)
        end_logits = layers.Flatten()(end_logits)
        
        # Apply softmax
        start_probs = layers.Softmax(name='start_probs')(start_logits)
        end_probs = layers.Softmax(name='end_probs')(end_logits)
        
        model = Model(
            inputs=[context_input, question_input],
            outputs=[start_probs, end_probs],
            name='TransformerQA'
        )
        
        return model
    
    @staticmethod
    def build_bidaf_model(config: QAConfig) -> Model:
        """Build BiDAF-based QA model"""
        
        # Inputs
        context_input = layers.Input(shape=(config.max_context_length,), name='context')
        question_input = layers.Input(shape=(config.max_question_length,), name='question')
        
        # Embeddings
        shared_embedding = layers.Embedding(
            config.vocab_size, config.embedding_dim, mask_zero=True
        )
        
        context_embedding = shared_embedding(context_input)
        question_embedding = shared_embedding(question_input)
        
        # BiDAF layer
        bidaf_output, c2q_attention, q2c_attention = BiDAF(
            config.hidden_dim, name='bidaf'
        )(context_embedding, question_embedding)
        
        # Modeling layer
        modeling_lstm = layers.Bidirectional(
            layers.LSTM(config.hidden_dim // 2, return_sequences=True),
            name='modeling_lstm'
        )(bidaf_output)
        
        # Output layer
        start_logits = layers.Dense(1, name='start_dense')(modeling_lstm)
        start_logits = layers.Flatten(name='start_flatten')(start_logits)
        
        # Use LSTM state for end prediction
        end_lstm = layers.Bidirectional(
            layers.LSTM(config.hidden_dim // 2, return_sequences=True),
            name='end_lstm'
        )(tf.concat([bidaf_output, modeling_lstm], axis=-1))
        
        end_logits = layers.Dense(1, name='end_dense')(end_lstm)
        end_logits = layers.Flatten(name='end_flatten')(end_logits)
        
        # Apply softmax
        start_probs = layers.Softmax(name='start_probs')(start_logits)
        end_probs = layers.Softmax(name='end_probs')(end_logits)
        
        model = Model(
            inputs=[context_input, question_input],
            outputs=[start_probs, end_probs],
            name='BiDAFQA'
        )
        
        return model
    
    @staticmethod
    def build_simple_qa_model(config: QAConfig) -> Model:
        """Build simple LSTM-based QA model"""
        
        # Inputs
        context_input = layers.Input(shape=(config.max_context_length,), name='context')
        question_input = layers.Input(shape=(config.max_question_length,), name='question')
        
        # Embeddings
        shared_embedding = layers.Embedding(
            config.vocab_size, config.embedding_dim, mask_zero=True
        )
        
        context_embedding = shared_embedding(context_input)
        question_embedding = shared_embedding(question_input)
        
        # Question encoding
        question_lstm = layers.LSTM(config.hidden_dim, name='question_lstm')
        question_vector = question_lstm(question_embedding)
        
        # Context encoding
        context_lstm = layers.LSTM(config.hidden_dim, return_sequences=True, name='context_lstm')
        context_encoded = context_lstm(context_embedding)
        
        # Attention mechanism
        question_repeated = layers.RepeatVector(config.max_context_length)(question_vector)
        attention_input = layers.Concatenate()([context_encoded, question_repeated])
        
        attention_scores = layers.Dense(1, activation='tanh')(attention_input)
        attention_scores = layers.Flatten()(attention_scores)
        attention_weights = layers.Softmax()(attention_scores)
        
        # Weighted context
        attention_weights_expanded = layers.RepeatVector(config.hidden_dim)(attention_weights)
        attention_weights_expanded = layers.Permute((2, 1))(attention_weights_expanded)
        
        weighted_context = layers.Multiply()([context_encoded, attention_weights_expanded])
        context_vector = layers.Lambda(lambda x: tf.reduce_sum(x, axis=1))(weighted_context)
        
        # Answer prediction
        combined = layers.Concatenate()([question_vector, context_vector])
        
        start_logits = layers.Dense(config.max_context_length, name='start_logits')(combined)
        end_logits = layers.Dense(config.max_context_length, name='end_logits')(combined)
        
        start_probs = layers.Softmax(name='start_probs')(start_logits)
        end_probs = layers.Softmax(name='end_probs')(end_logits)
        
        model = Model(
            inputs=[context_input, question_input],
            outputs=[start_probs, end_probs],
            name='SimpleLSTMQA'
        )
        
        return model


class QATextProcessor:
    """Text processing utilities for question answering"""
    
    def __init__(self, vocab_size: int = 15000):
        self.vocab_size = vocab_size
        self.word_to_idx = {}
        self.idx_to_word = {}
        self.tokenizer = None
    
    def clean_text(self, text: str) -> str:
        """Clean and normalize text"""
        # Convert to lowercase
        text = text.lower()
        
        # Remove extra whitespace
        text = re.sub(r'\\s+', ' ', text)
        
        # Handle punctuation
        text = re.sub(r'([.!?])', r' \\1 ', text)
        text = re.sub(r'[^a-zA-Z0-9.!?\\s]', '', text)
        
        return text.strip()
    
    def build_vocabulary(self, texts: List[str]) -> Dict[str, int]:
        """Build vocabulary from texts"""
        logger.info("Building vocabulary...")
        
        # Tokenize all texts
        all_words = []
        for text in texts:
            clean_text = self.clean_text(text)
            words = clean_text.split()
            all_words.extend(words)
        
        # Count word frequencies
        word_counts = Counter(all_words)
        most_common = word_counts.most_common(self.vocab_size - 3)  # Reserve special tokens
        
        # Build vocabulary
        self.word_to_idx = {
            '<PAD>': 0,
            '<UNK>': 1,
            '<START>': 2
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
    
    def find_answer_span(self, context: str, answer: str) -> Tuple[int, int]:
        """Find start and end positions of answer in context"""
        context_words = self.clean_text(context).split()
        answer_words = self.clean_text(answer).split()
        
        if not answer_words:
            return 0, 0
        
        # Find the answer span
        for i in range(len(context_words) - len(answer_words) + 1):
            if context_words[i:i+len(answer_words)] == answer_words:
                return i, i + len(answer_words) - 1
        
        # If exact match not found, find best partial match
        best_start, best_score = 0, 0
        for i in range(len(context_words)):
            score = 0
            for j, answer_word in enumerate(answer_words):
                if i + j < len(context_words) and context_words[i + j] == answer_word:
                    score += 1
            
            if score > best_score:
                best_score = score
                best_start = i
        
        return best_start, best_start + len(answer_words) - 1


class QATrainer:
    """Question answering model trainer"""
    
    def __init__(self, config: QAConfig):
        self.config = config
        self.processor = QATextProcessor(config.vocab_size)
        self.models = {}
        self.histories = {}
    
    def prepare_data(self, qa_data: List[Dict[str, Any]]) -> Tuple[np.ndarray, ...]:
        """Prepare QA data for training"""
        
        contexts, questions, answers = [], [], []
        
        for item in qa_data:
            contexts.append(item['context'])
            questions.append(item['question'])
            answers.append(item['answer'])
        
        # Build vocabulary from all texts
        all_texts = contexts + questions + answers
        self.processor.build_vocabulary(all_texts)
        
        # Convert to sequences
        context_sequences = []
        question_sequences = []
        start_positions = []
        end_positions = []
        
        for context, question, answer in zip(contexts, questions, answers):
            # Convert to sequences
            context_seq = self.processor.text_to_sequence(context, self.config.max_context_length)
            question_seq = self.processor.text_to_sequence(question, self.config.max_question_length)
            
            # Find answer span
            start_pos, end_pos = self.processor.find_answer_span(context, answer)
            
            # Ensure positions are within bounds
            start_pos = min(start_pos, self.config.max_context_length - 1)
            end_pos = min(end_pos, self.config.max_context_length - 1)
            
            context_sequences.append(context_seq)
            question_sequences.append(question_seq)
            start_positions.append(start_pos)
            end_positions.append(end_pos)
        
        return (np.array(context_sequences), np.array(question_sequences),
                np.array(start_positions), np.array(end_positions))
    
    def train_model(self, model_name: str, model: Model, train_data: Tuple[np.ndarray, ...],
                   val_data: Tuple[np.ndarray, ...]) -> Dict[str, List[float]]:
        """Train a QA model"""
        
        contexts_train, questions_train, starts_train, ends_train = train_data
        contexts_val, questions_val, starts_val, ends_val = val_data
        
        logger.info(f"Training {model_name}...")
        
        # Compile model
        model.compile(
            optimizer=optimizers.Adam(learning_rate=self.config.learning_rate),
            loss=['sparse_categorical_crossentropy', 'sparse_categorical_crossentropy'],
            metrics=['accuracy'],
            loss_weights=[1.0, 1.0]
        )
        
        # Callbacks
        early_stopping = callbacks.EarlyStopping(
            monitor='val_loss', patience=10, restore_best_weights=True
        )
        lr_scheduler = callbacks.ReduceLROnPlateau(
            monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6
        )
        
        # Train model
        history = model.fit(
            [contexts_train, questions_train], [starts_train, ends_train],
            batch_size=self.config.batch_size,
            epochs=self.config.epochs,
            validation_data=([contexts_val, questions_val], [starts_val, ends_val]),
            callbacks=[early_stopping, lr_scheduler],
            verbose=1
        )
        
        self.models[model_name] = model
        self.histories[model_name] = history.history
        
        return history.history
    
    def evaluate_models(self, test_data: Tuple[np.ndarray, ...]) -> Dict[str, Dict[str, float]]:
        """Evaluate QA models"""
        
        contexts_test, questions_test, starts_test, ends_test = test_data
        results = {}
        
        for model_name, model in self.models.items():
            logger.info(f"Evaluating {model_name}...")
            
            # Predict
            start_probs, end_probs = model.predict(
                [contexts_test, questions_test], batch_size=self.config.batch_size
            )
            
            start_preds = np.argmax(start_probs, axis=1)
            end_preds = np.argmax(end_probs, axis=1)
            
            # Calculate metrics
            start_accuracy = np.mean(start_preds == starts_test)
            end_accuracy = np.mean(end_preds == ends_test)
            
            # Exact match (both start and end correct)
            exact_match = np.mean((start_preds == starts_test) & (end_preds == ends_test))
            
            # F1 score based on overlap
            f1_scores = []
            for i in range(len(start_preds)):
                pred_span = set(range(start_preds[i], end_preds[i] + 1))
                true_span = set(range(starts_test[i], ends_test[i] + 1))
                
                if len(pred_span) == 0 and len(true_span) == 0:
                    f1_scores.append(1.0)
                elif len(pred_span) == 0 or len(true_span) == 0:
                    f1_scores.append(0.0)
                else:
                    intersection = len(pred_span & true_span)
                    precision = intersection / len(pred_span)
                    recall = intersection / len(true_span)
                    
                    if precision + recall == 0:
                        f1_scores.append(0.0)
                    else:
                        f1_scores.append(2 * precision * recall / (precision + recall))
            
            avg_f1 = np.mean(f1_scores)
            
            results[model_name] = {
                'start_accuracy': start_accuracy,
                'end_accuracy': end_accuracy,
                'exact_match': exact_match,
                'f1_score': avg_f1
            }
            
            logger.info(f"{model_name} - EM: {exact_match:.4f}, F1: {avg_f1:.4f}")
        
        return results


def create_synthetic_qa_dataset(num_samples: int = 2000) -> List[Dict[str, Any]]:
    """Create synthetic question answering dataset"""
    
    # Templates for generating contexts, questions, and answers
    context_templates = [
        "The {entity} was founded in {year} by {founder}. It is located in {location} and is known for its {feature}.",
        "{entity} is a {type} that operates in {location}. The company was established in {year} and has {feature}.",
        "In {year}, {founder} started {entity} in {location}. The organization focuses on {feature}.",
        "{entity} is based in {location} and was created by {founder} in {year}. It specializes in {feature}.",
        "Founded in {year}, {entity} is a {type} located in {location}. The founder {founder} established it to provide {feature}."
    ]
    
    question_templates = [
        ("When was {entity} founded?", "{year}"),
        ("Who founded {entity}?", "{founder}"),
        ("Where is {entity} located?", "{location}"),
        ("What is {entity} known for?", "{feature}"),
        ("What type of organization is {entity}?", "{type}"),
        ("In which year was {entity} established?", "{year}"),
        ("Who started {entity}?", "{founder}"),
        ("What is the location of {entity}?", "{location}")
    ]
    
    # Sample data
    entities = ["TechCorp", "DataSoft", "InnovateAI", "CloudSystems", "QuantumLab", "SmartTech", "FutureVision", "NeuralNet"]
    founders = ["John Smith", "Sarah Johnson", "Mike Chen", "Anna Davis", "Robert Wilson", "Lisa Garcia", "David Brown", "Emily Taylor"]
    years = ["2010", "2015", "2018", "2012", "2020", "2016", "2019", "2014"]
    locations = ["New York", "San Francisco", "Boston", "Seattle", "Austin", "Chicago", "Denver", "Atlanta"]
    features = ["artificial intelligence", "machine learning", "cloud computing", "data analytics", "software development", "cybersecurity", "automation", "blockchain technology"]
    types = ["technology company", "software company", "startup", "research institute", "consulting firm", "development company"]
    
    qa_data = []
    
    for i in range(num_samples):
        # Sample random values
        entity = np.random.choice(entities)
        founder = np.random.choice(founders)
        year = np.random.choice(years)
        location = np.random.choice(locations)
        feature = np.random.choice(features)
        entity_type = np.random.choice(types)
        
        # Generate context
        context_template = np.random.choice(context_templates)
        context = context_template.format(
            entity=entity, founder=founder, year=year,
            location=location, feature=feature, type=entity_type
        )
        
        # Generate question and answer
        question_template, answer_template = np.random.choice(question_templates)
        question = question_template.format(entity=entity)
        answer = answer_template.format(
            entity=entity, founder=founder, year=year,
            location=location, feature=feature, type=entity_type
        )
        
        qa_data.append({
            'context': context,
            'question': question,
            'answer': answer
        })
    
    return qa_data


def main():
    """Execute comprehensive question answering experiment"""
    print("=== Advanced Question Answering System ===\\n")
    
    # Configuration
    config = QAConfig(
        vocab_size=8000,     # Reduced for demo
        max_context_length=256,  # Reduced for demo
        max_question_length=32,  # Reduced for demo
        embedding_dim=128,
        hidden_dim=256,
        num_attention_heads=4,   # Reduced for demo
        num_transformer_layers=3, # Reduced for demo
        batch_size=16,       # Reduced for demo
        epochs=20,           # Reduced for demo
        learning_rate=2e-4,
        dropout_rate=0.1,
        use_positional_encoding=True,
        use_cross_attention=True
    )
    
    # Create synthetic dataset
    logger.info("Creating synthetic QA dataset...")
    qa_dataset = create_synthetic_qa_dataset(num_samples=1500)  # Reduced for demo
    
    # Initialize trainer
    trainer = QATrainer(config)
    
    # Prepare data
    logger.info("Preparing training data...")
    contexts, questions, starts, ends = trainer.prepare_data(qa_dataset)
    
    # Split data
    split_idx = int(0.8 * len(contexts))
    val_split_idx = int(0.9 * len(contexts))
    
    train_data = (contexts[:split_idx], questions[:split_idx], starts[:split_idx], ends[:split_idx])
    val_data = (contexts[split_idx:val_split_idx], questions[split_idx:val_split_idx], 
               starts[split_idx:val_split_idx], ends[split_idx:val_split_idx])
    test_data = (contexts[val_split_idx:], questions[val_split_idx:], starts[val_split_idx:], ends[val_split_idx:])
    
    logger.info(f"Data split: Train={len(train_data[0])}, Val={len(val_data[0])}, Test={len(test_data[0])}")
    
    # Build and train models
    models_to_train = {
        'Transformer': QuestionAnsweringModels.build_transformer_qa_model(config),
        'BiDAF': QuestionAnsweringModels.build_bidaf_model(config),
        'LSTM': QuestionAnsweringModels.build_simple_qa_model(config)
    }
    
    # Train models
    for name, model in models_to_train.items():
        logger.info(f"\\n=== Training {name} Model ===")
        logger.info(f"Parameters: {model.count_params():,}")
        
        trainer.train_model(name, model, train_data, val_data)
    
    # Evaluate models
    logger.info("\\n=== Model Evaluation ===")
    results = trainer.evaluate_models(test_data)
    
    # Visualization
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # Training loss comparison
    for name, history in trainer.histories.items():
        axes[0, 0].plot(history['loss'], label=f'{name}', linewidth=2)
    axes[0, 0].set_title('Training Loss', fontsize=14, fontweight='bold')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Validation loss comparison
    for name, history in trainer.histories.items():
        axes[0, 1].plot(history['val_loss'], label=f'{name}', linewidth=2)
    axes[0, 1].set_title('Validation Loss', fontsize=14, fontweight='bold')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Loss')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Start position accuracy
    for name, history in trainer.histories.items():
        if 'start_probs_accuracy' in history:
            axes[0, 2].plot(history['start_probs_accuracy'], label=f'{name}', linewidth=2)
    axes[0, 2].set_title('Start Position Accuracy', fontsize=14, fontweight='bold')
    axes[0, 2].set_xlabel('Epoch')
    axes[0, 2].set_ylabel('Accuracy')
    axes[0, 2].legend()
    axes[0, 2].grid(True, alpha=0.3)
    
    # Model performance comparison
    model_names = list(results.keys())
    exact_match_scores = [results[name]['exact_match'] for name in model_names]
    f1_scores = [results[name]['f1_score'] for name in model_names]
    
    x_pos = np.arange(len(model_names))
    width = 0.35
    
    bars1 = axes[1, 0].bar(x_pos - width/2, exact_match_scores, width, 
                          label='Exact Match', alpha=0.8, color='blue')
    bars2 = axes[1, 0].bar(x_pos + width/2, f1_scores, width, 
                          label='F1 Score', alpha=0.8, color='red')
    
    axes[1, 0].set_title('Model Performance Comparison', fontsize=14, fontweight='bold')
    axes[1, 0].set_xlabel('Models')
    axes[1, 0].set_ylabel('Score')
    axes[1, 0].set_xticks(x_pos)
    axes[1, 0].set_xticklabels(model_names)
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # Add value labels
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            axes[1, 0].annotate(f'{height:.3f}',
                               xy=(bar.get_x() + bar.get_width() / 2, height),
                               xytext=(0, 3), textcoords="offset points",
                               ha='center', va='bottom', fontsize=9)
    
    # Model complexity
    param_counts = []
    for name in model_names:
        model = trainer.models[name]
        param_counts.append(model.count_params() / 1e6)
    
    bars = axes[1, 1].bar(model_names, param_counts, alpha=0.7, 
                         color=['green', 'orange', 'purple'])
    axes[1, 1].set_title('Model Complexity', fontsize=14, fontweight='bold')
    axes[1, 1].set_xlabel('Models')
    axes[1, 1].set_ylabel('Parameters (Millions)')
    axes[1, 1].grid(True, alpha=0.3)
    
    for bar, value in zip(bars, param_counts):
        axes[1, 1].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.01,
                       f'{value:.2f}M', ha='center', va='bottom', fontweight='bold')
    
    # Accuracy breakdown
    start_accuracies = [results[name]['start_accuracy'] for name in model_names]
    end_accuracies = [results[name]['end_accuracy'] for name in model_names]
    
    x_pos = np.arange(len(model_names))
    width = 0.35
    
    axes[1, 2].bar(x_pos - width/2, start_accuracies, width, 
                  label='Start Accuracy', alpha=0.8, color='cyan')
    axes[1, 2].bar(x_pos + width/2, end_accuracies, width, 
                  label='End Accuracy', alpha=0.8, color='magenta')
    
    axes[1, 2].set_title('Position Accuracy Breakdown', fontsize=14, fontweight='bold')
    axes[1, 2].set_xlabel('Models')
    axes[1, 2].set_ylabel('Accuracy')
    axes[1, 2].set_xticks(x_pos)
    axes[1, 2].set_xticklabels(model_names)
    axes[1, 2].legend()
    axes[1, 2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    # Print detailed results
    logger.info("\\n=== Detailed Results ===")
    for name, metrics in results.items():
        logger.info(f"\\n{name} Model:")
        logger.info(f"  Exact Match: {metrics['exact_match']:.4f}")
        logger.info(f"  F1 Score: {metrics['f1_score']:.4f}")
        logger.info(f"  Start Accuracy: {metrics['start_accuracy']:.4f}")
        logger.info(f"  End Accuracy: {metrics['end_accuracy']:.4f}")
        logger.info(f"  Parameters: {trainer.models[name].count_params():,}")
    
    # Sample predictions
    logger.info("\\n=== Sample Predictions ===")
    sample_context = qa_dataset[0]['context']
    sample_question = qa_dataset[0]['question']
    sample_answer = qa_dataset[0]['answer']
    
    logger.info(f"Context: {sample_context}")
    logger.info(f"Question: {sample_question}")
    logger.info(f"True Answer: {sample_answer}")
    
    # Model architecture summary
    logger.info("\\n=== Model Architecture Summary ===")
    logger.info("\\nTransformer QA Model:")
    trainer.models['Transformer'].summary(line_length=100)
    
    logger.info("\\n=== Configuration ===")
    logger.info(f"Vocabulary size: {config.vocab_size}")
    logger.info(f"Max context length: {config.max_context_length}")
    logger.info(f"Max question length: {config.max_question_length}")
    logger.info(f"Embedding dimension: {config.embedding_dim}")
    logger.info(f"Transformer layers: {config.num_transformer_layers}")
    logger.info(f"Attention heads: {config.num_attention_heads}")


if __name__ == "__main__":
    main()