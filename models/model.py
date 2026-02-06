"""
GazeFormer Model Architecture
Transformer-based model for eye tracking biometric authentication
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class PositionalEncoding(nn.Module):
    """Positional encoding for Transformer"""
    
    def __init__(self, d_model, max_len=5000):
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1), :]
        return x

class GazeFormer(nn.Module):
    """
    GazeFormer: Transformer-based model for eye tracking biometric authentication
    
    Architecture:
        1. Input projection: num_features -> d_model
        2. Positional encoding
        3. Transformer encoder (multiple layers)
        4. Global average pooling
        5. Fully connected layers for embedding generation
    """
    
    def __init__(self, config):
        """
        Args:
            config: Dictionary with model configuration
                - seq_len: Length of input sequence
                - num_features: Number of eye tracking features (39)
                - embedding_dim: Output embedding dimension (64)
                - d_model: Transformer dimension (20)
                - nhead: Number of attention heads (5)
                - num_layers: Number of transformer layers (5)
                - dim_feedforward: Feedforward dimension (2048)
                - dropout: Dropout rate (0.1)
        """
        super(GazeFormer, self).__init__()
        
        self.seq_len = config['seq_len']
        self.num_features = config['num_features']
        self.embedding_dim = config['embedding_dim']
        self.d_model = config['d_model']
        self.nhead = config['nhead']
        self.num_layers = config['num_layers']
        self.dim_feedforward = config['dim_feedforward']
        self.dropout_rate = config['dropout']
        
        # Input projection layer
        self.input_projection = nn.Linear(self.num_features, self.d_model)
        
        # Positional encoding
        self.positional_encoding = PositionalEncoding(self.d_model, max_len=self.seq_len)
        
        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=self.nhead,
            dim_feedforward=self.dim_feedforward,
            dropout=self.dropout_rate,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=self.num_layers)
        
        # Fully connected layers for embedding generation
        self.fc1 = nn.Linear(self.d_model, 500)
        self.fc2 = nn.Linear(500, 250)
        self.fc3 = nn.Linear(250, self.embedding_dim)
        
        self.dropout = nn.Dropout(self.dropout_rate)
        
    def forward(self, x):
        """
        Forward pass
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, num_features)
        
        Returns:
            Embedding tensor of shape (batch_size, embedding_dim)
        """
        # Input projection: (batch_size, seq_len, num_features) -> (batch_size, seq_len, d_model)
        x = self.input_projection(x)
        
        # Add positional encoding
        x = self.positional_encoding(x)
        
        # Transformer encoder
        x = self.transformer_encoder(x)  # (batch_size, seq_len, d_model)
        
        # Global average pooling over sequence dimension
        x = x.mean(dim=1)  # (batch_size, d_model)
        
        # Fully connected layers
        x = self.fc1(x)
        x = F.relu(x)
        x = self.dropout(x)
        
        x = self.fc2(x)
        x = F.relu(x)
        x = self.dropout(x)
        
        x = self.fc3(x)  # (batch_size, embedding_dim)
        
        return x
    
    def get_num_params(self):
        """Get total number of parameters"""
        return sum(p.numel() for p in self.parameters())
    
    def get_trainable_params(self):
        """Get number of trainable parameters"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
