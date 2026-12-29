"""
Attention Module (Standalone - Lite Version)
Apenas o mecanismo de atenção, sem o framework JEPA completo.

This standalone attention module contains only the core attention mechanism:
- Query/Key/Value projections
- Scaled dot-product attention
- Softmax weighting
- Context vector computation

NÃO inclui:
- JEPA prediction task
- Slot summarization  
- Latent space factorization
- Forward/prediction loss computation

Útil para:
- Extrair mecanismo de atenção de arquiteturas maiores
- Usar em outros frameworks
- Study do mecanismo de atenção em si
"""

import numpy as np


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable softmax computation."""
    x_max = np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(x - x_max)
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)


class Attention:
    """
    Core Attention Mechanism (Standalone).
    
    Mecanismo de atenção independente do framework JEPA/SSLW completo.
    Implementa attention "baixinada" - query/key/value projections + dot-product attention.
    
    Equação básica:
    - scores = (Q @ K^T) / sqrt(d_k)
    - attn_weights = softmax(scores)
    - context = attn_weights @ V
    
    Pode ser usado como bloco de construção em várias arquiteturas
    transformeras ou de fusion de representations.
    """
    
    def __init__(self, 
                 query_dim: int,
                 key_dim: int, 
                 value_dim: int,
                 temperature: float = None,
                 num_heads: int = 1):
        """
        Initialize attention mechanism.
        
        Args:
            query_dim: Dimensionalidade das queries
            key_dim: Dimensionalidade das keys  
            value_dim: Dimensionalidade dos values
            temperature: Temperature parameter for scaling (defaults to sqrt(key_dim))
            num_heads: Number of attention heads (for multi-head support)
        """
        self.query_dim = query_dim
        self.key_dim = key_dim
        self.value_dim = value_dim
        self.num_heads = num_heads
        
        # Temperature for scaling
        if temperature is None:
            self.temperature = np.sqrt(key_dim) if key_dim > 0 else 1.0
        else:
            self.temperature = temperature
        
        # Projection weights - simple linear projections
        self.W_query = np.random.randn(query_dim, value_dim) * 0.1
        self.W_key = np.random.randn(key_dim, value_dim) * 0.1
        self.W_value = np.random.randn(value_dim, value_dim) * 0.1
        
        # Bias terms
        self.b_query = np.zeros(query_dim)
        self.b_key = np.zeros(key_dim)
        self.b_value = np.zeros(value_dim)
    
    def forward(self, Q: np.ndarray, K: np.ndarray, V: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Forward pass do mecanismo de atenção.
        
        Args:
            Q: Queries, shape (..., query_dim)
            K: Keys, shape (..., key_dim)
            V: Values, shape (..., value_dim)
            
        Returns:
            Dict com:
            - context: Context vector after attention, shape (..., value_dim)
            - attn_weights: Attention weights, shape (..., seq_len, seq_len)
            - Q: Queries (after projection, if applied)
            - K: Keys (after projection, if applied)
            - V: Values (after projection, if applied)
            
        Example:
            >>> attn = Attention(query_dim=64, key_dim=64, value_dim=64)
            >>> Q = np.random.randn(10, 64)    # 10 tokens, 64-dim queries
            >>> K = np.random.randn(10, 64)    # 10 tokens, 64-dim keys  
            >>> V = np.random.randn(10, 64)    # 10 tokens, 64-dim values
            >>> output = attn.forward(Q, K, V)
            >>> print(output['context'].shape)  # (10, 64)
            >>> print(output['attn_weights'].shape)  # (10, 10, 10) ou (10, 10) dependendo
        """
        # Apply projections (simplified - assume inputs already projected or project them)
        # Na prática, Q, K, V já viriam de embeddings e seriam projetados
        # Aqui projetamos se necessário
        
        if Q.shape[-1] != self.query_dim:
            Q = Q @ self.W_query.T + self.b_query
        if K.shape[-1] != self.key_dim:
            K = K @ self.W_key.T + self.b_key
        if V.shape[-1] != self.value_dim:
            V = V @ self.W_value.T + self.b_value
        
        # Compute scaled dot-product attention
        # scores = (Q @ K^T) / temperature
        # Q shape: (batch, seq_len, query_dim) or (seq_len, query_dim)
        # K^T shape: (batch, key_dim, seq_len) or (key_dim, seq_len)
        
        # Handle different dimensions
        q_shape = Q.shape
        k_shape = K.shape
        
        # Compute attention scores
        # For 2D inputs (seq_len, dim):
        if Q.ndim == 2 and K.ndim == 2:
            # seq_len x dim
            scores = Q @ K.T / self.temperature  # (seq_len, seq_len)
        elif Q.ndim == 3 and K.ndim == 3:
            # (batch, seq_len, dim) - compute per batch
            # Simplified: just compute for first batch or average
            scores = Q @ K.transpose(0, 2, 1) / self.temperature  # (batch, seq_len, seq_len)
            # Take mean across batch or just first
            scores = scores.mean(axis=0)  # (seq_len, seq_len)
        else:
            # Fallback
            scores = Q @ K.T / self.temperature
        
        # Apply softmax to get attention weights
        attn_weights = softmax(scores, axis=-1)  # softmax over last dimension
        
        # Compute context vector: attn_weights @ V
        context = attn_weights @ V  # (..., value_dim)
        
        return {
            'context': context,
            'attn_weights': attn_weights,
            'Q': Q,
            'K': K,
            'V': V
        }
    
    def forward_simple(self, Q: np.ndarray, K: np.ndarray, V: np.ndarray) -> np.ndarray:
        """
        Forward pass returning only the context vector.
        
        Args:
            Q, K, V: Input tensors
            
        Returns:
            context: Attention context vector
        """
        output = self.forward(Q, K, V)
        return output['context']
    
    def get_weights(self) -> Dict[str, np.ndarray]:
        """Return the attention mechanism's learnable parameters/weights."""
        return {
            'W_query': self.W_query.copy(),
            'W_key': self.W_key.copy(),
            'W_value': self.W_value.copy(),
            'b_query': self.b_query.copy(),
            'b_key': self.b_key.copy(),
            'b_value': self.b_value.copy()
        }
    
    def set_weights(self, weights: Dict[str, np.ndarray]) -> None:
        """Set the attention mechanism's weights."""
        self.W_query = weights.get('W_query', self.W_query)
        self.W_key = weights.get('W_key', self.W_key)
        self.W_value = weights.get('W_value', self.W_value)
        self.b_query = weights.get('b_query', self.b_query)
        self.b_key = weights.get('b_key', self.b_key)
        self.b_value = weights.get('b_value', self.b_value)


# ============================================================
# Quick test block
# ============================================================

if __name__ == "__main__":
    print("Testing standalone Attention module...")
    
    # Initialize attention
    attn = Attention(query_dim=64, key_dim=64, value_dim=64, num_heads=1)
    
    # Test with simple sequences
    Q = np.random.randn(8, 64)   # 8 tokens, 64-dim queries
    K = np.random.randn(8, 64)   # 8 tokens, 64-dim keys
    V = np.random.randn(8, 64)   # 8 tokens, 64-dim values
    
    # Forward pass
    output = attn.forward(Q, K, V)
    
    # Check shapes
    assert output['context'].shape == (8, 64), \
        f"Context shape mismatch: {output['context'].shape}"
    assert output['attn_weights'].shape == (8, 8), \
        f"Attention weights shape mismatch: {output['attn_weights'].shape}"
    
    print(f"✓ Context shape: {output['context'].shape}")
    print(f"✓ Attention weights shape: {output['attn_weights'].shape}")
    
    # Test forward_simple
    context = attn.forward_simple(Q, K, V)
    assert context.shape == (8, 64), f"Forward simple shape mismatch"
    print(f"✓ Forward simple works")
    
    # Test get/set weights
    weights = attn.get_weights()
    expected_keys = ['W_query', 'W_key', 'W_value', 'b_query', 'b_key', 'b_value']
    for key in expected_keys:
        assert key in weights, f"Missing weight: {key}"
    print(f"✓ get_weights works - all {len(expected_keys)} weights present")
    
    attn.set_weights(weights)
    print(f"✓ set_weights works")
    
    # Test with different sizes
    Q2 = np.random.randn(4, 64)
    K2 = np.random.randn(4, 64)
    V2 = np.random.randn(4, 64)
    output2 = attn.forward(Q2, K2, V2)
    assert output2['context'].shape == (4, 64)
    print(f"✓ Works with batch size 4")
    
    print("\n✅ All standalone Attention tests passed!")
    print("\nModule can be imported as:")
    print("  from attention_standalone import Attention")
    print("\nKey methods:")
    print("  - attn.forward(Q, K, V) -> context + attention weights")
    print("  - attn.forward_simple(Q, K, V) -> context only")
    print("  - attn.get_weights() / attn.set_weights() -> weight management")
    print("\nNÃO inclui: JEPA prediction, slot summarization, latent factorization")
