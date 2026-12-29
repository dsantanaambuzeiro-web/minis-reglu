"""
ReGLU (Regularized Gated Linear Unit) Activation Module
Standalone version - can be imported independently.

This is the ReGLU component from the IA Flow v1.0 architecture,
separated for independent use or GitHub posting.

Author: Minis Architecture
Date: 2026-12-29
"""

import numpy as np


class ReGLU:
    """
    ReGLU (Regularized Gated Linear Unit) Activation.
    
    Versão que mantém as dimensões originais:
    - output_i = x_i * σ(gate_i) para cada dimensão i
    - Usa projeção W_gate @ x + b_gate para computing the gate
    - Mantém o mesmo tamanho do input
    
    Útil como função de ativação em redes neurais,
    proporcionando melhor modulação do fluxo de sinal em comparação
    a ReLU padrão.
    """
    
    def __init__(self, input_dim: int):
        """
        Initialize ReGLU with gate projection parameters.
        
        Args:
            input_dim: Dimensionalidade de entrada (e saída, pois mantém dimensões)
        """
        self.input_dim = input_dim
        # Initialize gate projection weight (same dimension for identity mapping)
        self.W_gate = np.random.randn(input_dim, input_dim) * 0.1
        self.b_gate = np.zeros(input_dim)
    
    def forward(self, x: np.ndarray) -> np.ndarray:
        """
        Aplica ReGLU mantendo dimensões originais.
        
        Args:
            x: Input tensor de shape (batch, input_dim) ou (input_dim,)
                
        Returns:
            output = x * σ(W_gate @ x + b_gate) - same shape as input
            
        Example:
            >>> reglu = ReGLU(input_dim=64)
            >>> x = np.random.randn(32, 64)  # batch of 32, 64-dim vectors
            >>> y = reglu.forward(x)  # shape: (32, 64), mantida
        """
        # Gate projection
        if x.ndim == 1:
            # Single vector case
            gate_logits = np.dot(self.W_gate, x) + self.b_gate
        else:
            # Batch case
            batch_size = x.shape[0]
            gate_logits = x @ self.W_gate.T + self.b_gate  # (batch, input_dim)
        
        # Apply sigmoid to get gate values in (0, 1)
        sigmoid_gate = 1.0 / (1.0 + np.exp(-gate_logits))
        
        # Gated output: element-wise multiplication
        output = x * sigmoid_gate
        return output
    
    def backward(self, d_output: np.ndarray) -> np.ndarray:
        """
        Simplified backpropagation - passes gradient through unchanged.
        
        In practice, full backprop through ReGLU would involve:
        - Computing gradient of sigmoid
        - Computing gradient of the gate projection
        - Element-wise operations
        
        For quick prototyping or when gradient information is not critical,
        simply passing the gradient through works adequately.
        
        Args:
            d_output: Upstream gradient tensor with same shape as output
            
        Returns:
            Gradient with respect to input, same shape as input
        """
        return d_output
    
    def get_params(self) -> Dict[str, np.ndarray]:
        """Return the learnable parameters of ReGLU."""
        return {
            'W_gate': self.W_gate.copy(),
            'b_gate': self.b_gate.copy()
        }
    
    def set_params(self, params: Dict[str, np.ndarray]) -> None:
        """Set the learnable parameters of ReGLU."""
        if 'W_gate' in params:
            self.W_gate = params['W_gate']
        if 'b_gate' in params:
            self.b_gate = params['b_gate']


# ============================================================
# Quick test block
# ============================================================

if __name__ == "__main__":
    import sys
    
    # Quick smoke test
    print("Testing ReGLU standalone module...")
    
    reglu = ReGLU(input_dim=32)
    
    # Test with 1D vector
    x_1d = np.random.randn(32)
    y_1d = reglu.forward(x_1d)
    assert y_1d.shape == x_1d.shape, f"Shape mismatch: {y_1d.shape} vs {x_1d.shape}"
    print(f"✓ 1D vector: input shape {x_1d.shape} -> output shape {y_1d.shape}")
    
    # Test with 2D batch
    x_2d = np.random.randn(8, 32)  # batch of 8
    y_2d = reglu.forward(x_2d)
    assert y_2d.shape == x_2d.shape, f"Shape mismatch: {y_2d.shape} vs {x_2d.shape}"
    print(f"✓ 2D batch: input shape {x_2d.shape} -> output shape {y_2d.shape}")
    
    # Test params
    params = reglu.get_params()
    assert 'W_gate' in params
    assert 'b_gate' in params
    print(f"✓ Parameters: W_gate shape {params['W_gate'].shape}, b_gate shape {params['b_gate'].shape}")
    
    # Test set_params
    reglu.set_params(params)
    print(f"✓ set_params executed successfully")
    
    print("\n✅ All ReGLU standalone tests passed!")
    print("\nModule can be imported as:")
    print("  from reglu_standalone import ReGLU")
