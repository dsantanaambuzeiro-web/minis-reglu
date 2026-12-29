"""
JEPA (Joint Embedding Predictive Architecture) Module
Standalone version - can be imported independently.

This is the JEPA component from the IA Flow v1.0 architecture,
separated for independent use or GitHub posting.

Implements the Joint Embedding Predictive Architecture framework
for learning meaningful representations through predictive tasks
on factorized latent spaces (z_content and z_slots).

Author: Minis Architecture
Date: 2026-12-29
"""

import numpy as np


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable softmax computation."""
    x_max = np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(x - x_max)
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)


class JEPALayer:
    """
    JEPA (Joint Embedding Predictive Architecture) Layer.
    
    Key concept from JEPA (Facebook Research framework):
    - Create two augmented views of the data
    - Generate embeddings (representations) for each view
    - Predict one embedding from another (prediction task)
    - Optimize for accurate predictions
    
    In our simplified context:
    - Take z_content and z_slots (factorized latent)
    - Predict z_content from a summarized representation of z_slots
    - This forces the model to learn meaningful representations
    
    The architecture learns by minimizing the prediction error between
    the predicted content embedding and the actual content embedding,
    forcing the slot summary to capture all necessary information
    for content reconstruction.
    """
    
    def __init__(self, latent_dim: int, prediction_dim: int = 32, seed: int = 42):
        """
        Initialize JEPA layer with projection parameters.
        
        Args:
            latent_dim: Dimensionality of the latent embeddings (z_content, z_slots)
            prediction_dim: Dimensionality of the prediction intermediate space
            seed: Random seed for parameter initialization
        """
        self.latent_dim = latent_dim
        self.prediction_dim = prediction_dim
        self.rng = np.random.default_rng(seed)
        
        # projections for query, key, value (simplified self-attention-like)
        self.W_query = self.rng.normal(0, 0.1, (latent_dim, prediction_dim))
        self.W_key = self.rng.normal(0, 0.1, (latent_dim, prediction_dim))
        self.W_value = self.rng.normal(0, 0.1, (latent_dim, prediction_dim))
        
        # Prediction head: projects slot summary to latent_dim
        # then predicts content embedding
        self.W_slot_summary = self.rng.normal(0, 0.1, (latent_dim, latent_dim))
        self.b_slot_summary = np.zeros(latent_dim)
        
        # Prediction head: takes predicted content embedding dimensions
        # and maps back to latent space
        self.W_predict = self.rng.normal(0, 0.1, (prediction_dim, latent_dim))
        self.b_predict = np.zeros(latent_dim)
    
    def forward(self, Z_content: np.ndarray, Z_slots: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Forward pass do JEPA layer.
        
        The JEPA prediction task:
        - Input: Z_content (actual content embedding) and Z_slots (slot representations)
        - Goal: Predict Z_content from Z_slots
        - Force: Learning meaningful representations in both z_content and z_slots
        
        Args:
            Z_content: Embedding do conteúdo (z_content), shape (batch, latent_dim)
            Z_slots: Embedding dos slots, shape (batch, latent_dim) after reduction
                      (typically mean-pooled from n_slots x latent_dim)
            
        Returns:
            Dict com:
            - prediction: Predição de Z_content a partir de Z_slots, shape (batch, latent_dim)
            - actual: Z_content real (target), shape (batch, latent_dim)
            - embedding_content: Representation content (same as Z_content)
            - embedding_slots: Representation slots (the summarized version used)
            - attention_weights: Peso de atenção simplificado (batch, batch)
            
        Example:
            >>> jepa = JEPALayer(latent_dim=64, prediction_dim=32)
            >>> Z_content = np.random.randn(16, 64)  # batch of 16, 64-dim content
            >>> Z_slots = np.random.randn(16, 64)    # batch of 16, 64-dim slot summary
            >>> output = jepa.forward(Z_content, Z_slots)
            >>> print(output['prediction'].shape)  # (16, 64)
            >>> print(output['actual'].shape)      # (16, 64)
        """
        batch_size = Z_content.shape[0]
        
        # Ensure Z_slots has the right dimension
        # If projection needed, apply it
        if Z_slots.shape[1] != self.latent_dim:
            W_proj = self.rng.normal(0, 0.1, (Z_slots.shape[1], self.latent_dim))
            b_proj = np.zeros(self.latent_dim)
            Z_slots = Z_slots @ W_proj + b_proj
        
        # Now Z_slots has shape (batch, latent_dim)
        slot_summary = Z_slots  # already (batch, latent_dim)
        
        # Projections using the slot summary
        query = Z_content @ self.W_query  # (batch, prediction_dim)
        key = slot_summary @ self.W_key        # (batch, prediction_dim)
        value = slot_summary @ self.W_value      # (batch, prediction_dim)
        
        # Attention-like weighting (simplified)
        # score = query · key, then softmax
        scores = query @ key.T / np.sqrt(self.W_query.shape[1])  # (batch, batch)
        attention_weights = softmax(scores, axis=-1)  # (batch, batch)
        
        # Context vector: weighted sum of values
        context = attention_weights @ value  # (batch, prediction_dim)
        
        # Prediction: predict Z_content from the context
        prediction = context @ self.W_predict + self.b_predict  # (batch, latent_dim)
        
        return {
            'prediction': prediction,
            'actual': Z_content.copy(),
            'embedding_content': Z_content,
            'embedding_slots': slot_summary,
            'attention_weights': attention_weights
        }
    
    def compute_prediction_loss(self, Z_content: np.ndarray, Z_slots: np.ndarray) -> float:
        """
        Compute the JEPA prediction loss: MSE between predicted and actual content.
        
        This is the core training objective of JEPA:
        L = ||prediction - actual||^2 = MSE(prediction, actual)
        
        Lower loss means the slot summary Z_slots captures sufficient
        information to reconstruct Z_content, meaning meaningful
        representations have been learned.
        
        Args:
            Z_content: Actual content embedding, shape (batch, latent_dim)
            Z_slots: Slot summary embedding, shape (batch, latent_dim)
            
        Returns:
            Mean squared error loss (scalar)
        """
        output = self.forward(Z_content, Z_slots)
        prediction = output['prediction']
        actual = output['actual']
        
        mse_loss = np.mean((prediction - actual) ** 2)
        return mse_loss
    
    def get_params(self) -> Dict[str, np.ndarray]:
        """Return all learnable parameters of the JEPA layer."""
        return {
            'W_query': self.W_query.copy(),
            'W_key': self.W_key.copy(),
            'W_value': self.W_value.copy(),
            'W_slot_summary': self.W_slot_summary.copy(),
            'W_predict': self.W_predict.copy(),
            'b_slot_summary': self.b_slot_summary.copy(),
            'b_predict': self.b_predict.copy()
        }
    
    def set_params(self, params: Dict[str, np.ndarray]) -> None:
        """Set all learnable parameters of the JEPA layer."""
        self.W_query = params.get('W_query', self.W_query)
        self.W_key = params.get('W_key', self.W_key)
        self.W_value = params.get('W_value', self.W_value)
        self.W_slot_summary = params.get('W_slot_summary', self.W_slot_summary)
        self.W_predict = params.get('W_predict', self.W_predict)
        self.b_slot_summary = params.get('b_slot_summary', self.b_slot_summary)
        self.b_predict = params.get('b_predict', self.b_predict)


# ============================================================
# Quick test block
# ============================================================

if __name__ == "__main__":
    import sys
    
    print("Testing JEPA standalone module...")
    
    # Initialize JEPA layer
    jepa = JEPALayer(latent_dim=32, prediction_dim=16)
    
    # Test with batch of 8 samples
    Z_content = np.random.randn(8, 32)  # batch of 8, 32-dim content
    Z_slots = np.random.randn(8, 32)    # batch of 8, 32-dim slot summary
    
    # Forward pass
    output = jepa.forward(Z_content, Z_slots)
    
    # Check shapes
    assert output['prediction'].shape == Z_content.shape, \
        f"Prediction shape mismatch: {output['prediction'].shape} vs {Z_content.shape}"
    assert output['actual'].shape == Z_content.shape, \
        f"Actual shape mismatch: {output['actual'].shape} vs {Z_content.shape}"
    assert output['embedding_content'].shape == Z_content.shape, \
        f"Embedding content shape mismatch"
    assert output['embedding_slots'].shape == Z_slots.shape, \
        f"Embedding slots shape mismatch"
    assert output['attention_weights'].shape == (8, 8), \
        f"Attention weights shape mismatch: {output['attention_weights'].shape}"
    
    print(f"✓ Prediction shape: {output['prediction'].shape}")
    print(f"✓ Actual shape: {output['actual'].shape}")
    print(f"✓ Embedding content shape: {output['embedding_content'].shape}")
    print(f"✓ Embedding slots shape: {output['embedding_slots'].shape}")
    print(f"✓ Attention weights shape: {output['attention_weights'].shape}")
    
    # Compute loss
    loss = jepa.compute_prediction_loss(Z_content, Z_slots)
    print(f"✓ Prediction loss (MSE): {loss:.6f}")
    
    # Test params
    params = jepa.get_params()
    expected_keys = ['W_query', 'W_key', 'W_value', 'W_slot_summary', 'W_predict', 
                     'b_slot_summary', 'b_predict']
    for key in expected_keys:
        assert key in params, f"Missing parameter: {key}"
        print(f"✓ Parameter {key}: shape {params[key].shape}")
    
    # Test set_params
    jepa.set_params(params)
    print(f"✓ set_params executed successfully")
    
    # Test loss computation after set_params
    loss2 = jepa.compute_prediction_loss(Z_content, Z_slots)
    print(f"✓ Loss after set_params: {loss2:.6f}")
    
    print("\n✅ All JEPA standalone tests passed!")
    print("\nModule can be imported as:")
    print("  from jepa_standalone import JEPALayer, compute_prediction_loss")
    print("\nKey methods:")
    print("  - jepa.forward(Z_content, Z_slots) -> prediction task output")
    print("  - jepa.compute_prediction_loss(Z_content, Z_slots) -> MSE loss")
    print("  - jepa.get_params() / jepa.set_params() -> parameter management")
