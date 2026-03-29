"""
Monotone Operator Network (MON) - Complete Architecture
Combines ICNN regularization with optional residual connections
"""
import torch
import torch.nn as nn
from .icnn_regularizer import ICNNRegularizer


class MonotoneOperatorNetwork(nn.Module):
    """
    Full Monotone Operator Network as described in Section 3.1.
    
    Implements: M_theta(C) = nabla phi_theta(C) + lambda_C * C
    where phi_theta is an ICNN.
    
    This ensures:
    1. Monotonicity: <M(x) - M(y), x - y> >= 0
    2. Strong monotonicity if lambda_C > 0: >= lambda_C ||x-y||^2
    """
    def __init__(self, input_dim, config=None):
        super().__init__()
        
        config = config or {}
        hidden_dims = config.get('hidden_dims', [256, 256, 256, 256])
        lambda_c = config.get('lambda_c', 0.01)
        use_residual = config.get('use_residual', False)
        
        self.input_dim = input_dim
        self.use_residual = use_residual
        
        # Main ICNN regularizer
        self.icnn = ICNNRegularizer(
            input_dim=input_dim,
            hidden_dims=hidden_dims,
            lambda_c=lambda_c
        )
        
        # Optional: Residual connection for expressiveness
        # Note: Residual must preserve monotonicity
        if use_residual:
            self.residual_scale = nn.Parameter(torch.tensor(0.01))
        
    def forward(self, C):
        """
        Forward pass returns the potential (for loss computation)
        """
        return self.icnn(C)
    
    def operator(self, C):
        """
        Apply monotone operator M_theta to C.
        This is used in the optimality condition.
        
        Returns M_theta(C) = nabla phi_theta(C) + lambda_C * C
        """
        grad = self.icnn.gradient(C)
        
        if self.use_residual:
            # Add small residual: ensures monotonicity if scale is small enough
            grad = grad + torch.tanh(self.residual_scale) * C
        
        return grad
    
    def monotonicity_loss(self, C1, C2):
        """
        Verification loss: ensures <M(C1) - M(C2), C1 - C2> >= 0
        
        This can be used as a sanity check during training.
        """
        M1 = self.operator(C1)
        M2 = self.operator(C2)
        
        diff_M = M1 - M2
        diff_C = C1 - C2
        
        inner_prod = (diff_M * diff_C).sum(dim=1).mean()
        
        # We want this to be >= 0 (monotonicity)
        # Return negative as loss to minimize
        return -torch.clamp(inner_prod, max=0)
    
    def project_weights(self):
        """Project to maintain monotonicity constraints"""
        self.icnn.project_weights()


class LipschitzRegularizer(nn.Module):
    """
    Baseline: Lipschitz-constrained network (not monotone)
    Used for ablation study (Table 3) to show monotonicity is essential.
    
    Uses spectral normalization instead of ICNN constraints.
    """
    def __init__(self, input_dim, hidden_dims=[256, 256, 256, 256]):
        super().__init__()
        
        self.layers = nn.ModuleList()
        prev_dim = input_dim
        
        for h_dim in hidden_dims:
            layer = nn.utils.spectral_norm(nn.Linear(prev_dim, h_dim))
            self.layers.append(layer)
            prev_dim = h_dim
        
        self.output = nn.utils.spectral_norm(nn.Linear(prev_dim, 1))
        
        # Lipschitz constant target
        self.lipschitz_const = 1.0
    
    def forward(self, C):
        z = C
        for layer in self.layers:
            z = torch.relu(layer(z))
        return self.output(z)
    
    def gradient(self, C):
        C = C.requires_grad_(True)
        output = self.forward(C)
        return torch.autograd.grad(output.sum(), C, create_graph=True)[0]
    
    # No projection needed for spectral norm (enforced via hooks)
    def project_weights(self):
        pass