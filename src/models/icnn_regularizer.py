"""
ICNN-based Monotone Regularizer (Equation 2 in paper)
M_theta(C) = nabla phi_theta(C) + lambda_C * C
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ICNNRegularizer(nn.Module):
    """
    Input-Convex Neural Network for convex potential phi_theta.
    Ensures monotonicity by construction (Proposition 3.1).
    
    Architecture: 4 layers, 256 hidden units (Sec 4.1)
    """
    def __init__(self, input_dim, hidden_dims=[256, 256, 256, 256], lambda_c=0.01):
        super().__init__()
        self.input_dim = input_dim
        
        # Build ICNN layers
        # Layer 1: no constraints (input layer)
        self.layer1 = nn.Linear(input_dim, hidden_dims[0])
        
        # Layers 2+: non-negative weights for convexity
        self.hidden_layers = nn.ModuleList()
        for i in range(1, len(hidden_dims)):
            layer = nn.Linear(hidden_dims[i-1], hidden_dims[i])
            # Initialize with positive weights
            nn.init.uniform_(layer.weight, 0, 0.1)
            nn.init.zeros_(layer.bias)
            self.hidden_layers.append(layer)
        
        # Output layer (non-negative weights)
        self.output_layer = nn.Linear(hidden_dims[-1], 1)
        nn.init.uniform_(self.output_layer.weight, 0, 0.1)
        nn.init.zeros_(self.output_layer.bias)
        
        # Strong monotonicity coefficient lambda_C (learnable but clamped)
        self.lambda_c_param = nn.Parameter(torch.tensor(lambda_c))
        
    def forward(self, C):
        """
        Compute convex potential phi_theta(C) + (lambda_C/2)||C||^2
        
        Args:
            C: [batch_size, input_dim] color parameters
            
        Returns:
            potential: [batch_size, 1] scalar potential values
        """
        # First layer (no constraint)
        z = F.relu(self.layer1(C))
        
        # Hidden layers with non-negative weights
        for layer in self.hidden_layers:
            # Enforce non-negativity during forward pass
            weight = F.relu(layer.weight)
            z = F.linear(z, weight, layer.bias)
            z = F.relu(z)
        
        # Output layer (non-negative weights)
        weight_out = F.relu(self.output_layer.weight)
        phi = F.linear(z, weight_out, self.output_layer.bias)
        
        # Add strong monotonicity term: (lambda_C/2) * ||C||^2
        lambda_c = F.softplus(self.lambda_c_param)  # Ensure positive
        monotonicity_term = 0.5 * lambda_c * torch.sum(C**2, dim=1, keepdim=True)
        
        return phi + monotonicity_term
    
    def gradient(self, C):
        """
        Compute gradient: M_theta(C) = nabla phi_theta(C) + lambda_C * C
        
        This is the monotone operator used in the proximal algorithm.
        
        Args:
            C: [batch_size, input_dim] requiring gradient
            
        Returns:
            grad: [batch_size, input_dim] gradient
        """
        C = C.requires_grad_(True)
        potential = self.forward(C)
        grad = torch.autograd.grad(
            potential.sum(), C, create_graph=True
        )[0]
        return grad
    
    def project_weights(self):
        """
        Project weights to ensure non-negativity (call after optimizer.step())
        Critical for maintaining monotonicity by construction.
        """
        with torch.no_grad():
            # Project hidden layer weights
            for layer in self.hidden_layers:
                layer.weight.clamp_(min=0)
            
            # Project output layer weights
            self.output_layer.weight.clamp_(min=0)
            
            # Ensure lambda_C >= 0.01 (softplus(-4.6) ≈ 0.01)
            self.lambda_c_param.clamp_(min=-4.6)


class FastICNNRegularizer(nn.Module):
    """
    Simplified ICNN without bias terms for faster computation.
    Used for ablation studies.
    """
    def __init__(self, input_dim, hidden_dim=256, num_layers=4, lambda_c=0.01):
        super().__init__()
        
        self.layers = nn.ModuleList()
        prev_dim = input_dim
        
        for _ in range(num_layers):
            layer = nn.Linear(prev_dim, hidden_dim, bias=False)
            nn.init.uniform_(layer.weight, 0, 0.1)
            self.layers.append(layer)
            prev_dim = hidden_dim
        
        self.output = nn.Linear(prev_dim, 1, bias=False)
        nn.init.uniform_(self.output.weight, 0, 0.1)
        
        self.lambda_c = nn.Parameter(torch.tensor(lambda_c))
    
    def forward(self, C):
        z = C
        for i, layer in enumerate(self.layers):
            if i == 0:
                z = F.relu(layer(z))
            else:
                z = F.relu(F.linear(z, F.relu(layer.weight)))
        
        weight_out = F.relu(self.output.weight)
        phi = F.linear(z, weight_out)
        
        return phi + 0.5 * F.softplus(self.lambda_c) * (C**2).sum(dim=1, keepdim=True)
    
    def project_weights(self):
        with torch.no_grad():
            for layer in self.layers[1:]:
                layer.weight.clamp_(min=0)
            self.output.weight.clamp_(min=0)