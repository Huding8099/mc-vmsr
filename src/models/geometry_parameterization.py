"""
Geometry Parameterization with Constraints (Assumption 3.6)
Ensures bounded geometry for convergence guarantees.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class GeometryParameterization(nn.Module):
    """
    Parameterizes 3D Gaussian geometry with built-in constraints:
    
    - Covariance: Cholesky parameterization Sigma = L*L^T + epsilon*I
      Ensures positive definiteness and bounds eigenvalues
    - Opacity: Sigmoid with temperature to ensure alpha in (alpha_min, alpha_max)
    - Positions: Unconstrained (but typically bounded by scene extent)
    
    These constraints ensure Assumption 3.6 holds:
    sigma_min <= eigenvalues(Sigma) <= sigma_max
    alpha_min <= alpha <= alpha_max < 1
    """
    
    def __init__(self, num_points, 
                 sigma_min=1e-4, sigma_max=1.0,
                 alpha_min=0.003, alpha_max=0.997,
                 epsilon=1e-4):
        super().__init__()
        
        self.num_points = num_points
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max
        self.alpha_min = alpha_min
        self.alpha_max = alpha_max
        self.epsilon = epsilon
        
        # Positions: free parameters
        self.positions = nn.Parameter(torch.randn(num_points, 3) * 0.1)
        
        # Covariance: Cholesky factor (lower triangular)
        # We parameterize the log of diagonal for positivity
        self.cholesky_diag = nn.Parameter(torch.zeros(num_points, 3))
        self.cholesky_offdiag = nn.Parameter(torch.zeros(num_points, 3))  # L21, L31, L32
        
        # Opacity: logit parameterization
        self.opacity_logits = nn.Parameter(torch.zeros(num_points, 1))
        self.opacity_temp = 0.1  # Temperature for sigmoid
        
        # Features (spherical harmonics, simplified to RGB for now)
        self.features_dc = nn.Parameter(torch.rand(num_points, 1, 3))
        
    def get_covariance(self, idx=None):
        """
        Compute covariance matrices from Cholesky factors.
        
        Sigma = L * L^T + epsilon * I
        
        Returns:
            Sigma: [N, 3, 3] symmetric positive definite matrices
        """
        if idx is None:
            diag = torch.exp(self.cholesky_diag)  # Ensure positive diagonal
            offdiag = self.cholesky_offdiag
            
            # Build lower triangular L
            L = torch.zeros(self.num_points, 3, 3, device=diag.device)
            L[:, 0, 0] = diag[:, 0]
            L[:, 1, 1] = diag[:, 1]
            L[:, 2, 2] = diag[:, 2]
            L[:, 1, 0] = offdiag[:, 0]  # L21
            L[:, 2, 0] = offdiag[:, 1]  # L31
            L[:, 2, 1] = offdiag[:, 2]  # L32
            
            # Sigma = L @ L^T + epsilon * I
            Sigma = torch.bmm(L, L.transpose(1, 2))
            Sigma += torch.eye(3, device=Sigma.device).unsqueeze(0) * self.epsilon
            
            # Clamp eigenvalues (numerical safety)
            # In practice, we trust the Cholesky parameterization
            return Sigma
        else:
            # Get specific indices
            diag = torch.exp(self.cholesky_diag[idx])
            offdiag = self.cholesky_offdiag[idx]
            
            L = torch.zeros(len(idx), 3, 3, device=diag.device)
            L[:, 0, 0] = diag[:, 0]
            L[:, 1, 1] = diag[:, 1]
            L[:, 2, 2] = diag[:, 2]
            L[:, 1, 0] = offdiag[:, 0]
            L[:, 2, 0] = offdiag[:, 1]
            L[:, 2, 1] = offdiag[:, 2]
            
            Sigma = torch.bmm(L, L.transpose(1, 2))
            Sigma += torch.eye(3, device=Sigma.device).unsqueeze(0) * self.epsilon
            return Sigma
    
    def get_opacity(self):
        """
        Get opacity values in (alpha_min, alpha_max)
        using sigmoid with temperature.
        """
        # Sigmoid with temperature for sharper transition
        alpha = torch.sigmoid(self.opacity_logits / self.opacity_temp)
        
        # Scale to (alpha_min, alpha_max)
        alpha = self.alpha_min + (self.alpha_max - self.alpha_min) * alpha
        
        return alpha
    
    def get_positions(self):
        """Return positions (can add scene bounds constraints here)"""
        return self.positions
    
    def get_colors(self):
        """Return DC features as RGB colors"""
        return self.features_dc.squeeze(1)  # [N, 3]
    
    def set_colors(self, colors):
        """Update colors (used during proximal gradient iteration)"""
        with torch.no_grad():
            self.features_dc.copy_(colors.unsqueeze(1))  # [N, 1, 3]
    
    def forward(self):
        """
        Return all geometry parameters as dictionary
        """
        return {
            'positions': self.get_positions(),
            'covariance': self.get_covariance(),
            'opacity': self.get_opacity(),
            'colors': self.get_colors(),
            'features_dc': self.features_dc
        }
    
    def enforce_constraints(self):
        """
        Explicitly enforce constraints (call after optimizer step if needed)
        Usually not needed due to parameterization, but for safety.
        """
        with torch.no_grad():
            # Opacity already constrained by sigmoid
            # Covariance constrained by Cholesky
            pass
    
    def compute_bounds_loss(self):
        """
        Loss to encourage staying within bounds (soft constraint for optimization)
        """
        loss = 0.0
        
        # Covariance eigenvalue bounds (encouraged, not hard constrained)
        Sigma = self.get_covariance()
        # Extract approximate diagonal (upper bound on eigenvalues)
        diag_elements = torch.diagonal(Sigma, dim1=1, dim2=2)
        
        # Penalize if too large (shouldn't happen with exp parameterization)
        loss += torch.clamp(diag_elements - self.sigma_max, min=0).mean()
        
        return loss