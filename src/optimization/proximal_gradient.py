"""
Proximal Gradient Methods for MC-VMSR (Theorem 3.5)
Implements: C^{k+1} = prox_{gamma*lambda*M_theta}(C^k - gamma*grad f(C^k))
"""
import torch
import torch.nn.functional as F
from typing import Dict, Callable, Optional, Tuple
import numpy as np


class ProximalGradientOptimizer:
    """
    Proximal Gradient Descent for color parameter optimization (Inner Loop)
    
    Solves: min_C { f(C) + lambda*R(C) } where:
    - f(C) = ||R(C) - I||^2 (data fidelity)
    - R(C) = phi_theta(C) + (lambda_C/2)||C||^2 (ICNN regularization)
    
    Theorem 3.5 guarantees linear convergence with rate rho = (1 + gamma*mu_T)^{-1}
    """
    
    def __init__(self, 
                 regularizer: torch.nn.Module,
                 lambda_reg: float = 0.1,
                 gamma: Optional[float] = None,
                 max_iters: int = 100,
                 tol: float = 1e-6,
                 verbose: bool = False):
        """
        Args:
            regularizer: ICNN regularizer (M_theta in paper)
            lambda_reg: Regularization weight (lambda in Eq. 3)
            gamma: Step size (if None, auto-compute from Lipschitz constant)
            max_iters: Maximum proximal gradient iterations
            tol: Convergence tolerance for ||C^{k+1} - C^k||
            verbose: Print iteration info
        """
        self.regularizer = regularizer
        self.lambda_reg = lambda_reg
        self.gamma = gamma
        self.max_iters = max_iters
        self.tol = tol
        self.verbose = verbose
        
        # Convergence history
        self.history = {
            'objective': [],
            'residual': [],  # ||C^{k+1} - C^k||
            'gradient_norm': [],
            'theoretical_rate': None,
            'empirical_rate': []
        }
    
    def compute_gradient_f(self, 
                          C: torch.Tensor, 
                          renderer: torch.nn.Module,
                          camera_params: Dict,
                          gt_image: torch.Tensor,
                          gaussians: Dict) -> torch.Tensor:
        """
        Compute gradient of data fidelity term: grad f(C) = 2*R^T(R*C - I)
        
        This is the gradient of ||R(C) - I||^2 w.r.t. colors C.
        """
        # Ensure C requires grad for this computation
        C_temp = C.detach().requires_grad_(True)
        
        # Forward rendering: R(C)
        rendered = renderer(C_temp, camera_params, gaussians)
        
        # Compute loss
        residual = rendered - gt_image
        loss = (residual ** 2).sum()
        
        # Backprop to get gradient
        grad = torch.autograd.grad(loss, C_temp)[0]
        
        return grad
    
    def proximal_operator(self, 
                         z: torch.Tensor, 
                         gamma: float,
                         num_inner_steps: int = 5,
                         lr: float = 0.01) -> torch.Tensor:
        """
        Compute proximal operator: prox_{gamma*lambda*R}(z)
        
        Solves: argmin_x { (1/2)||x - z||^2 + gamma*lambda*R(x) }
        where R(x) = phi_theta(x) + (lambda_C/2)||x||^2
        
        We solve this using gradient descent on the proximal objective.
        
        Args:
            z: Input tensor (C_half from gradient step)
            gamma: Step size
            num_inner_steps: Iterations for solving subproblem
            lr: Learning rate for subproblem optimization
            
        Returns:
            x: Solution to proximal subproblem
        """
        x = z.clone().requires_grad_(True)
        optimizer = torch.optim.Adam([x], lr=lr)
        
        for _ in range(num_inner_steps):
            optimizer.zero_grad()
            
            # (1/2)||x - z||^2
            quadratic = 0.5 * F.mse_loss(x, z, reduction='sum')
            
            # gamma * lambda * R(x)
            # R(x) includes ICNN potential and strong monotonicity term
            reg_term = self.regularizer(x).sum()
            
            loss = quadratic + gamma * self.lambda_reg * reg_term
            
            loss.backward()
            optimizer.step()
            
            # Optional: clamp to reasonable range for stability
            with torch.no_grad():
                x.clamp_(-10, 10)
        
        return x.detach()
    
    def compute_step_size(self, 
                         lipschitz_constant: Optional[float] = None,
                         mu_T: Optional[float] = None) -> float:
        """
        Compute step size gamma satisfying gamma < 2/L (Theorem 3.5)
        
        If mu_T is provided, we can use a more aggressive step size,
        but the theory requires gamma < 2/L for convergence.
        
        Args:
            lipschitz_constant: L = 2*lambda_max(W) (from Lemma 2.4)
            mu_T: Strong monotonicity modulus (optional)
            
        Returns:
            gamma: Step size in (0, 2/L)
        """
        if self.gamma is not None:
            return self.gamma
        
        if lipschitz_constant is None:
            # Conservative default
            lipschitz_constant = 1000.0
        
        # Safe step size: gamma = 1.8 / L < 2/L
        gamma = 1.8 / lipschitz_constant
        
        if self.verbose:
            print(f"Step size: gamma = {gamma:.6f} (L = {lipschitz_constant:.2f})")
        
        return gamma
    
    def step(self,
            C_current: torch.Tensor,
            renderer: torch.nn.Module,
            camera_params: Dict,
            gt_image: torch.Tensor,
            gaussians: Dict,
            lipschitz_constant: Optional[float] = None) -> Tuple[torch.Tensor, Dict]:
        """
        Single proximal gradient step:
        1. Gradient step: C_half = C - gamma * grad f(C)
        2. Proximal step: C_new = prox_{gamma*lambda*R}(C_half)
        
        Returns:
            C_new: Updated parameters
            metrics: Dict with 'objective', 'residual', etc.
        """
        # Compute step size
        gamma = self.compute_step_size(lipschitz_constant)
        
        # Step 1: Compute gradient
        grad_f = self.compute_gradient_f(C_current, renderer, camera_params, 
                                        gt_image, gaussians)
        
        # Step 2: Gradient descent step
        C_half = C_current - gamma * grad_f
        
        # Step 3: Proximal operator (solving subproblem)
        C_new = self.proximal_operator(C_half, gamma)
        
        # Compute metrics
        with torch.no_grad():
            # Objective value for monitoring
            rendered = renderer(C_new, camera_params, gaussians)
            data_term = F.mse_loss(rendered, gt_image).item()
            reg_term = self.regularizer(C_new).mean().item()
            objective = data_term + self.lambda_reg * reg_term
            
            # Residual (convergence check)
            residual = torch.norm(C_new - C_current).item()
            
            # Gradient norm
            grad_norm = torch.norm(grad_f).item()
        
        metrics = {
            'objective': objective,
            'data_term': data_term,
            'reg_term': reg_term,
            'residual': residual,
            'grad_norm': grad_norm,
            'gamma': gamma
        }
        
        return C_new, metrics
    
    def solve(self,
             C_init: torch.Tensor,
             renderer: torch.nn.Module,
             camera_params: Dict,
             gt_image: torch.Tensor,
             gaussians: Dict,
             lipschitz_constant: Optional[float] = None,
             mu_T: Optional[float] = None) -> Tuple[torch.Tensor, Dict]:
        """
        Full proximal gradient optimization (inner loop)
        
        Iterates until convergence or max_iters, implementing Theorem 3.5.
        
        Args:
            C_init: Initial color parameters [N, 3]
            renderer: GaussianRenderer instance
            camera_params: Camera configuration
            gt_image: Ground truth image [H, W, 3]
            gaussians: Gaussian parameters dict
            lipschitz_constant: L for step size selection
            mu_T: Strong monotonicity modulus (for theoretical rate)
            
        Returns:
            C_opt: Optimized parameters
            info: Dict with convergence info and history
        """
        C = C_init.clone()
        
        # Compute theoretical convergence rate (Theorem 3.5)
        gamma = self.compute_step_size(lipschitz_constant, mu_T)
        if mu_T is not None:
            rho_theory = 1.0 / (1.0 + gamma * mu_T)
            self.history['theoretical_rate'] = rho_theory
            if self.verbose:
                print(f"Theoretical convergence rate: rho = {rho_theory:.4f}")
        
        # Optimization loop
        for k in range(self.max_iters):
            C_new, metrics = self.step(C, renderer, camera_params, gt_image, 
                                      gaussians, lipschitz_constant)
            
            # Log history
            self.history['objective'].append(metrics['objective'])
            self.history['residual'].append(metrics['residual'])
            self.history['gradient_norm'].append(metrics['grad_norm'])
            
            # Compute empirical convergence rate
            if k > 0:
                if self.history['residual'][-2] > 1e-10:
                    rho_emp = self.history['residual'][-1] / self.history['residual'][-2]
                    self.history['empirical_rate'].append(rho_emp)
            
            # Check convergence
            if metrics['residual'] < self.tol:
                if self.verbose:
                    print(f"Converged at iteration {k}, residual = {metrics['residual']:.2e}")
                break
            
            # Update for next iteration
            C = C_new
            
            if self.verbose and k % 10 == 0:
                print(f"Iter {k}: obj={metrics['objective']:.4f}, "
                      f"res={metrics['residual']:.4e}, "
                      f"grad={metrics['grad_norm']:.4f}")
        
        # Final metrics
        info = {
            'iterations': k + 1,
            'final_objective': self.history['objective'][-1],
            'final_residual': self.history['residual'][-1],
            'converged': metrics['residual'] < self.tol,
            'history': self.history,
            'gamma': gamma
        }
        
        if self.history['empirical_rate']:
            info['avg_empirical_rate'] = np.mean(self.history['empirical_rate'])
        
        return C, info


class AcceleratedProximalGradient(ProximalGradientOptimizer):
    """
    Nesterov Accelerated Proximal Gradient (FISTA)
    
    Potentially faster convergence while maintaining theoretical guarantees
    for strongly convex problems (when lambda_C > 0 in ICNN).
    """
    
    def __init__(self, *args, momentum: float = 0.9, **kwargs):
        super().__init__(*args, **kwargs)
        self.momentum = momentum
        self.y = None  # Auxiliary variable
        self.t = 1.0   # Momentum parameter
    
    def solve(self, *args, **kwargs):
        """FISTA iteration with momentum"""
        # Reset momentum
        self.y = None
        self.t = 1.0
        
        return super().solve(*args, **kwargs)
    
    def step(self, C_current, *args, **kwargs):
        """Single FISTA step with momentum"""
        if self.y is None:
            self.y = C_current.clone()
        
        # Store previous y
        y_old = self.y.clone()
        
        # Perform proximal gradient step on y
        C_new, metrics = super().step(self.y, *args, **kwargs)
        
        # Momentum update
        t_new = (1 + np.sqrt(1 + 4 * self.t**2)) / 2
        momentum = (self.t - 1) / t_new
        
        self.y = C_new + momentum * (C_new - C_current)
        self.t = t_new
        
        return C_new, metrics


def verify_convergence_rate(history: Dict, 
                           theoretical_rate: float,
                           tolerance: float = 0.05) -> bool:
    """
    Verify that empirical convergence matches Theorem 3.5 prediction
    
    Args:
        history: Optimization history with 'residual' key
        theoretical_rate: rho_theory = (1 + gamma*mu_T)^{-1}
        tolerance: Acceptable relative error
        
    Returns:
        verified: True if |rho_emp - rho_theory| / rho_theory < tolerance
    """
    if len(history.get('empirical_rate', [])) < 5:
        return False
    
    # Average empirical rate (excluding first few iterations)
    rho_emp = np.mean(history['empirical_rate'][3:])
    rho_theory = theoretical_rate
    
    relative_error = abs(rho_emp - rho_theory) / (rho_theory + 1e-8)
    
    print(f"Convergence rate verification:")
    print(f"  Theoretical: {rho_theory:.4f}")
    print(f"  Empirical:   {rho_emp:.4f}")
    print(f"  Relative error: {relative_error:.2%}")
    
    return relative_error < tolerance


def linesearch_step_size(C: torch.Tensor,
                        grad: torch.Tensor,
                        renderer: torch.nn.Module,
                        camera_params: Dict,
                        gt_image: torch.Tensor,
                        gaussians: Dict,
                        regularizer: torch.nn.Module,
                        lambda_reg: float,
                        gamma_init: float = 1.0,
                        beta: float = 0.5,
                        c: float = 0.1) -> float:
    """
    Backtracking line search for step size (alternative to fixed Lipschitz)
    
    Ensures sufficient decrease condition:
    f(C - gamma*grad) <= f(C) - c*gamma*||grad||^2
    
    Returns:
        gamma: Appropriate step size
    """
    gamma = gamma_init
    C_current = C.clone()
    
    f_current = compute_objective(C_current, renderer, camera_params, 
                                 gt_image, gaussians, regularizer, lambda_reg)
    
    for _ in range(20):  # Max 20 backtracking steps
        C_trial = C_current - gamma * grad
        
        f_trial = compute_objective(C_trial, renderer, camera_params,
                                   gt_image, gaussians, regularizer, lambda_reg)
        
        # Armijo condition
        if f_trial <= f_current - c * gamma * (grad**2).sum():
            return gamma
        
        gamma *= beta
    
    return gamma * beta  # Return smallest attempted


def compute_objective(C: torch.Tensor,
                     renderer: torch.nn.Module,
                     camera_params: Dict,
                     gt_image: torch.Tensor,
                     gaussians: Dict,
                     regularizer: torch.nn.Module,
                     lambda_reg: float) -> float:
    """Compute full objective: f(C) + lambda*R(C)"""
    with torch.no_grad():
        rendered = renderer(C, camera_params, gaussians)
        data_loss = F.mse_loss(rendered, gt_image).item()
        reg_loss = regularizer(C).mean().item()
        return data_loss + lambda_reg * reg_loss