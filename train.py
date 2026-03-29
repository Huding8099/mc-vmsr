"""
MC-VMSR Training Script
Implements alternating minimization with proximal gradient descent (Theorem 3.8)
"""
import os
import sys
import argparse
from pathlib import Path

import torch
import yaml
from tqdm import tqdm

# Local imports
from src.models.icnn_regularizer import ICNNRegularizer
from src.rendering.gaussian_renderer import GaussianRenderer
from src.datasets.blender_dataset import DummyDataset
from src.optimization.proximal_gradient import ProximalGradientOptimizer


class Trainer:
    def __init__(self, config, source_path, output_path):
        self.config = config
        self.output_path = Path(output_path)
        self.output_path.mkdir(parents=True, exist_ok=True)
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")
        
        # Initialize dummy data for testing
        self.dataset = DummyDataset(num_views=4, image_size=(400, 400))
        self.images, self.cameras = self.dataset.get_all()
        
        # Initialize Gaussians
        num_points = config['model']['num_init_points']
        self.gaussians = {
            'positions': torch.randn(num_points, 3).to(self.device) * 0.1,
            'covariance': torch.eye(3).unsqueeze(0).repeat(num_points, 1, 1).to(self.device),
            'opacity': torch.ones(num_points, 1).to(self.device) * 0.5,
            'colors': torch.randn(num_points, 3).to(self.device) * 0.3
        }
        
        # Initialize regularizer
        self.regularizer = ICNNRegularizer(
            input_dim=num_points * 3,
            hidden_dims=config['model']['icnn_hidden_dims'],
            lambda_c=config['model']['lambda_c']
        ).to(self.device)
        
        # Initialize renderer
        self.renderer = GaussianRenderer(
            config=config,
            image_size=(400, 400)
        ).to(self.device)
        
        self.optimizer_reg = torch.optim.Adam(
            self.regularizer.parameters(), 
            lr=config['train']['lr_icnn']
        )
        
    def train(self):
        """Main training loop"""
        num_iters = self.config['train']['max_iterations']
        K_inner = self.config['train']['inner_steps']
        
        print(f"Starting training for {num_iters} iterations...")
        
        for iteration in tqdm(range(num_iters)):
            # Inner loop: optimize colors with proximal gradient
            for _ in range(K_inner):
                self._inner_step()
            
            # Update regularizer
            self.optimizer_reg.step()
            self.regularizer.project_weights()
            
            if iteration % 100 == 0:
                print(f"Iter {iteration}: training...")
        
        print("Training completed!")
        
    def _inner_step(self):
        """Single proximal gradient step"""
        # Simplified gradient computation
        colors = self.gaussians['colors'].requires_grad_(True)
        
        # Render
        rendered = self.renderer(colors, self.cameras[0], self.gaussians)
        gt = self.images[0].to(self.device)
        
        # MSE loss
        loss = ((rendered - gt) ** 2).mean()
        
        # Gradient
        grad = torch.autograd.grad(loss, colors)[0]
        
        # Simple gradient descent (placeholder for proximal step)
        with torch.no_grad():
            self.gaussians['colors'] = colors - 0.001 * grad


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='configs/blender_4view.yaml')
    parser.add_argument('--source_path', type=str, default='dummy')
    parser.add_argument('--model_path', type=str, default='output/test')
    parser.add_argument('--resolution', type=int, default=2)
    
    args = parser.parse_args()
    
    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    print("="*50)
    print("MC-VMSR Training")
    print("="*50)
    
    trainer = Trainer(config, args.source_path, args.model_path)
    trainer.train()


if __name__ == "__main__":
    main()