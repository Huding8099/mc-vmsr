"""
evaluate.py
MC-VMSR Evaluation Script for Multi-View Super-Resolution
Implements quantitative evaluation (Table 2) and qualitative comparison (Figure 6)
"""

import os
import sys
import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple
import warnings

import torch
import torch.nn as nn
import numpy as np
from tqdm import tqdm
import imageio
import cv2

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from models.icnn_regularizer import ICNNRegularizer
from models.monotone_operator import MonotoneOperatorNetwork
from models.gaussian_splatting import GaussianSplattingModel
from rendering.gaussian_renderer import GaussianRenderer
from datasets.blender_dataset import BlenderDataset, MultiViewSampler
from utils.metrics import calculate_psnr, calculate_ssim, calculate_lpips
from utils.image_utils import save_image, create_comparison_grid
from utils.monotonicity_check import verify_monotonicity_modulus


class MCVMSEEvaluator:
    """
    Evaluator for Neural Monotone Operators for Multi-View Super-Resolution
    """
    
    def __init__(self, config: Dict, device: str = 'cuda'):
        self.config = config
        self.device = device
        self.lpips_net = None  # Lazy initialization
        
        # Initialize models
        self._init_models()
        
        # Initialize renderer
        self.renderer = GaussianRenderer(
            image_width=config['dataset']['image_width'],
            image_height=config['dataset']['image_height'],
            white_background=config['dataset'].get('white_background', True)
        )
        
    def _init_models(self):
        """Initialize ICNN, Monotone Operator, and 3DGS models"""
        # ICNN Regularizer (ensures convexity)
        self.icnn = ICNNRegularizer(
            input_dim=3,  # RGB
            hidden_dims=self.config['model']['icnn_hidden_dims'],
            strong_convexity=self.config['model'].get('strong_convexity', 0.1)
        ).to(self.device)
        
        # Monotone Operator Network (ensures unique solution)
        self.monotone_net = MonotoneOperatorNetwork(
            feature_dim=self.config['model']['feature_dim'],
            num_heads=self.config['model']['num_heads'],
            monotonicity_lambda=self.config['model'].get('monotonicity_lambda', 1.0)
        ).to(self.device)
        
        # 3D Gaussian Splatting Model
        self.gaussian_model = GaussianSplattingModel(
            sh_degree=self.config['model'].get('sh_degree', 0),
            requires_monotone_grad=True  # Enable adjoint operator R*
        ).to(self.device)
        
    def load_checkpoint(self, checkpoint_path: str):
        """Load trained model checkpoint"""
        print(f"Loading checkpoint from {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.icnn.load_state_dict(checkpoint['icnn_state_dict'])
        self.monotone_net.load_state_dict(checkpoint['monotone_net_state_dict'])
        self.gaussian_model.load_state_dict(checkpoint['gaussian_state_dict'])
        
        # Verify monotonicity constraint (Lemma 2.4)
        if 'monotonicity_modulus' in checkpoint:
            mu = checkpoint['monotonicity_modulus']
            print(f"Checkpoint monotonicity modulus μ(θ_g): {mu:.6f}")
            if mu <= 0:
                warnings.warn("Monotonicity modulus is non-positive! Theorem 3.5 convergence not guaranteed.")
        
        print("Checkpoint loaded successfully")
        
    def evaluate_scene(self, scene_data: Dict, num_views: int) -> Dict:
        """
        Evaluate single scene with specified number of views
        
        Args:
            scene_data: Dictionary containing 'images', 'poses', 'intrinsics', 'gt_image'
            num_views: Number of input views (3, 4, 6, or 8)
            
        Returns:
            Dictionary with metrics: psnr, ssim, lpips, time
        """
        # Set models to eval mode
        self.icnn.eval()
        self.monotone_net.eval()
        self.gaussian_model.eval()
        
        with torch.no_grad():
            # 1. Prepare input views (low-resolution sparse views)
            input_images = scene_data['images'][:num_views].to(self.device)
            input_poses = scene_data['poses'][:num_views].to(self.device)
            input_intrinsics = scene_data['intrinsics'][:num_views].to(self.device)
            
            gt_image = scene_data['gt_image'].to(self.device)  # High-res ground truth
            
            start_time = time.time()
            
            # 2. Feature extraction via Monotone Operator (Eq. 6)
            # G(u; θ_g) with monotonicity guarantee
            features = self.monotone_net.extract_features(input_images)
            
            # 3. Optimize 3D Gaussian parameters with ICNN regularization
            # Implements Algorithm 1: Proximal Gradient with Neural Prior
            gaussian_params = self._optimize_gaussians(
                features, input_poses, input_intrinsics
            )
            
            # 4. Render novel view or super-resolved view
            # Apply adjoint operator R* (Lemma 2.4)
            rendered_image = self.renderer.render(
                gaussian_params,
                camera_pose=scene_data.get('eval_pose', input_poses[0]),
                camera_intrinsic=scene_data.get('eval_intrinsic', input_intrinsics[0])
            )
            
            # Ensure output matches GT dimensions
            if rendered_image.shape != gt_image.shape:
                rendered_image = torch.nn.functional.interpolate(
                    rendered_image.unsqueeze(0).permute(0, 3, 1, 2),
                    size=gt_image.shape[:2],
                    mode='bilinear',
                    align_corners=False
                ).permute(0, 2, 3, 1).squeeze(0)
            
            inference_time = time.time() - start_time
            
            # 5. Compute metrics
            psnr = calculate_psnr(rendered_image, gt_image)
            ssim = calculate_ssim(rendered_image, gt_image)
            lpips = self._calculate_lpips(rendered_image, gt_image)
            
            return {
                'psnr': psnr,
                'ssim': ssim,
                'lpips': lpips,
                'time': inference_time,
                'rendered': rendered_image.cpu().numpy(),
                'gt': gt_image.cpu().numpy()
            }
    
    def _optimize_gaussians(self, features, poses, intrinsics, max_iters=100):
        """
        Proximal gradient optimization with ICNN regularization (Algorithm 1)
        Ensures convergence via Theorem 3.5 (linear convergence rate)
        """
        # Initialize Gaussians from features
        self.gaussian_model.create_from_features(features, poses, intrinsics)
        
        optimizer = torch.optim.Adam([
            {'params': self.gaussian_model.get_xyz, 'lr': 0.0001},
            {'params': self.gaussian_model.get_features_dc, 'lr': 0.0025},
            {'params': self.gaussian_model.get_opacity, 'lr': 0.05},
            {'params': self.gaussian_model.get_scaling, 'lr': 0.005},
            {'params': self.gaussian_model.get_rotation, 'lr': 0.001}
        ])
        
        # Proximal gradient iterations
        for iter_idx in range(max_iters):
            # Render current state
            rendered = self.renderer.render_views(
                self.gaussian_model, poses, intrinsics
            )
            
            # Data fidelity term (Eq. 4): ||R(u) - f||^2
            data_loss = torch.mean((rendered - features) ** 2)
            
            # ICNN regularization term (Eq. 5): φ(∇u; θ_φ)
            gradients = self.gaussian_model.compute_spatial_gradients()
            reg_term = self.icnn(gradients, features) * self.config['optimization'].get('lambda_reg', 0.1)
            
            # Total loss
            loss = data_loss + reg_term
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            # Enforce geometric constraints (Assumption 3.6)
            with torch.no_grad():
                self.gaussian_model.enforce_constraints()
        
        return self.gaussian_model.capture()
    
    def _calculate_lpips(self, img1, img2):
        """Calculate LPIPS perceptual metric"""
        if self.lpips_net is None:
            import lpips
            self.lpips_net = lpips.LPIPS(net='alex').to(self.device)
        
        # Convert [H, W, C] to [1, 3, H, W] range [-1, 1]
        img1_t = img1.permute(2, 0, 1).unsqueeze(0) * 2 - 1
        img2_t = img2.permute(2, 0, 1).unsqueeze(0) * 2 - 1
        
        with torch.no_grad():
            dist = self.lpips_net(img1_t, img2_t)
        return dist.item()
    
    def run_full_evaluation(self, dataset, num_views_list=[3, 4, 6, 8], 
                           save_dir='./eval_results'):
        """
        Run evaluation across all scenes and view configurations
        Generates Table 2 results
        """
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        
        results_summary = {}
        
        for num_views in num_views_list:
            print(f"\n{'='*60}")
            print(f"Evaluating with {num_views} views")
            print(f"{'='*60}")
            
            scene_metrics = []
            
            for idx, scene_data in enumerate(tqdm(dataset, desc=f"{num_views}-view")):
                scene_name = scene_data.get('scene_name', f'scene_{idx:03d}')
                
                try:
                    result = self.evaluate_scene(scene_data, num_views)
                    scene_metrics.append({
                        'scene': scene_name,
                        **{k: v for k, v in result.items() if k not in ['rendered', 'gt']}
                    })
                    
                    # Save qualitative comparison (Figure 6 style)
                    if idx < 5:  # Save first 5 scenes
                        self._save_visualization(
                            result['rendered'], 
                            result['gt'],
                            scene_name, 
                            num_views,
                            save_dir / f'{scene_name}_{num_views}view.png'
                        )
                        
                except Exception as e:
                    print(f"Error evaluating scene {scene_name}: {e}")
                    continue
            
            # Compute statistics
            if scene_metrics:
                psnr_vals = [m['psnr'] for m in scene_metrics]
                ssim_vals = [m['ssim'] for m in scene_metrics]
                lpips_vals = [m['lpips'] for m in scene_metrics]
                time_vals = [m['time'] for m in scene_metrics]
                
                results_summary[f'{num_views}_view'] = {
                    'psnr_mean': np.mean(psnr_vals),
                    'psnr_std': np.std(psnr_vals),
                    'ssim_mean': np.mean(ssim_vals),
                    'ssim_std': np.std(ssim_vals),
                    'lpips_mean': np.mean(lpips_vals),
                    'lpips_std': np.std(lpips_vals),
                    'time_mean': np.mean(time_vals),
                    'num_scenes': len(scene_metrics),
                    'per_scene': scene_metrics
                }
                
                # Print Table 2 row
                print(f"\n{num_views}-View Results (Table 2 format):")
                print(f"  PSNR:  {np.mean(psnr_vals):.2f} ± {np.std(psnr_vals):.2f}")
                print(f"  SSIM:  {np.mean(ssim_vals):.4f} ± {np.std(ssim_vals):.4f}")
                print(f"  LPIPS: {np.mean(lpips_vals):.4f} ± {np.std(lpips_vals):.4f}")
                print(f"  Time:  {np.mean(time_vals):.3f}s per scene")
        
        # Save detailed results
        results_file = save_dir / 'table2_quantitative_results.json'
        with open(results_file, 'w') as f:
            json.dump(results_summary, f, indent=2)
        print(f"\nResults saved to {results_file}")
        
        # Generate Table 2 LaTeX
        self._generate_table2_latex(results_summary, save_dir / 'table2.tex')
        
        return results_summary
    
    def _save_visualization(self, rendered, gt, scene_name, num_views, save_path):
        """Save side-by-side comparison image"""
        comparison = np.concatenate([gt, rendered], axis=1)
        imageio.imwrite(save_path, (comparison * 255).astype(np.uint8))
    
    def _generate_table2_latex(self, results, save_path):
        """Generate Table 2 LaTeX code for paper"""
        latex = []
        latex.append("\\begin{table}[t]")
        latex.append("\\centering")
        latex.append("\\caption{Quantitative comparison on Blender Dataset (PSNR$\\uparrow$/SSIM$\\uparrow$/LPIPS$\\downarrow$)}")
        latex.append("\\label{tab:main_results}")
        latex.append("\\begin{tabular}{l|ccc|ccc}")
        latex.append("\\toprule")
        latex.append("Method & \\multicolumn{3}{c|}{3 Views} & \\multicolumn{3}{c}{8 Views} \\\\")
        latex.append("       & PSNR & SSIM & LPIPS & PSNR & SSIM & LPIPS \\\\")
        latex.append("\\midrule")
        
        # Add MC-VMSR results
        if '3_view' in results and '8_view' in results:
            r3 = results['3_view']
            r8 = results['8_view']
            latex.append(f"MC-VMSR (Ours) & {r3['psnr_mean']:.2f} & {r3['ssim_mean']:.3f} & {r3['lpips_mean']:.3f} & "
                        f"{r8['psnr_mean']:.2f} & {r8['ssim_mean']:.3f} & {r8['lpips_mean']:.3f} \\\\")
        
        latex.append("\\bottomrule")
        latex.append("\\end{tabular}")
        latex.append("\\end{table}")
        
        with open(save_path, 'w') as f:
            f.write('\n'.join(latex))
        print(f"Table 2 LaTeX saved to {save_path}")


def parse_args():
    parser = argparse.ArgumentParser(description='Evaluate MC-VMSR model')
    parser.add_argument('--config', type=str, required=True, 
                       help='Path to config file (configs/blender_4view.yaml)')
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to model checkpoint (.pth file)')
    parser.add_argument('--dataset_path', type=str, required=True,
                       help='Path to Blender dataset (e.g., ./data/nerf_synthetic)')
    parser.add_argument('--output_dir', type=str, default='./eval_results',
                       help='Directory to save evaluation results')
    parser.add_argument('--num_views', type=int, nargs='+', default=[3, 4, 6, 8],
                       help='List of view numbers to evaluate (default: 3 4 6 8)')
    parser.add_argument('--scenes', type=str, nargs='+', default=None,
                       help='Specific scenes to evaluate (default: all)')
    parser.add_argument('--device', type=str, default='cuda', choices=['cuda', 'cpu'])
    parser.add_argument('--verify_monotonicity', action='store_true',
                       help='Verify monotonicity constraint (Lemma 2.4) before evaluation')
    return parser.parse_args()


def main():
    args = parse_args()
    
    # Load config
    import yaml
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    # Initialize evaluator
    evaluator = MCVMSEEvaluator(config, device=args.device)
    
    # Load trained model
    evaluator.load_checkpoint(args.checkpoint)
    
    # Optional: Verify monotonicity constraint (reproduces Figure 1 verification)
    if args.verify_monotonicity:
        print("\nVerifying monotonicity constraint (Lemma 2.4)...")
        mu = verify_monotonicity_modulus(
            evaluator.monotone_net, 
            evaluator.gaussian_model,
            num_samples=100,
            device=args.device
        )
        print(f"Computed monotonicity modulus μ(θ_g): {mu:.6f}")
        if mu <= 0:
            raise ValueError("Monotonicity constraint violated! Cannot guarantee convergence.")
    
    # Load dataset
    print(f"\nLoading dataset from {args.dataset_path}")
    dataset = BlenderDataset(
        root_dir=args.dataset_path,
        split='test',
        scenes=args.scenes,
        image_size=(config['dataset']['image_height'], config['dataset']['image_width'])
    )
    print(f"Found {len(dataset)} test scenes")
    
    # Run evaluation
    results = evaluator.run_full_evaluation(
        dataset, 
        num_views_list=args.num_views,
        save_dir=args.output_dir
    )
    
    print("\n" + "="*60)
    print("Evaluation Complete")
    print("="*60)
    print(f"Results saved to: {args.output_dir}")
    print(f"  - table2_quantitative_results.json")
    print(f"  - table2.tex (LaTeX for paper)")
    print(f"  - Qualitative comparisons (*.png)")


if __name__ == '__main__':
    main()