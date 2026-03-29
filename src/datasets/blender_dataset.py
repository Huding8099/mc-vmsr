"""
src/datasets/blender_dataset.py
BlenderDataset for MC-VMSR: Handles NeRF Synthetic format with multi-view sampling
"""

import os
import json
import numpy as np
import torch
from torch.utils.data import Dataset, Sampler
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import imageio
import cv2
from PIL import Image
import warnings


def load_blender_data(basedir: str, split: str = 'train', half_res: bool = False) -> Dict:
    """
    Load NeRF Synthetic dataset from transforms_{split}.json
    
    Returns:
        Dict with:
        - images: [N, H, W, 3] numpy array (0-1 range)
        - poses: [N, 4, 4] camera-to-world matrices
        - intrinsics: [N, 3, 3] camera intrinsics
        - hwf: [H, W, focal] for backward compatibility
    """
    # Load transforms JSON
    transforms_file = os.path.join(basedir, f'transforms_{split}.json')
    if not os.path.exists(transforms_file):
        # Try alternative naming (e.g., transforms.json for single split)
        transforms_file = os.path.join(basedir, 'transforms.json')
    
    with open(transforms_file, 'r') as f:
        meta = json.load(f)
    
    images = []
    poses = []
    intrinsics_list = []
    
    # Camera angle to focal length
    camera_angle_x = meta.get('camera_angle_x', None)
    if camera_angle_x is None:
        raise ValueError("camera_angle_x not found in transforms JSON")
    
    # Process each frame
    frames = meta['frames']
    print(f"Loading {split} set from {basedir}: {len(frames)} frames")
    
    for i, frame in enumerate(frames):
        # Load image
        img_path = os.path.join(basedir, frame['file_path'])
        if not img_path.endswith(('.png', '.jpg', '.jpeg')):
            img_path += '.png'
        
        if not os.path.exists(img_path):
            # Try alternative path (some datasets use different structure)
            alt_path = os.path.join(basedir, split, os.path.basename(frame['file_path']))
            if os.path.exists(alt_path):
                img_path = alt_path
        
        try:
            img = imageio.imread(img_path)
        except FileNotFoundError:
            warnings.warn(f"Image not found: {img_path}, skipping...")
            continue
        
        # Handle alpha channel (white background for NeRF Synthetic)
        if img.shape[-1] == 4:
            img = img / 255.0
            # Composite onto white background
            img = img[..., :3] * img[..., 3:4] + (1 - img[..., 3:4])
        else:
            img = img / 255.0
        
        # Get image dimensions for focal calculation
        H, W = img.shape[:2]
        
        # Calculate focal length
        focal = 0.5 * W / np.tan(0.5 * camera_angle_x)
        
        if half_res:
            # Downsample by factor of 2 (for low-resolution inputs)
            H = H // 2
            W = W // 2
            focal = focal / 2.0
            img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
        
        # Build intrinsic matrix
        intrinsic = np.array([
            [focal, 0, W/2],
            [0, focal, H/2],
            [0, 0, 1]
        ], dtype=np.float32)
        
        # Camera-to-world matrix (4x4)
        pose = np.array(frame['transform_matrix'], dtype=np.float32)
        
        images.append(img)
        poses.append(pose)
        intrinsics_list.append(intrinsic)
    
    images = np.array(images, dtype=np.float32)
    poses = np.array(poses, dtype=np.float32)
    intrinsics = np.array(intrinsics_list, dtype=np.float32)
    
    return {
        'images': images,
        'poses': poses,
        'intrinsics': intrinsics,
        'hwf': [H, W, focal],
        'camera_angle_x': camera_angle_x
    }


class BlenderDataset(Dataset):
    """
    Dataset for Blender-generated NeRF Synthetic scenes (Multi-View Super-Resolution)
    
    Supports sparse view reconstruction (3/4/6/8 views) with high-resolution targets.
    """
    
    def __init__(
        self,
        root_dir: str,
        split: str = 'train',
        scenes: Optional[List[str]] = None,
        num_views: int = 4,
        image_size: Optional[Tuple[int, int]] = None,
        target_image_size: Optional[Tuple[int, int]] = None,
        white_background: bool = True,
        random_sampling: bool = True,
        augmentation: bool = False,
        load_depth: bool = False,
        scene_scale: float = 1.0
    ):
        """
        Args:
            root_dir: Root directory containing scene folders (e.g., ./data/nerf_synthetic)
            split: 'train', 'val', or 'test'
            scenes: List of scene names to load (e.g., ['lego', 'drums']). If None, load all.
            num_views: Number of input views (3, 4, 6, 8)
            image_size: Input image resolution (H, W). If None, use original.
            target_image_size: Target HR resolution. If None, same as image_size.
            white_background: Whether to composite on white (NeRF Synthetic default: True)
            random_sampling: If True, randomly sample views; else use fixed indices
            augmentation: Apply data augmentation (rotation, flip) - only for training
            load_depth: Load depth maps if available
            scene_scale: Scale factor for scene coordinates
        """
        self.root_dir = Path(root_dir)
        self.split = split
        self.num_views = num_views
        self.image_size = image_size
        self.target_image_size = target_image_size or image_size
        self.white_background = white_background
        self.random_sampling = random_sampling
        self.augmentation = augmentation
        self.load_depth = load_depth
        self.scene_scale = scene_scale
        
        # Discover scenes
        if scenes is None:
            # Auto-discover all scene directories containing transforms.json
            self.scenes = self._discover_scenes()
        else:
            self.scenes = scenes
            
        print(f"Found {len(self.scenes)} scenes: {self.scenes}")
        
        # Load all scene data
        self.scene_data = []
        for scene_name in self.scenes:
            scene_path = self.root_dir / scene_name
            if not scene_path.exists():
                warnings.warn(f"Scene path not found: {scene_path}, skipping...")
                continue
                
            try:
                data = self._load_scene(scene_path)
                if data is not None:
                    self.scene_data.append({
                        'name': scene_name,
                        **data
                    })
            except Exception as e:
                warnings.warn(f"Failed to load scene {scene_name}: {e}")
        
        print(f"Successfully loaded {len(self.scene_data)} scenes for {split}")
    
    def _discover_scenes(self) -> List[str]:
        """Auto-discover scene directories containing transforms files"""
        scenes = []
        for item in self.root_dir.iterdir():
            if item.is_dir():
                # Check if it contains transforms file
                if (item / f'transforms_{self.split}.json').exists() or \
                   (item / 'transforms.json').exists():
                    scenes.append(item.name)
        return sorted(scenes)
    
    def _load_scene(self, scene_path: Path) -> Optional[Dict]:
        """Load single scene data"""
        try:
            # Load base data
            data = load_blender_data(str(scene_path), self.split, half_res=False)
            
            N = len(data['images'])
            if N < self.num_views:
                warnings.warn(f"Scene {scene_path.name} has only {N} views, requested {self.num_views}")
                return None
            
            # Process images to target resolution
            images_hr = []  # High resolution (ground truth)
            images_lr = []  # Low resolution (inputs)
            
            for img in data['images']:
                H, W = img.shape[:2]
                
                # High-res target (original or specified target size)
                if self.target_image_size is not None and (H, W) != self.target_image_size:
                    img_hr = cv2.resize(img, (self.target_image_size[1], self.target_image_size[0]), 
                                       interpolation=cv2.INTER_LANCZOS4)
                else:
                    img_hr = img.copy()
                
                # Low-res input (downsampled or specified input size)
                if self.image_size is not None and (H, W) != self.image_size:
                    img_lr = cv2.resize(img, (self.image_size[1], self.image_size[0]), 
                                       interpolation=cv2.INTER_AREA)
                else:
                    # Default: half resolution for LR inputs in super-resolution tasks
                    img_lr = cv2.resize(img, (W//2, H//2), interpolation=cv2.INTER_AREA)
                
                images_hr.append(img_hr)
                images_lr.append(img_lr)
            
            data['images_hr'] = np.array(images_hr, dtype=np.float32)  # [N, H, W, 3]
            data['images_lr'] = np.array(images_lr, dtype=np.float32)  # [N, H//2, W//2, 3]
            
            # Adjust intrinsics for LR
            intrinsics_lr = []
            for K in data['intrinsics']:
                # Scale intrinsics for half resolution
                K_lr = K.copy()
                K_lr[0, :] /= 2  # fx and cx
                K_lr[1, :] /= 2  # fy and cy
                intrinsics_lr.append(K_lr)
            data['intrinsics_lr'] = np.array(intrinsics_lr, dtype=np.float32)
            
            # Scene bounds for 3DGS initialization
            poses = data['poses']
            cam_positions = poses[:, :3, 3] * self.scene_scale
            bbox_min = cam_positions.min(axis=0)
            bbox_max = cam_positions.max(axis=0)
            bbox_center = (bbox_min + bbox_max) / 2
            bbox_size = (bbox_max - bbox_min).max()
            
            data['scene_bbox'] = {
                'center': bbox_center,
                'size': bbox_size,
                'min': bbox_min,
                'max': bbox_max
            }
            
            return data
            
        except Exception as e:
            raise RuntimeError(f"Error loading scene: {e}")
    
    def __len__(self) -> int:
        return len(self.scene_data)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Returns:
            Dict containing:
            - images: [num_views, H, W, 3] Low-res input views
            - poses: [num_views, 4, 4] Camera extrinsics
            - intrinsics: [num_views, 3, 3] Camera intrinsics (for LR images)
            - gt_image: [H_gt, W_gt, 3] High-res target (novel view or central view HR)
            - gt_pose: [4, 4] Target view pose
            - scene_name: str
            - scene_bbox: Dict with scene bounds
        """
        scene = self.scene_data[idx]
        N = len(scene['images_hr'])
        
        # Sample view indices
        if self.random_sampling and self.split == 'train':
            # Random sampling for training
            indices = np.random.choice(N, self.num_views, replace=False)
            target_idx = np.random.randint(N)  # Random target view
        else:
            # Fixed sampling for evaluation: evenly spaced
            if N >= self.num_views:
                step = N // self.num_views
                indices = np.arange(0, N, step)[:self.num_views]
            else:
                indices = np.arange(N)
            
            # For evaluation, target is a novel view not in inputs, or the center view
            if self.split == 'test':
                # Use a held-out view (middle of gaps) or simply the last available
                target_idx = (indices[-1] + N // (2 * self.num_views)) % N
            else:
                target_idx = N // 2
        
        # Extract data
        images = scene['images_lr'][indices]  # [num_views, H, W, 3]
        poses = scene['poses'][indices]       # [num_views, 4, 4]
        intrinsics = scene['intrinsics_lr'][indices]  # [num_views, 3, 3]
        
        # High-res ground truth (target view)
        gt_image = scene['images_hr'][target_idx]  # [H_gt, W_gt, 3]
        gt_pose = scene['poses'][target_idx]       # [4, 4]
        gt_intrinsic = scene['intrinsics'][target_idx]  # [3, 3] (HR intrinsic)
        
        # Apply data augmentation (training only)
        if self.augmentation and self.split == 'train':
            images, poses, gt_image = self._augment(images, poses, gt_image)
        
        # Convert to torch tensors
        result = {
            'images': torch.from_numpy(images).float(),           # [N, H, W, 3]
            'poses': torch.from_numpy(poses).float(),             # [N, 4, 4]
            'intrinsics': torch.from_numpy(intrinsics).float(),   # [N, 3, 3]
            'gt_image': torch.from_numpy(gt_image).float(),       # [H_gt, W_gt, 3]
            'gt_pose': torch.from_numpy(gt_pose).float(),         # [4, 4]
            'gt_intrinsic': torch.from_numpy(gt_intrinsic).float(), # [3, 3]
            'scene_name': scene['name'],
            'scene_bbox': scene['scene_bbox'],
            'source_indices': indices,
            'target_idx': target_idx
        }
        
        return result
    
    def _augment(self, images, poses, gt_image):
        """Simple data augmentation: random horizontal flip"""
        if np.random.rand() < 0.5:
            # Flip images
            images = np.flip(images, axis=2).copy()  # Flip width dimension
            gt_image = np.flip(gt_image, axis=1).copy()
            
            # Adjust camera poses (flip x coordinate)
            flip_mat = np.eye(4)
            flip_mat[0, 0] = -1
            
            for i in range(len(poses)):
                poses[i] = flip_mat @ poses[i] @ flip_mat
        
        return images, poses, gt_image
    
    def get_scene_by_name(self, scene_name: str) -> Dict:
        """Retrieve specific scene data by name"""
        for scene in self.scene_data:
            if scene['name'] == scene_name:
                return scene
        raise ValueError(f"Scene {scene_name} not found")


class MultiViewFixedSampler(Sampler):
    """
    Sampler for fixed multi-view combinations during evaluation
    Ensures consistent view selection across runs for fair comparison
    """
    
    def __init__(self, dataset: BlenderDataset, view_indices_list: List[List[int]]):
        """
        Args:
            dataset: BlenderDataset instance
            view_indices_list: List of view index combinations to use
                e.g., [[0, 10, 20], [5, 15, 25]] for 3-view evaluation
        """
        self.dataset = dataset
        self.view_indices_list = view_indices_list
        
    def __iter__(self):
        for idx in range(len(self.dataset)):
            for view_indices in self.view_indices_list:
                yield {
                    'scene_idx': idx,
                    'view_indices': view_indices
                }
    
    def __len__(self):
        return len(self.dataset) * len(self.view_indices_list)


class MultiViewBlenderDataset(Dataset):
    """
    Alternative: Pre-defined multi-view combinations with novel view targets
    Used for standardized evaluation protocols (e.g., view synthesis benchmarks)
    """
    
    def __init__(
        self,
        base_dataset: BlenderDataset,
        num_input_views: int = 4,
        target_view_mode: str = 'novel'  # 'novel', 'center', 'last'
    ):
        self.base_dataset = base_dataset
        self.num_input_views = num_input_views
        self.target_view_mode = target_view_mode
        
        # Pre-compute all combinations
        self.samples = []
        for scene_idx, scene in enumerate(base_dataset.scene_data):
            N = len(scene['images_hr'])
            # Generate all possible input combinations (or fixed ones)
            if target_view_mode == 'novel':
                # For each possible target, use num_input_views nearest as input
                for target_idx in range(N):
                    # Sample input views excluding target
                    available = [i for i in range(N) if i != target_idx]
                    if len(available) >= num_input_views:
                        input_indices = self._select_input_views(available, target_idx, num_input_views)
                        self.samples.append({
                            'scene_idx': scene_idx,
                            'scene_name': scene['name'],
                            'input_indices': input_indices,
                            'target_idx': target_idx
                        })
    
    def _select_input_views(self, available, target_idx, num_views):
        """Select input views close to target for better geometry coverage"""
        # Sort by distance to target in the circular arrangement
        N_total = len(available) + 1
        distances = [(i - target_idx) % N_total for i in available]
        paired = sorted(zip(distances, available))
        _, selected = zip(*paired[:num_views])
        return list(selected)
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        scene = self.base_dataset.scene_data[sample['scene_idx']]
        
        # Load input views
        images = scene['images_lr'][sample['input_indices']]
        poses = scene['poses'][sample['input_indices']]
        intrinsics = scene['intrinsics_lr'][sample['input_indices']]
        
        # Load target
        gt_image = scene['images_hr'][sample['target_idx']]
        gt_pose = scene['poses'][sample['target_idx']]
        gt_intrinsic = scene['intrinsics'][sample['target_idx']]
        
        return {
            'images': torch.from_numpy(images).float(),
            'poses': torch.from_numpy(poses).float(),
            'intrinsics': torch.from_numpy(intrinsics).float(),
            'gt_image': torch.from_numpy(gt_image).float(),
            'gt_pose': torch.from_numpy(gt_pose).float(),
            'gt_intrinsic': torch.from_numpy(gt_intrinsic).float(),
            'scene_name': sample['scene_name'],
            'source_indices': sample['input_indices'],
            'target_idx': sample['target_idx']
        }


# Legacy compatibility wrapper
class DummyDataset(Dataset):
    """
    Fallback dummy dataset for testing without real data
    Matches the interface of BlenderDataset
    """
    
    def __init__(self, num_samples=10, num_views=4, image_size=(400, 400), 
                 target_size=(800, 800)):
        self.num_samples = num_samples
        self.num_views = num_views
        self.image_size = image_size
        self.target_size = target_size
        
    def __len__(self):
        return self.num_samples
        
    def __getitem__(self, idx):
        H, W = self.image_size
        H_gt, W_gt = self.target_size
        
        # Generate dummy data
        images = torch.rand(self.num_views, H, W, 3)
        poses = torch.eye(4).unsqueeze(0).repeat(self.num_views, 1, 1)
        intrinsics = torch.tensor([[200., 0., W/2], [0., 200., H/2], [0., 0., 1.]]).unsqueeze(0).repeat(self.num_views, 1, 1)
        
        # Randomize poses slightly
        for i in range(self.num_views):
            angle = 2 * np.pi * i / self.num_views
            poses[i, 0, 3] = np.cos(angle) * 4
            poses[i, 2, 3] = np.sin(angle) * 4
        
        return {
            'images': images,
            'poses': poses,
            'intrinsics': intrinsics,
            'gt_image': torch.rand(H_gt, W_gt, 3),
            'gt_pose': torch.eye(4),
            'gt_intrinsic': intrinsics[0] * 2,  # HR intrinsic
            'scene_name': f'dummy_scene_{idx}',
            'scene_bbox': {
                'center': np.array([0., 0., 0.]),
                'size': 4.0
            },
            'source_indices': np.arange(self.num_views),
            'target_idx': 0
        }


if __name__ == '__main__':
    # Test script
    import yaml
    
    print("Testing BlenderDataset...")
    
    # Example config
    config = {
        'dataset': {
            'root_dir': './data/nerf_synthetic',
            'scenes': ['lego', 'drums', 'ship'],  # or None for all
            'num_views': 4,
            'image_size': [400, 400],      # LR input size
            'target_image_size': [800, 800],  # HR target size
            'white_background': True,
            'random_sampling': True,
            'augmentation': False
        }
    }
    
    # Create dataset
    try:
        dataset = BlenderDataset(
            root_dir=config['dataset']['root_dir'],
            split='train',
            scenes=config['dataset']['scenes'],
            num_views=config['dataset']['num_views'],
            image_size=tuple(config['dataset']['image_size']),
            target_image_size=tuple(config['dataset']['target_image_size']),
            white_background=config['dataset']['white_background'],
            random_sampling=config['dataset']['random_sampling'],
            augmentation=config['dataset']['augmentation']
        )
        
        print(f"\nDataset size: {len(dataset)}")
        
        # Test loading one sample
        sample = dataset[0]
        print(f"\nSample keys: {sample.keys()}")
        print(f"Images shape: {sample['images'].shape} (expected: [{config['dataset']['num_views']}, H, W, 3])")
        print(f"GT image shape: {sample['gt_image'].shape}")
        print(f"Scene name: {sample['scene_name']}")
        print(f"Scene bbox: {sample['scene_bbox']}")
        
        # Test evaluation dataset (fixed sampling)
        eval_dataset = BlenderDataset(
            root_dir=config['dataset']['root_dir'],
            split='test',
            scenes=config['dataset']['scenes'],
            num_views=8,
            image_size=(400, 400),
            target_image_size=(800, 800),
            random_sampling=False,  # Fixed for evaluation
            augmentation=False
        )
        
        print(f"\nEval dataset size: {len(eval_dataset)}")
        eval_sample = eval_dataset[0]
        print(f"Eval sample - Source indices: {eval_sample['source_indices']}")
        print(f"Eval sample - Target idx: {eval_sample['target_idx']}")
        
        print("\n✓ BlenderDataset test passed!")
        
    except Exception as e:
        print(f"\n✗ Test failed: {e}")
        print("Note: This requires NeRF Synthetic dataset at ./data/nerf_synthetic")