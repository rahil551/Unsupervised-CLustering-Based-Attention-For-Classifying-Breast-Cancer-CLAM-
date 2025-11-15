# fixed_feature_extraction.py - Corrected CLAMFeatureExtractor

import torch
import torch.nn as nn
from torchvision import transforms, models
import h5py
import pandas as pd
import numpy as np
from PIL import Image
import os
import argparse
from tqdm import tqdm
import time
import warnings

class CLAMFeatureExtractor:
    """
    Fixed feature extractor for CLAM - resolves AttributeError
    """
    def __init__(self, model_name='resnet18', pretrained=True, device='cuda'):
        self.device = device
        self.model_name = model_name
        
        print(f"Loading {model_name} model...")
        
        # Create the model based on model_name
        if model_name == 'resnet18':
            self.model = models.resnet18(pretrained=pretrained)
            self.model.fc = nn.Identity()  # Remove final classification layer
            self.feature_dim = 512
            
        elif model_name == 'resnet50':
            self.model = models.resnet50(pretrained=pretrained)
            self.model.fc = nn.Identity()
            self.feature_dim = 2048
            
        elif model_name == 'densenet121':
            self.model = models.densenet121(pretrained=pretrained)
            self.model.classifier = nn.Identity()
            self.feature_dim = 1024
            
        elif model_name == 'efficientnet_b0':
            try:
                import timm
                self.model = timm.create_model('efficientnet_b0', pretrained=pretrained, num_classes=0)
                self.feature_dim = 1280
            except ImportError:
                print("timm not installed, falling back to ResNet18")
                self.model = models.resnet18(pretrained=pretrained)
                self.model.fc = nn.Identity()
                self.feature_dim = 512
                
        else:
            print(f"Unknown model {model_name}, using ResNet18")
            self.model = models.resnet18(pretrained=pretrained)
            self.model.fc = nn.Identity()
            self.feature_dim = 512
        
        # CRITICAL: Ensure model exists before trying to move to device
        if not hasattr(self, 'model') or self.model is None:
            raise AttributeError(f"Failed to create model {model_name}")
        
        # Move to device and set to evaluation mode
        self.model = self.model.to(device)
        self.model.eval()
        
        # Preprocessing transforms
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
        
        print(f"Model loaded successfully. Feature dimension: {self.feature_dim}")
    
    def preprocess_patch(self, patch):
        """
        Preprocess a single patch
        """
        # Handle different patch formats
        if len(patch.shape) == 2:
            # Grayscale to RGB
            patch = np.stack([patch, patch, patch], axis=-1)
        elif len(patch.shape) == 3 and patch.shape[2] == 1:
            # Single channel to RGB
            patch = np.repeat(patch, 3, axis=2)
        elif len(patch.shape) == 3 and patch.shape[2] == 4:
            # RGBA to RGB
            patch = patch[:, :, :3]
        
        # Ensure uint8 format
        if patch.dtype != np.uint8:
            if patch.max() <= 1.0:
                patch = (patch * 255).astype(np.uint8)
            else:
                patch = patch.astype(np.uint8)
        
        # Convert to PIL and apply transforms
        patch_pil = Image.fromarray(patch)
        return self.transform(patch_pil)
    
    def extract_features_from_patches(self, patches, batch_size=32):
        """
        Extract features from patches
        """
        if len(patches) == 0:
            return np.empty((0, self.feature_dim))
        
        all_features = []
        
        with torch.no_grad():
            for i in range(0, len(patches), batch_size):
                batch_patches = patches[i:i+batch_size]
                batch_tensors = []
                
                # Process each patch
                for patch in batch_patches:
                    try:
                        patch_tensor = self.preprocess_patch(patch)
                        batch_tensors.append(patch_tensor)
                    except Exception as e:
                        print(f"Warning: Failed to preprocess patch: {str(e)}")
                        # Create dummy tensor
                        dummy_tensor = torch.zeros(3, 224, 224)
                        batch_tensors.append(dummy_tensor)
                
                if len(batch_tensors) == 0:
                    continue
                
                try:
                    # Stack and move to device
                    batch_tensor = torch.stack(batch_tensors).to(self.device)
                    
                    # Extract features
                    batch_features = self.model(batch_tensor)
                    
                    # Ensure 2D output
                    if len(batch_features.shape) > 2:
                        batch_features = batch_features.view(batch_features.size(0), -1)
                    
                    all_features.append(batch_features.cpu().numpy())
                    
                except Exception as e:
                    print(f"Warning: Feature extraction failed for batch: {str(e)}")
                    # Create dummy features
                    dummy_features = np.zeros((len(batch_tensors), self.feature_dim))
                    all_features.append(dummy_features)
        
        if len(all_features) == 0:
            return np.empty((0, self.feature_dim))
        
        return np.vstack(all_features)

def extract_features_from_h5(h5_path, feature_extractor, batch_size=32):
    """
    Extract features from H5 file
    """
    try:
        with h5py.File(h5_path, 'r') as f:
            # Validate file structure
            if 'imgs' not in f or 'coords' not in f:
                print(f"Invalid H5 file structure: {h5_path}")
                return None, None, None
            
            # Load data
            patches = f['imgs'][:]
            coordinates = f['coords'][:]
            
            # Load metadata
            metadata = {}
            for key in f.attrs.keys():
                metadata[key] = f.attrs[key]
            
            print(f"Processing {len(patches)} patches from {h5_path}")
            
            # Extract features
            features = feature_extractor.extract_features_from_patches(
                patches, batch_size=batch_size
            )
            
            return features, coordinates, metadata
            
    except Exception as e:
        print(f"Error processing {h5_path}: {str(e)}")
        return None, None, None

def main():
    parser = argparse.ArgumentParser(description='Fixed feature extraction for CLAM')
    
    # Input/Output paths
    parser.add_argument('--data_h5_dir', type=str, required=True,
                       help='Directory containing patch H5 files')
    parser.add_argument('--csv_path', type=str, required=True,
                       help='CSV file with slide information')
    parser.add_argument('--feat_dir', type=str, required=True,
                       help='Directory to save feature H5 files')
    
    # Model parameters
    parser.add_argument('--model_name', type=str, default='resnet18',
                       choices=['resnet18', 'resnet50', 'densenet121', 'efficientnet_b0'],
                       help='Pre-trained model')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size for feature extraction')
    
    # Device settings
    parser.add_argument('--device', type=str, default='auto',
                       help='Device to use (auto, cuda, cpu)')
    
    # Additional options
    parser.add_argument('--overwrite', action='store_true',
                       help='Overwrite existing feature files')
    
    args = parser.parse_args()
    
    # Setup device
    if args.device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    else:
        device = args.device
    
    print(f"Fixed Feature Extraction for CLAM")
    print(f"Device: {device}")
    print(f"Model: {args.model_name}")
    print(f"Batch size: {args.batch_size}")
    print("="*50)
    
    # Validate input paths
    if not os.path.exists(args.data_h5_dir):
        print(f"Error: Patch directory not found: {args.data_h5_dir}")
        return
    
    if not os.path.exists(args.csv_path):
        print(f"Error: CSV file not found: {args.csv_path}")
        return
    
    # Load CSV
    df = pd.read_csv(args.csv_path)
    print(f"Loaded CSV: {len(df)} images from {len(df['slide_id'].unique())} slides")
    
    # Create output directory
    os.makedirs(args.feat_dir, exist_ok=True)
    
    # Initialize feature extractor with error handling
    try:
        feature_extractor = CLAMFeatureExtractor(
            model_name=args.model_name,
            pretrained=True,
            device=device
        )
    except Exception as e:
        print(f"Error initializing feature extractor: {str(e)}")
        print("Trying with CPU device...")
        try:
            feature_extractor = CLAMFeatureExtractor(
                model_name=args.model_name,
                pretrained=True,
                device='cpu'
            )
            device = 'cpu'
        except Exception as e2:
            print(f"Failed to initialize on CPU as well: {str(e2)}")
            return
    
    # Process slides
    unique_slides = df['slide_id'].unique()
    print(f"Processing {len(unique_slides)} slides...")
    
    processed = 0
    skipped = 0
    failed = 0
    
    start_time = time.time()
    
    for slide_id in tqdm(unique_slides, desc="Extracting features"):
        # Input and output paths
        patch_h5_path = os.path.join(args.data_h5_dir, f"{slide_id}.h5")
        feature_h5_path = os.path.join(args.feat_dir, f"{slide_id}.h5")
        
        # Check if input exists
        if not os.path.exists(patch_h5_path):
            print(f"Patch file not found: {patch_h5_path}")
            failed += 1
            continue
        
        # Skip if output exists and not overwriting
        if os.path.exists(feature_h5_path) and not args.overwrite:
            skipped += 1
            continue
        
        # Extract features
        features, coordinates, metadata = extract_features_from_h5(
            patch_h5_path, feature_extractor, args.batch_size
        )
        
        if features is not None:
            try:
                # Save features
                with h5py.File(feature_h5_path, 'w') as f:
                    f.create_dataset('features', data=features, compression='gzip')
                    f.create_dataset('coords', data=coordinates, compression='gzip')
                    
                    # Save metadata
                    if metadata:
                        for key, value in metadata.items():
                            f.attrs[key] = value
                    
                    # Add feature extraction info
                    slide_info = df[df['slide_id'] == slide_id].iloc[0]
                    f.attrs['slide_id'] = slide_id
                    f.attrs['label'] = slide_info['label']
                    f.attrs['feature_dim'] = feature_extractor.feature_dim
                    f.attrs['model_name'] = args.model_name
                
                processed += 1
                
            except Exception as e:
                print(f"Error saving features for {slide_id}: {str(e)}")
                failed += 1
        else:
            failed += 1
    
    elapsed_time = time.time() - start_time
    
    # Print summary
    print(f"\nFeature Extraction Summary:")
    print(f"Successfully processed: {processed} slides")
    print(f"Skipped (already exist): {skipped} slides") 
    print(f"Failed: {failed} slides")
    print(f"Total time: {elapsed_time:.2f} seconds")
    print(f"Features saved to: {args.feat_dir}")
    
    # Verify some outputs
    if processed > 0:
        print(f"\nVerifying output files...")
        feature_files = [f for f in os.listdir(args.feat_dir) if f.endswith('.h5')][:3]
        
        for feature_file in feature_files:
            feature_path = os.path.join(args.feat_dir, feature_file)
            try:
                with h5py.File(feature_path, 'r') as f:
                    features = f['features']
                    print(f"  {feature_file}: {features.shape} features")
            except Exception as e:
                print(f"  Error reading {feature_file}: {str(e)}")

if __name__ == "__main__":
    main()