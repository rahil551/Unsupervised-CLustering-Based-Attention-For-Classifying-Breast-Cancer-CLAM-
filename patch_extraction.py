# corrected_create_patches.py - Fixed for BreakHis and CLAM
import argparse
import os
import pandas as pd
from PIL import Image
import numpy as np
import h5py
import cv2

def extract_patches_breakhis_corrected(image_path, patch_size=224, overlap_factor=0.5, 
                                     min_tissue_ratio=0.1, max_patches=50):
    """
    Correct patch extraction for BreakHis images
    
    Args:
        image_path: Path to BreakHis image
        patch_size: Size of patches (224 for ResNet compatibility)
        overlap_factor: Overlap between patches (0.5 = 50% overlap)
        min_tissue_ratio: Minimum tissue content to keep patch
        max_patches: Maximum patches per image
    """
    # Load image
    image = Image.open(image_path).convert('RGB')
    image_array = np.array(image)
    h, w = image_array.shape[:2]
    
    # Calculate stride based on overlap
    stride = int(patch_size * (1 - overlap_factor))
    
    patches = []
    coordinates = []
    
    # Option 1: Use entire image as single patch (recommended for BreakHis)
    if patch_size >= min(h, w) or max_patches == 1:
        # Resize entire image to patch_size
        resized_image = cv2.resize(image_array, (patch_size, patch_size))
        patches.append(resized_image)
        coordinates.append((0, 0))
        return patches, coordinates
    
    # Option 2: Extract multiple overlapping patches
    for y in range(0, h - patch_size + 1, stride):
        for x in range(0, w - patch_size + 1, stride):
            if len(patches) >= max_patches:
                break
                
            # Extract patch
            patch = image_array[y:y+patch_size, x:x+patch_size]
            
            # Check tissue content (for histology, check if not too dark/light)
            gray_patch = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)
            tissue_ratio = np.sum((gray_patch > 20) & (gray_patch < 240)) / (patch_size * patch_size)
            
            if tissue_ratio >= min_tissue_ratio:
                patches.append(patch)
                coordinates.append((x, y))
        
        if len(patches) >= max_patches:
            break
    
    # If no patches found, use entire image
    if len(patches) == 0:
        resized_image = cv2.resize(image_array, (patch_size, patch_size))
        patches.append(resized_image)
        coordinates.append((0, 0))
    
    return patches, coordinates

def create_patient_bags(df, output_dir, patch_size=224, bag_strategy='single_image'):
    """
    Create bags for MIL from BreakHis data
    
    Args:
        df: DataFrame with BreakHis data
        output_dir: Output directory for H5 files
        patch_size: Size of patches
        bag_strategy: 'single_image' or 'multi_patch' or 'patient_level'
    """
    os.makedirs(output_dir, exist_ok=True)
    
    if bag_strategy == 'patient_level':
        # Group images by patient_id to create bags
        patient_groups = df.groupby('patient_id')
        
        for patient_id, patient_df in patient_groups:
            all_patches = []
            all_coordinates = []
            
            for _, row in patient_df.iterrows():
                if bag_strategy == 'single_image':
                    # Each image becomes one patch in the bag
                    patches, coords = extract_patches_breakhis_corrected(
                        row['path'], patch_size, max_patches=1
                    )
                else:
                    # Extract multiple patches from each image
                    patches, coords = extract_patches_breakhis_corrected(
                        row['path'], patch_size, max_patches=10
                    )
                
                all_patches.extend(patches)
                # Adjust coordinates to be unique across images
                offset_coords = [(x + len(all_coordinates), y) for x, y in coords]
                all_coordinates.extend(offset_coords)
            
            # Create H5 file for patient
            h5_path = os.path.join(output_dir, f"{patient_id}.h5")
            
            with h5py.File(h5_path, 'w') as f:
                f.create_dataset('imgs', data=np.array(all_patches))
                f.create_dataset('coords', data=np.array(all_coordinates))
                
                # Store metadata
                f.attrs['patient_id'] = patient_id
                f.attrs['label'] = patient_df['label'].iloc[0]  # Assume same label for patient
                f.attrs['tumor_type'] = patient_df['tumor_type'].iloc[0]
                f.attrs['magnification'] = patient_df['magnification'].iloc[0]
                f.attrs['num_images'] = len(patient_df)
    
    else:
        # Create one H5 file per image (original approach but corrected)
        for idx, row in df.iterrows():
            slide_id = row['slide_id']
            
            if bag_strategy == 'single_image':
                # Use entire image as single patch
                patches, coordinates = extract_patches_breakhis_corrected(
                    row['path'], patch_size, max_patches=1
                )
            else:
                # Extract multiple patches from image
                patches, coordinates = extract_patches_breakhis_corrected(
                    row['path'], patch_size, max_patches=20
                )
            
            # Create H5 file
            h5_path = os.path.join(output_dir, f"{slide_id}.h5")
            
            with h5py.File(h5_path, 'w') as f:
                f.create_dataset('imgs', data=np.array(patches))
                f.create_dataset('coords', data=np.array(coordinates))
                
                # Store metadata
                f.attrs['slide_id'] = slide_id
                f.attrs['label'] = row['label']
                f.attrs['tumor_type'] = row['tumor_type']
                f.attrs['magnification'] = row['magnification']
                f.attrs['patient_id'] = row['patient_id']
            
            if idx % 100 == 0:
                print(f"Processed {idx}/{len(df)} slides")

def create_patches_h5_corrected(csv_path, output_dir, patch_size=224, bag_strategy='single_image'):
    """
    Corrected version for creating CLAM-compatible H5 files from BreakHis
    
    Args:
        csv_path: Path to CSV with BreakHis data
        output_dir: Output directory
        patch_size: Patch size (224 for ResNet compatibility)  
        bag_strategy: How to create bags:
            - 'single_image': Each image = 1 patch in bag
            - 'multi_patch': Multiple patches per image
            - 'patient_level': All images from patient = 1 bag
    """
    df = pd.read_csv(csv_path)
    print(f"Processing {len(df)} images with strategy: {bag_strategy}")
    
    create_patient_bags(df, output_dir, patch_size, bag_strategy)
    print(f"Created H5 files in {output_dir}")

# Alternative: Direct integration with CLAM dataset (no H5 files needed)
class BreakHisCLAMDataset:
    """
    Direct dataset for CLAM without intermediate H5 files
    More efficient for BreakHis since images are already small
    """
    def __init__(self, csv_path, patch_size=224, bag_strategy='single_image'):
        self.data = pd.read_csv(csv_path)
        self.patch_size = patch_size
        self.bag_strategy = bag_strategy
        
        # Group by patient if using patient-level bags
        if bag_strategy == 'patient_level':
            self.groups = list(self.data.groupby('patient_id'))
        else:
            self.groups = [(row['slide_id'], row) for _, row in self.data.iterrows()]
    
    def __len__(self):
        return len(self.groups)
    
    def __getitem__(self, idx):
        if self.bag_strategy == 'patient_level':
            patient_id, patient_df = self.groups[idx]
            
            # Load all images for this patient
            patches = []
            for _, row in patient_df.iterrows():
                image_patches, _ = extract_patches_breakhis_corrected(
                    row['path'], self.patch_size, max_patches=1
                )
                patches.extend(image_patches)
            
            label = patient_df['label'].iloc[0]
            return np.array(patches), label, patient_id
        
        else:
            slide_id, row = self.groups[idx]
            
            if self.bag_strategy == 'single_image':
                patches, _ = extract_patches_breakhis_corrected(
                    row['path'], self.patch_size, max_patches=1
                )
            else:
                patches, _ = extract_patches_breakhis_corrected(
                    row['path'], self.patch_size, max_patches=10
                )
            
            label = 1 if row['label'] == 'malignant' else 0
            return np.array(patches), label, slide_id

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Corrected BreakHis patch extraction for CLAM')
    parser.add_argument('--csv_path', type=str, required=True, help='Path to BreakHis CSV')
    parser.add_argument('--output_dir', type=str, required=True, help='Output directory for H5 files')
    parser.add_argument('--patch_size', type=int, default=224, help='Patch size (224 for ResNet)')
    parser.add_argument('--bag_strategy', type=str, default='single_image',
                        choices=['single_image', 'multi_patch', 'patient_level'],
                        help='Strategy for creating bags')
    
    args = parser.parse_args()
    
    create_patches_h5_corrected(
        args.csv_path, 
        args.output_dir, 
        args.patch_size,
        args.bag_strategy
    )