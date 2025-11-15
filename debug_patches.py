# patch_debug_tool.py - Comprehensive patch analysis and debugging tool
import os
import h5py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
import argparse
from pathlib import Path
import json
from collections import defaultdict
import warnings
warnings.filterwarnings("ignore")

class PatchDebugger:
    """
    Comprehensive tool for debugging patch extraction process
    """
    
    def __init__(self, verbose=True):
        self.verbose = verbose
        self.patch_stats = defaultdict(list)
        self.global_stats = {}
        
    def print_header(self, text):
        """Print formatted header"""
        if self.verbose:
            print("\n" + "="*60)
            print(f"  {text}")
            print("="*60)
    
    def print_info(self, text):
        """Print info message"""
        if self.verbose:
            print(f"[INFO] {text}")
    
    def analyze_h5_patches(self, h5_directory, sample_limit=None):
        """
        Analyze patches stored in H5 files
        """
        self.print_header("ANALYZING H5 PATCH FILES")
        
        h5_files = list(Path(h5_directory).glob("*.h5"))
        if not h5_files:
            print(f"[ERROR] No H5 files found in {h5_directory}")
            return None
        
        self.print_info(f"Found {len(h5_files)} H5 files")
        
        if sample_limit:
            h5_files = h5_files[:sample_limit]
            self.print_info(f"Analyzing first {sample_limit} files")
        
        results = {
            'files_analyzed': 0,
            'total_patches': 0,
            'patch_counts': [],
            'feature_dimensions': [],
            'coordinate_info': [],
            'file_details': []
        }
        
        for i, h5_file in enumerate(h5_files):
            try:
                with h5py.File(h5_file, 'r') as f:
                    # Get basic info
                    file_info = {
                        'filename': h5_file.name,
                        'file_size_mb': h5_file.stat().st_size / (1024*1024)
                    }
                    
                    # Analyze features
                    if 'features' in f:
                        features = f['features'][:]
                        patch_count = features.shape[0]
                        feature_dim = features.shape[1] if len(features.shape) > 1 else 0
                        
                        file_info.update({
                            'patch_count': patch_count,
                            'feature_dim': feature_dim,
                            'features_shape': features.shape,
                            'features_dtype': str(features.dtype)
                        })
                        
                        results['patch_counts'].append(patch_count)
                        results['feature_dimensions'].append(feature_dim)
                        results['total_patches'] += patch_count
                    
                    # Analyze coordinates
                    if 'coords' in f:
                        coords = f['coords'][:]
                        file_info.update({
                            'coords_shape': coords.shape,
                            'coords_available': True,
                            'coord_range_x': (coords[:, 0].min(), coords[:, 0].max()) if coords.size > 0 else (0, 0),
                            'coord_range_y': (coords[:, 1].min(), coords[:, 1].max()) if coords.size > 0 else (0, 0)
                        })
                        results['coordinate_info'].append(True)
                    else:
                        file_info['coords_available'] = False
                        results['coordinate_info'].append(False)
                    
                    # Check for other datasets
                    other_keys = [key for key in f.keys() if key not in ['features', 'coords']]
                    if other_keys:
                        file_info['other_datasets'] = other_keys
                    
                    results['file_details'].append(file_info)
                    results['files_analyzed'] += 1
                    
                    if self.verbose and (i + 1) % 10 == 0:
                        print(f"  Processed {i + 1}/{len(h5_files)} files...")
                        
            except Exception as e:
                self.print_info(f"Error processing {h5_file}: {e}")
        
        self.global_stats['h5_analysis'] = results
        return results
    
    def analyze_image_patches(self, patch_directory, sample_limit=None):
        """
        Analyze patches stored as individual image files
        """
        self.print_header("ANALYZING IMAGE PATCH FILES")
        
        # Find image files
        image_extensions = ['.png', '.jpg', '.jpeg', '.tiff', '.tif', '.bmp']
        image_files = []
        for ext in image_extensions:
            image_files.extend(list(Path(patch_directory).rglob(f"*{ext}")))
            image_files.extend(list(Path(patch_directory).rglob(f"*{ext.upper()}")))
        
        if not image_files:
            print(f"[ERROR] No image files found in {patch_directory}")
            return None
        
        self.print_info(f"Found {len(image_files)} image files")
        
        if sample_limit:
            image_files = image_files[:sample_limit]
            self.print_info(f"Analyzing first {sample_limit} files")
        
        results = {
            'total_patches': len(image_files),
            'image_sizes': [],
            'file_sizes': [],
            'image_modes': [],
            'subdirectory_counts': defaultdict(int)
        }
        
        for i, img_file in enumerate(image_files):
            try:
                # Analyze subdirectory structure
                relative_path = img_file.relative_to(patch_directory)
                if len(relative_path.parts) > 1:
                    subdir = relative_path.parts[0]
                    results['subdirectory_counts'][subdir] += 1
                
                # Analyze image properties
                with Image.open(img_file) as img:
                    results['image_sizes'].append(img.size)
                    results['image_modes'].append(img.mode)
                
                file_size = img_file.stat().st_size / 1024  # KB
                results['file_sizes'].append(file_size)
                
                if self.verbose and (i + 1) % 100 == 0:
                    print(f"  Processed {i + 1}/{len(image_files)} images...")
                    
            except Exception as e:
                self.print_info(f"Error processing {img_file}: {e}")
        
        self.global_stats['image_analysis'] = results
        return results
    
    def analyze_csv_mapping(self, csv_file):
        """
        Analyze CSV file that maps patches to labels
        """
        self.print_header("ANALYZING CSV MAPPING")
        
        if not os.path.exists(csv_file):
            print(f"[ERROR] CSV file not found: {csv_file}")
            return None
        
        df = pd.read_csv(csv_file)
        self.print_info(f"CSV shape: {df.shape}")
        self.print_info(f"Columns: {list(df.columns)}")
        
        results = {
            'total_rows': len(df),
            'columns': list(df.columns),
            'unique_slides': df['slide_id'].nunique() if 'slide_id' in df.columns else 0,
            'label_distribution': df['label'].value_counts().to_dict() if 'label' in df.columns else {},
            'patches_per_slide': df.groupby('slide_id').size().describe().to_dict() if 'slide_id' in df.columns else {}
        }
        
        # Check for missing values
        missing_info = df.isnull().sum().to_dict()
        results['missing_values'] = {k: v for k, v in missing_info.items() if v > 0}
        
        self.global_stats['csv_analysis'] = results
        return results
    
    def generate_statistics_report(self):
        """
        Generate comprehensive statistics report
        """
        self.print_header("PATCH EXTRACTION STATISTICS REPORT")
        
        # H5 Statistics
        if 'h5_analysis' in self.global_stats:
            h5_stats = self.global_stats['h5_analysis']
            print(f"\n📁 H5 FILE ANALYSIS:")
            print(f"  Files analyzed: {h5_stats['files_analyzed']}")
            print(f"  Total patches: {h5_stats['total_patches']:,}")
            
            if h5_stats['patch_counts']:
                patch_counts = h5_stats['patch_counts']
                print(f"  Patches per file:")
                print(f"    Mean: {np.mean(patch_counts):.1f}")
                print(f"    Median: {np.median(patch_counts):.1f}")
                print(f"    Min: {np.min(patch_counts)}")
                print(f"    Max: {np.max(patch_counts)}")
                print(f"    Std: {np.std(patch_counts):.1f}")
            
            if h5_stats['feature_dimensions']:
                unique_dims = set(h5_stats['feature_dimensions'])
                print(f"  Feature dimensions: {unique_dims}")
            
            coords_available = sum(h5_stats['coordinate_info'])
            print(f"  Files with coordinates: {coords_available}/{h5_stats['files_analyzed']}")
        
        # Image Statistics
        if 'image_analysis' in self.global_stats:
            img_stats = self.global_stats['image_analysis']
            print(f"\n🖼️  IMAGE FILE ANALYSIS:")
            print(f"  Total image patches: {img_stats['total_patches']:,}")
            
            if img_stats['image_sizes']:
                sizes = img_stats['image_sizes']
                unique_sizes = set(sizes)
                print(f"  Image dimensions: {unique_sizes}")
                
                file_sizes = img_stats['file_sizes']
                print(f"  File sizes (KB):")
                print(f"    Mean: {np.mean(file_sizes):.1f}")
                print(f"    Min: {np.min(file_sizes):.1f}")
                print(f"    Max: {np.max(file_sizes):.1f}")
            
            if img_stats['subdirectory_counts']:
                print(f"  Subdirectory distribution:")
                for subdir, count in img_stats['subdirectory_counts'].items():
                    print(f"    {subdir}: {count:,} patches")
        
        # CSV Statistics
        if 'csv_analysis' in self.global_stats:
            csv_stats = self.global_stats['csv_analysis']
            print(f"\n📋 CSV MAPPING ANALYSIS:")
            print(f"  Total rows: {csv_stats['total_rows']:,}")
            print(f"  Unique slides: {csv_stats['unique_slides']}")
            
            if csv_stats['label_distribution']:
                print(f"  Label distribution:")
                for label, count in csv_stats['label_distribution'].items():
                    percentage = count / csv_stats['total_rows'] * 100
                    print(f"    {label}: {count:,} ({percentage:.1f}%)")
            
            if csv_stats['patches_per_slide']:
                pps = csv_stats['patches_per_slide']
                print(f"  Patches per slide:")
                print(f"    Mean: {pps['mean']:.1f}")
                print(f"    Median: {pps['50%']:.1f}")
                print(f"    Min: {pps['min']:.0f}")
                print(f"    Max: {pps['max']:.0f}")
    
    def create_visualizations(self, output_dir="patch_debug_plots"):
        """
        Create visualization plots
        """
        self.print_header("GENERATING VISUALIZATIONS")
        
        os.makedirs(output_dir, exist_ok=True)
        
        # H5 patch count distribution
        if 'h5_analysis' in self.global_stats:
            h5_stats = self.global_stats['h5_analysis']
            if h5_stats['patch_counts']:
                plt.figure(figsize=(12, 5))
                
                # Histogram
                plt.subplot(1, 2, 1)
                plt.hist(h5_stats['patch_counts'], bins=30, alpha=0.7, edgecolor='black')
                plt.xlabel('Patches per H5 File')
                plt.ylabel('Frequency')
                plt.title('Distribution of Patch Counts per H5 File')
                plt.grid(True, alpha=0.3)
                
                # Box plot
                plt.subplot(1, 2, 2)
                plt.boxplot(h5_stats['patch_counts'])
                plt.ylabel('Patches per H5 File')
                plt.title('Patch Count Distribution (Box Plot)')
                plt.grid(True, alpha=0.3)
                
                plt.tight_layout()
                plt.savefig(os.path.join(output_dir, 'h5_patch_distribution.png'), dpi=300, bbox_inches='tight')
                plt.close()
                self.print_info(f"Saved: h5_patch_distribution.png")
        
        # Feature dimension analysis
        if 'h5_analysis' in self.global_stats:
            h5_stats = self.global_stats['h5_analysis']
            if h5_stats['feature_dimensions']:
                dim_counts = pd.Series(h5_stats['feature_dimensions']).value_counts()
                
                plt.figure(figsize=(10, 6))
                plt.bar(range(len(dim_counts)), dim_counts.values)
                plt.xlabel('Feature Dimension')
                plt.ylabel('Number of Files')
                plt.title('Feature Dimension Distribution')
                plt.xticks(range(len(dim_counts)), dim_counts.index)
                plt.grid(True, alpha=0.3)
                
                plt.tight_layout()
                plt.savefig(os.path.join(output_dir, 'feature_dimensions.png'), dpi=300, bbox_inches='tight')
                plt.close()
                self.print_info(f"Saved: feature_dimensions.png")
        
        # CSV label distribution
        if 'csv_analysis' in self.global_stats:
            csv_stats = self.global_stats['csv_analysis']
            if csv_stats['label_distribution']:
                labels = list(csv_stats['label_distribution'].keys())
                counts = list(csv_stats['label_distribution'].values())
                
                plt.figure(figsize=(10, 6))
                bars = plt.bar(labels, counts, alpha=0.7, edgecolor='black')
                plt.xlabel('Labels')
                plt.ylabel('Count')
                plt.title('Label Distribution')
                plt.grid(True, alpha=0.3)
                
                # Add count labels on bars
                for bar, count in zip(bars, counts):
                    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(counts)*0.01,
                            f'{count:,}', ha='center', va='bottom')
                
                plt.tight_layout()
                plt.savefig(os.path.join(output_dir, 'label_distribution.png'), dpi=300, bbox_inches='tight')
                plt.close()
                self.print_info(f"Saved: label_distribution.png")
    
    def save_detailed_report(self, output_file="patch_debug_report.json"):
        """
        Save detailed report to JSON
        """
        self.print_header("SAVING DETAILED REPORT")
        
        # Convert numpy types to native Python types for JSON serialization
        def convert_numpy(obj):
            if isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            return obj
        
        def recursive_convert(data):
            if isinstance(data, dict):
                return {key: recursive_convert(value) for key, value in data.items()}
            elif isinstance(data, list):
                return [recursive_convert(item) for item in data]
            else:
                return convert_numpy(data)
        
        clean_stats = recursive_convert(self.global_stats)
        
        with open(output_file, 'w') as f:
            json.dump(clean_stats, f, indent=2)
        
        self.print_info(f"Detailed report saved to: {output_file}")
    
    def check_consistency(self):
        """
        Check for consistency issues in patch extraction
        """
        self.print_header("CONSISTENCY CHECK")
        
        issues = []
        
        # Check feature dimensions consistency
        if 'h5_analysis' in self.global_stats:
            h5_stats = self.global_stats['h5_analysis']
            if h5_stats['feature_dimensions']:
                unique_dims = set(h5_stats['feature_dimensions'])
                if len(unique_dims) > 1:
                    issues.append(f"⚠️  Inconsistent feature dimensions: {unique_dims}")
                else:
                    print("✅ Feature dimensions are consistent")
        
        # Check coordinate availability
        if 'h5_analysis' in self.global_stats:
            h5_stats = self.global_stats['h5_analysis']
            coords_available = sum(h5_stats['coordinate_info'])
            total_files = h5_stats['files_analyzed']
            if 0 < coords_available < total_files:
                issues.append(f"⚠️  Inconsistent coordinate availability: {coords_available}/{total_files} files have coordinates")
            elif coords_available == 0:
                issues.append("⚠️  No coordinate information available in any H5 file")
            else:
                print("✅ Coordinate information is consistent")
        
        # Check patch count variations
        if 'h5_analysis' in self.global_stats:
            h5_stats = self.global_stats['h5_analysis']
            if h5_stats['patch_counts']:
                patch_counts = h5_stats['patch_counts']
                cv = np.std(patch_counts) / np.mean(patch_counts)  # Coefficient of variation
                if cv > 0.5:  # More than 50% variation
                    issues.append(f"⚠️  High variation in patch counts (CV: {cv:.2f})")
                else:
                    print("✅ Patch counts are reasonably consistent")
        
        if issues:
            print("\n🚨 POTENTIAL ISSUES DETECTED:")
            for issue in issues:
                print(f"  {issue}")
        else:
            print("\n🎉 No major consistency issues detected!")
        
        return issues

def main():
    parser = argparse.ArgumentParser(description='Debug patch extraction process')
    parser.add_argument('--h5_dir', type=str, help='Directory containing H5 patch files')
    parser.add_argument('--image_dir', type=str, help='Directory containing image patch files')
    parser.add_argument('--csv_file', type=str, help='CSV file mapping patches to labels')
    parser.add_argument('--output_dir', type=str, default='patch_debug_output', 
                       help='Output directory for reports and plots')
    parser.add_argument('--sample_limit', type=int, help='Limit number of files to analyze')
    parser.add_argument('--quiet', action='store_true', help='Suppress verbose output')
    
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Initialize debugger
    debugger = PatchDebugger(verbose=not args.quiet)
    
    # Run analyses
    if args.h5_dir:
        debugger.analyze_h5_patches(args.h5_dir, args.sample_limit)
    
    if args.image_dir:
        debugger.analyze_image_patches(args.image_dir, args.sample_limit)
    
    if args.csv_file:
        debugger.analyze_csv_mapping(args.csv_file)
    
    # Generate reports
    debugger.generate_statistics_report()
    debugger.check_consistency()
    debugger.create_visualizations(os.path.join(args.output_dir, 'plots'))
    debugger.save_detailed_report(os.path.join(args.output_dir, 'detailed_report.json'))
    
    print(f"\n🎯 Analysis complete! Check {args.output_dir} for detailed results.")

if __name__ == "__main__":
    # Example usage if run directly
    if len(os.sys.argv) == 1:
        print("PATCH DEBUG TOOL - Example Usage:")
        print("\n# Analyze H5 patch files:")
        print("python patch_debug_tool.py --h5_dir ./features --output_dir ./debug_results")
        print("\n# Analyze image patches:")
        print("python patch_debug_tool.py --image_dir ./patches --output_dir ./debug_results")
        print("\n# Analyze with CSV mapping:")
        print("python patch_debug_tool.py --h5_dir ./features --csv_file ./data.csv")
        print("\n# Quick analysis (sample only):")
        print("python patch_debug_tool.py --h5_dir ./features --sample_limit 100")
    else:
        main()