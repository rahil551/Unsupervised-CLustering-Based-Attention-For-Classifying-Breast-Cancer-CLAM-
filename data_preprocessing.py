# fixed_breakhis_preprocessing_three_way.py - Creates train/val/test splits per fold
import os
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold, train_test_split
import argparse

def create_breakhis_csv_three_way(data_dir, output_dir, magnification='400X', val_ratio=0.2, test_ratio=0.2):
    """
    Create CSV files with proper train/val/test splits for CLAM processing
    Structure: BreaKHis_v1/BreaKHis_v1/histology_slides/breast/{benign|malignant}/SOB/{tumor_type}/
    
    Args:
        data_dir: Path to BreakHis directory
        output_dir: Output directory for CSV files
        magnification: Magnification level to process
        val_ratio: Proportion of data for validation (0.2 = 20%)
        test_ratio: Proportion of data for test (0.2 = 20%)
    """
    print(f"Processing BreakHis dataset for magnification: {magnification}")
    print(f"Data directory: {data_dir}")
    print(f"Split ratios - Train: {1-val_ratio-test_ratio:.1f}, Val: {val_ratio:.1f}, Test: {test_ratio:.1f}")
    
    # Define the correct base path based on your structure
    base_path = os.path.join(data_dir, 'BreaKHis_v1', 'histology_slides', 'breast')
    
    if not os.path.exists(base_path):
        print(f"Base path not found: {base_path}")
        return None
    
    slides_data = []
    
    # Process benign samples
    print("\nProcessing benign samples...")
    benign_path = os.path.join(base_path, 'benign', 'SOB')
    
    if os.path.exists(benign_path):
        benign_count = 0
        for tumor_type in os.listdir(benign_path):
            tumor_type_path = os.path.join(benign_path, tumor_type)
            if os.path.isdir(tumor_type_path):
                print(f"  Processing benign {tumor_type}...")
                
                # List patient/slide directories in this tumor type
                patient_dirs = [d for d in os.listdir(tumor_type_path) if os.path.isdir(os.path.join(tumor_type_path, d))]
                
                for patient_dir in patient_dirs:
                    patient_path = os.path.join(tumor_type_path, patient_dir)
                    
                    # Check if magnification directory exists
                    mag_path = os.path.join(patient_path, magnification)
                    if os.path.exists(mag_path):
                        # Extract patient ID from directory name (e.g., SOB_B_A_14-22549AE -> 14-22549AE)
                        if '_' in patient_dir:
                            patient_id = patient_dir.split('_')[-1]
                        else:
                            patient_id = patient_dir
                        
                        # Get all image files in this magnification
                        image_files = [f for f in os.listdir(mag_path) 
                                     if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
                        
                        for image_file in image_files:
                            slides_data.append({
                                'slide_id': patient_dir,
                                'patient_id': patient_id,
                                'image_file': image_file,
                                'label': 'benign',
                                'tumor_type': tumor_type,
                                'magnification': magnification,
                                'path': os.path.join(mag_path, image_file)
                            })
                            benign_count += 1
                
                print(f"    Found {len([x for x in slides_data if x['label'] == 'benign' and x['tumor_type'] == tumor_type])} {tumor_type} images")
        
        print(f"  Total benign images: {benign_count}")
    else:
        print(f"  Benign path not found: {benign_path}")
    
    # Process malignant samples
    print("\nProcessing malignant samples...")
    malignant_path = os.path.join(base_path, 'malignant', 'SOB')
    
    if os.path.exists(malignant_path):
        malignant_count = 0
        for tumor_type in os.listdir(malignant_path):
            tumor_type_path = os.path.join(malignant_path, tumor_type)
            if os.path.isdir(tumor_type_path):
                print(f"  Processing malignant {tumor_type}...")
                
                # List patient/slide directories in this tumor type
                patient_dirs = [d for d in os.listdir(tumor_type_path) if os.path.isdir(os.path.join(tumor_type_path, d))]
                
                for patient_dir in patient_dirs:
                    patient_path = os.path.join(tumor_type_path, patient_dir)
                    
                    # Check if magnification directory exists
                    mag_path = os.path.join(patient_path, magnification)
                    if os.path.exists(mag_path):
                        # Extract patient ID from directory name
                        if '_' in patient_dir:
                            patient_id = patient_dir.split('_')[-1]
                        else:
                            patient_id = patient_dir
                        
                        # Get all image files in this magnification
                        image_files = [f for f in os.listdir(mag_path) 
                                     if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
                        
                        for image_file in image_files:
                            slides_data.append({
                                'slide_id': patient_dir,
                                'patient_id': patient_id,
                                'image_file': image_file,
                                'label': 'malignant',
                                'tumor_type': tumor_type,
                                'magnification': magnification,
                                'path': os.path.join(mag_path, image_file)
                            })
                            malignant_count += 1
                
                print(f"    Found {len([x for x in slides_data if x['label'] == 'malignant' and x['tumor_type'] == tumor_type])} {tumor_type} images")
        
        print(f"  Total malignant images: {malignant_count}")
    else:
        print(f"  Malignant path not found: {malignant_path}")
    
    if not slides_data:
        print("No images found! Please check magnification or file extensions.")
        return None
    
    # Create DataFrame
    df = pd.DataFrame(slides_data)
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"\nDataset Summary:")
    print(f"Total images: {len(df)}")
    print(f"Benign images: {len(df[df['label'] == 'benign'])}")
    print(f"Malignant images: {len(df[df['label'] == 'malignant'])}")
    print(f"Unique patients: {len(df['patient_id'].unique())}")
    print(f"Tumor types: {', '.join(sorted(df['tumor_type'].unique()))}")
    
    # Create patient-level stratified splits with three-way division
    print(f"\nCreating 5-fold cross-validation with train/val/test splits...")
    unique_patients = df['patient_id'].unique()
    
    # Get patient labels for stratification
    patient_labels = []
    for patient in unique_patients:
        patient_df = df[df['patient_id'] == patient]
        # Use majority label for patient
        label = 1 if patient_df['label'].mode()[0] == 'malignant' else 0
        patient_labels.append(label)
    
    # Create stratified folds for outer CV loop
    skf_outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    for fold_idx, (trainval_patients_idx, test_patients_idx) in enumerate(skf_outer.split(unique_patients, patient_labels)):
        # First split: separate test set
        trainval_patient_ids = unique_patients[trainval_patients_idx]
        test_patient_ids = unique_patients[test_patients_idx]
        
        # Get labels for train+val patients for inner stratification
        trainval_labels = [patient_labels[i] for i in trainval_patients_idx]
        
        # Second split: separate train and validation from remaining data
        # Calculate validation size as proportion of remaining data after test split
        remaining_data_ratio = 1 - test_ratio  # 0.8 if test_ratio = 0.2
        val_size_of_remaining = val_ratio / remaining_data_ratio  # 0.2 / 0.8 = 0.25
        
        # Validate the calculation
        if val_size_of_remaining >= 1.0 or val_size_of_remaining <= 0.0:
            print(f"Error: Invalid split calculation. val_ratio={val_ratio}, test_ratio={test_ratio}")
            print(f"Resulting val_size_of_remaining={val_size_of_remaining}")
            print("Please ensure val_ratio + test_ratio < 1.0 and both are positive")
            return None
        
        train_patients_idx, val_patients_idx = train_test_split(
            range(len(trainval_patient_ids)),
            test_size=val_size_of_remaining,  # Use calculated proportion
            stratify=trainval_labels,
            random_state=42
        )
        
        train_patient_ids = trainval_patient_ids[train_patients_idx]
        val_patient_ids = trainval_patient_ids[val_patients_idx]
        
        # Create DataFrames for each split
        train_df = df[df['patient_id'].isin(train_patient_ids)]
        val_df = df[df['patient_id'].isin(val_patient_ids)]
        test_df = df[df['patient_id'].isin(test_patient_ids)]
        
        # Calculate detailed statistics
        train_benign = len(train_df[train_df['label'] == 'benign'])
        train_malignant = len(train_df[train_df['label'] == 'malignant'])
        val_benign = len(val_df[val_df['label'] == 'benign'])
        val_malignant = len(val_df[val_df['label'] == 'malignant'])
        test_benign = len(test_df[test_df['label'] == 'benign'])
        test_malignant = len(test_df[test_df['label'] == 'malignant'])
        
        print(f"\n  Fold {fold_idx}:")
        print(f"    Train: {len(train_df)} images ({len(train_patient_ids)} patients) - {train_benign} benign, {train_malignant} malignant")
        print(f"    Val:   {len(val_df)} images ({len(val_patient_ids)} patients) - {val_benign} benign, {val_malignant} malignant")
        print(f"    Test:  {len(test_df)} images ({len(test_patient_ids)} patients) - {test_benign} benign, {test_malignant} malignant")
        
        # Calculate class ratios for each split (use different variable names to avoid collision)
        train_class_ratio = train_malignant / train_benign if train_benign > 0 else float('inf')
        val_class_ratio = val_malignant / val_benign if val_benign > 0 else float('inf')
        test_class_ratio = test_malignant / test_benign if test_benign > 0 else float('inf')
        
        print(f"    Class ratios (M/B): Train={train_class_ratio:.2f}, Val={val_class_ratio:.2f}, Test={test_class_ratio:.2f}")
        
        # Save fold data
        fold_dir = os.path.join(output_dir, f'fold_{fold_idx}')
        os.makedirs(fold_dir, exist_ok=True)
        
        train_df.to_csv(os.path.join(fold_dir, 'train.csv'), index=False)
        val_df.to_csv(os.path.join(fold_dir, 'val.csv'), index=False)
        test_df.to_csv(os.path.join(fold_dir, 'test.csv'), index=False)
        
        # Save patient lists for verification
        with open(os.path.join(fold_dir, 'patient_splits.txt'), 'w') as f:
            f.write(f"Fold {fold_idx} Patient Splits\n")
            f.write("="*30 + "\n")
            f.write(f"Train patients: {', '.join(train_patient_ids)}\n\n")
            f.write(f"Val patients: {', '.join(val_patient_ids)}\n\n")
            f.write(f"Test patients: {', '.join(test_patient_ids)}\n\n")
            f.write(f"Statistics:\n")
            f.write(f"  Train: {len(train_df)} images, {len(train_patient_ids)} patients\n")
            f.write(f"  Val: {len(val_df)} images, {len(val_patient_ids)} patients\n")
            f.write(f"  Test: {len(test_df)} images, {len(test_patient_ids)} patients\n")
    
    # Save complete dataset
    complete_csv_path = os.path.join(output_dir, f'breakhis_{magnification}_complete.csv')
    df.to_csv(complete_csv_path, index=False)
    
    # Create summary statistics
    create_split_summary(output_dir, magnification)
    
    print(f"\nSuccessfully created dataset CSV files with train/val/test splits!")
    print(f"Output directory: {output_dir}")
    print(f"Complete dataset: {complete_csv_path}")
    print(f"\nIMPORTANT: Each fold now has:")
    print(f"  - train.csv: For training the model")
    print(f"  - val.csv: For early stopping and hyperparameter tuning")
    print(f"  - test.csv: For final unbiased evaluation (use only once!)")
    
    return df

def create_split_summary(output_dir, magnification):
    """
    Create a summary of all fold statistics
    """
    summary_data = []
    
    for fold_idx in range(5):
        fold_dir = os.path.join(output_dir, f'fold_{fold_idx}')
        
        # Load each split
        train_df = pd.read_csv(os.path.join(fold_dir, 'train.csv'))
        val_df = pd.read_csv(os.path.join(fold_dir, 'val.csv'))
        test_df = pd.read_csv(os.path.join(fold_dir, 'test.csv'))
        
        for split_name, split_df in [('train', train_df), ('val', val_df), ('test', test_df)]:
            benign_count = len(split_df[split_df['label'] == 'benign'])
            malignant_count = len(split_df[split_df['label'] == 'malignant'])
            total_count = len(split_df)
            patient_count = len(split_df['patient_id'].unique())
            
            summary_data.append({
                'fold': fold_idx,
                'split': split_name,
                'total_images': total_count,
                'total_patients': patient_count,
                'benign_images': benign_count,
                'malignant_images': malignant_count,
                'class_ratio': malignant_count / benign_count if benign_count > 0 else float('inf'),
                'benign_percentage': (benign_count / total_count) * 100 if total_count > 0 else 0,
                'malignant_percentage': (malignant_count / total_count) * 100 if total_count > 0 else 0
            })
    
    # Save summary
    summary_df = pd.DataFrame(summary_data)
    summary_path = os.path.join(output_dir, f'fold_summary_{magnification}.csv')
    summary_df.to_csv(summary_path, index=False)
    
    print(f"Fold summary saved to: {summary_path}")
    
    # Print summary statistics
    print(f"\nCross-validation balance summary:")
    for split in ['train', 'val', 'test']:
        split_data = summary_df[summary_df['split'] == split]
        mean_ratio = split_data['class_ratio'].mean()
        std_ratio = split_data['class_ratio'].std()
        mean_images = split_data['total_images'].mean()
        std_images = split_data['total_images'].std()
        
        print(f"  {split.upper()} - Images: {mean_images:.0f}±{std_images:.0f}, "
              f"Class ratio: {mean_ratio:.2f}±{std_ratio:.2f}")

def preview_sample_data(csv_path, num_samples=5):
    """
    Preview some sample data from the created CSV
    """
    df = pd.read_csv(csv_path)
    
    print(f"\nPreview of {num_samples} sample entries:")
    print("="*80)
    
    for i in range(min(num_samples, len(df))):
        row = df.iloc[i]
        print(f"Sample {i+1}:")
        print(f"  Slide ID: {row['slide_id']}")
        print(f"  Patient ID: {row['patient_id']}")
        print(f"  Label: {row['label']}")
        print(f"  Tumor Type: {row['tumor_type']}")
        print(f"  Image File: {row['image_file']}")
        print(f"  Path exists: {os.path.exists(row['path'])}")
        print()

def main():
    parser = argparse.ArgumentParser(description='BreakHis preprocessing with train/val/test splits')
    parser.add_argument('--data_dir', type=str, required=True,
                       help='Path to your BreakHis directory (containing BreaKHis_v1)')
    parser.add_argument('--output_dir', type=str, default='./breakhis_three_way',
                       help='Output directory for CSV files')
    parser.add_argument('--magnification', type=str, default='400X',
                       choices=['40X', '100X', '200X', '400X'],
                       help='Magnification level to process')
    parser.add_argument('--val_ratio', type=float, default=0.2,
                       help='Proportion of data for validation (default: 0.2)')
    parser.add_argument('--test_ratio', type=float, default=0.2,
                       help='Proportion of data for test (default: 0.2)')
    parser.add_argument('--preview', action='store_true',
                       help='Preview sample data after creation')
    
    args = parser.parse_args()
    
    # Validate ratios
    if args.val_ratio + args.test_ratio >= 1.0:
        print("Error: val_ratio + test_ratio must be less than 1.0")
        return 1
    
    print("BreakHis Preprocessing with Train/Val/Test Splits")
    print("="*55)
    print(f"Split configuration:")
    print(f"  Train: {1-args.val_ratio-args.test_ratio:.1%}")
    print(f"  Validation: {args.val_ratio:.1%}")
    print(f"  Test: {args.test_ratio:.1%}")
    print("="*55)
    
    # Create the CSV with three-way splits
    df = create_breakhis_csv_three_way(
        args.data_dir, 
        args.output_dir, 
        args.magnification,
        args.val_ratio,
        args.test_ratio
    )
    
    if df is not None:
        print("Processing completed successfully!")
        
        if args.preview:
            complete_csv = os.path.join(args.output_dir, f'breakhis_{args.magnification}_complete.csv')
            preview_sample_data(complete_csv)
        
        print("\nNext steps:")
        print("1. Use train.csv for model training")
        print("2. Use val.csv for early stopping and validation during training")
        print("3. Use test.csv ONLY for final evaluation after training is complete")
        print("4. Update your training script to use val.csv instead of test.csv for validation")
        
    else:
        print("Processing failed!")
        return 1
    
    return 0

if __name__ == "__main__":
    exit(main())