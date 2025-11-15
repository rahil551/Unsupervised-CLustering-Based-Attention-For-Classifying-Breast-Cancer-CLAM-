# clean_test_attention_mb_fixed.py - Fixed version for CLAM Multi-Branch
import torch
import numpy as np
import pandas as pd
import h5py
import os
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from train_mb import CLAM_MB_Fixed  # Fixed import
import argparse

def reconstruct_coordinates(n_patches, image_shape, patch_size=256):
    """
    Reconstruct patch coordinates when missing
    """
    height, width = image_shape[:2]
    coordinates = []
    
    # Generate grid coordinates
    patches_per_row = max(1, width // patch_size)
    patches_per_col = max(1, height // patch_size)
    
    for i in range(patches_per_col):
        for j in range(patches_per_row):
            x = j * patch_size
            y = i * patch_size
            coordinates.append([x, y])
            if len(coordinates) >= n_patches:
                break
        if len(coordinates) >= n_patches:
            break
    
    # Fill remaining if needed
    while len(coordinates) < n_patches:
        x = np.random.randint(0, max(1, width - patch_size))
        y = np.random.randint(0, max(1, height - patch_size))
        coordinates.append([x, y])
    
    return np.array(coordinates[:n_patches])

def analyze_test_slide(model, device, features_dir, slide_info, fold_num):
    """
    Analyze attention for a single test slide (CLAM-MB version)
    """
    slide_id = slide_info['slide_id']
    
    # Load features
    feature_path = os.path.join(features_dir, f"{slide_id}.h5")
    if not os.path.exists(feature_path):
        print(f"[ERROR] Features not found: {feature_path}")
        return None
    
    with h5py.File(feature_path, 'r') as f:
        features = torch.from_numpy(f['features'][:]).float().to(device)
        original_coords = f['coords'][:]
    
    # Get attention - CLAM-MB returns tuple (A_a, A_b)
    with torch.no_grad():
        logits, Y_prob, Y_hat, attention_tuple = model(features)
    
    # Unpack attention tuple
    A_a, A_b = attention_tuple
    
    # Convert to numpy
    attention_a = A_a.cpu().numpy().flatten()
    attention_b = A_b.cpu().numpy().flatten()
    
    # Create combined attention (average of both branches)
    attention_combined = (attention_a + attention_b) / 2
    
    prediction = Y_hat.item()
    prob = Y_prob.cpu().numpy()[0]
    
    # Load original image
    if not os.path.exists(slide_info['path']):
        print(f"[ERROR] Image not found: {slide_info['path']}")
        return None
    
    image = Image.open(slide_info['path']).convert('RGB')
    image_array = np.array(image)
    
    # Handle coordinates
    n_patches = len(attention_combined)
    if len(original_coords) != n_patches:
        coordinates = reconstruct_coordinates(n_patches, image_array.shape)
        coord_reconstructed = True
    else:
        coordinates = original_coords
        coord_reconstructed = False
    
    # Create attention heatmaps for both branches and combined
    height, width = image_array.shape[:2]
    heatmap_a = np.zeros((height, width), dtype=np.float32)
    heatmap_b = np.zeros((height, width), dtype=np.float32)
    heatmap_combined = np.zeros((height, width), dtype=np.float32)
    
    patch_size = 256
    for i in range(min(len(coordinates), len(attention_combined))):
        x, y = int(coordinates[i][0]), int(coordinates[i][1])
        att_a = attention_a[i]
        att_b = attention_b[i]
        att_combined = attention_combined[i]
        
        x_end = min(x + patch_size, width)
        y_end = min(y + patch_size, height)
        
        if 0 <= x < width and 0 <= y < height:
            heatmap_a[y:y_end, x:x_end] += att_a
            heatmap_b[y:y_end, x:x_end] += att_b
            heatmap_combined[y:y_end, x:x_end] += att_combined
    
    # Normalize heatmaps
    for heatmap in [heatmap_a, heatmap_b, heatmap_combined]:
        if heatmap.max() > 0:
            heatmap /= heatmap.max()
    
    return {
        'slide_id': slide_id,
        'image_array': image_array,
        'heatmap_a': heatmap_a,
        'heatmap_b': heatmap_b,
        'heatmap_combined': heatmap_combined,
        'attention_a': attention_a,
        'attention_b': attention_b,
        'attention_combined': attention_combined,
        'coordinates': coordinates,
        'prediction': prediction,
        'probability': prob,
        'true_label': slide_info['label'],
        'tumor_type': slide_info['tumor_type'],
        'coord_reconstructed': coord_reconstructed,
        'fold_num': fold_num
    }

def visualize_test_slide_mb(result, output_dir=None):
    """
    Create visualization for test slide with Multi-Branch attention
    """
    slide_id = result['slide_id']
    image_array = result['image_array']
    heatmap_a = result['heatmap_a']
    heatmap_b = result['heatmap_b']
    heatmap_combined = result['heatmap_combined']
    attention_a = result['attention_a']
    attention_b = result['attention_b']
    attention_combined = result['attention_combined']
    coordinates = result['coordinates']
    prediction = result['prediction']
    prob = result['probability']
    true_label = result['true_label']
    tumor_type = result['tumor_type']
    fold_num = result['fold_num']
    
    # Create visualization with 3 rows, 3 columns
    fig, axes = plt.subplots(3, 3, figsize=(18, 18))
    
    # Row 1: Original image and branch heatmaps
    # 1. Original test image
    axes[0, 0].imshow(image_array)
    axes[0, 0].set_title(f'TEST Image (Fold {fold_num})\n{slide_id}', 
                        fontweight='bold', color='blue')
    axes[0, 0].axis('off')
    
    # 2. Branch A attention heatmap
    im1 = axes[0, 1].imshow(heatmap_a, cmap='Reds')
    axes[0, 1].set_title('Branch A Attention\n(Benign-focused)', fontweight='bold', color='red')
    axes[0, 1].axis('off')
    plt.colorbar(im1, ax=axes[0, 1], shrink=0.8)
    
    # 3. Branch B attention heatmap
    im2 = axes[0, 2].imshow(heatmap_b, cmap='Blues')
    axes[0, 2].set_title('Branch B Attention\n(Malignant-focused)', fontweight='bold', color='blue')
    axes[0, 2].axis('off')
    plt.colorbar(im2, ax=axes[0, 2], shrink=0.8)
    
    # Row 2: Combined attention and overlays
    # 4. Combined attention heatmap
    im3 = axes[1, 0].imshow(heatmap_combined, cmap='jet')
    axes[1, 0].set_title('Combined Attention\n(Average)', fontweight='bold')
    axes[1, 0].axis('off')
    plt.colorbar(im3, ax=axes[1, 0], shrink=0.8)
    
    # 5. Branch A overlay
    axes[1, 1].imshow(image_array)
    axes[1, 1].imshow(heatmap_a, cmap='Reds', alpha=0.5)
    axes[1, 1].set_title('Branch A Overlay', fontweight='bold')
    axes[1, 1].axis('off')
    
    # 6. Branch B overlay
    axes[1, 2].imshow(image_array)
    axes[1, 2].imshow(heatmap_b, cmap='Blues', alpha=0.5)
    axes[1, 2].set_title('Branch B Overlay', fontweight='bold')
    axes[1, 2].axis('off')
    
    # Row 3: Analysis plots
    # 7. Attention distributions comparison
    axes[2, 0].hist(attention_a, bins=20, alpha=0.7, color='red', label='Branch A', density=True)
    axes[2, 0].hist(attention_b, bins=20, alpha=0.7, color='blue', label='Branch B', density=True)
    axes[2, 0].axvline(attention_a.mean(), color='red', linestyle='--', 
                      label=f'Branch A Mean: {attention_a.mean():.4f}')
    axes[2, 0].axvline(attention_b.mean(), color='blue', linestyle='--', 
                      label=f'Branch B Mean: {attention_b.mean():.4f}')
    axes[2, 0].set_title('Branch Attention Comparison', fontweight='bold')
    axes[2, 0].set_xlabel('Attention Weight')
    axes[2, 0].set_ylabel('Density')
    axes[2, 0].legend(fontsize=8)
    axes[2, 0].grid(True, alpha=0.3)
    
    # 8. Branch correlation scatter plot
    axes[2, 1].scatter(attention_a, attention_b, alpha=0.6, s=20, c='purple')
    axes[2, 1].plot([0, max(attention_a.max(), attention_b.max())], 
                   [0, max(attention_a.max(), attention_b.max())], 'k--', alpha=0.5)
    correlation = np.corrcoef(attention_a, attention_b)[0, 1]
    axes[2, 1].set_xlabel('Branch A Attention')
    axes[2, 1].set_ylabel('Branch B Attention')
    axes[2, 1].set_title(f'Branch Correlation\nr = {correlation:.3f}', fontweight='bold')
    axes[2, 1].grid(True, alpha=0.3)
    
    # 9. Prediction summary
    axes[2, 2].axis('off')
    pred_label = 'Malignant' if prediction == 1 else 'Benign'
    true_label_cap = true_label.capitalize()
    
    correct = pred_label.lower() == true_label.lower()
    bg_color = 'lightgreen' if correct else 'lightcoral'
    
    # Determine which branch is more active
    branch_a_activity = attention_a.mean()
    branch_b_activity = attention_b.mean()
    dominant_branch = "A (Benign)" if branch_a_activity > branch_b_activity else "B (Malignant)"
    
    summary_text = f"""
FOLD {fold_num} TEST EVALUATION - CLAM-MB

True Label: {true_label_cap}
Tumor Type: {tumor_type}

Predicted: {pred_label}
Confidence: {prob[prediction]:.3f}
Result: {'CORRECT' if correct else 'INCORRECT'}

Probabilities:
• Benign: {prob[0]:.3f}
• Malignant: {prob[1]:.3f}

Multi-Branch Analysis:
• Branch A (Benign): {branch_a_activity:.4f}
• Branch B (Malignant): {branch_b_activity:.4f}
• Dominant Branch: {dominant_branch}
• Correlation: {correlation:.3f}

Combined Attention:
• Mean: {attention_combined.mean():.4f}
• Std: {attention_combined.std():.4f}
• Max: {attention_combined.max():.4f}

Data Info:
• Patches: {len(attention_combined)}
• Coordinates: {len(coordinates)}
• Reconstructed: {'Yes' if result['coord_reconstructed'] else 'No'}

VALIDATION STATUS:
> Unseen test data
> Multi-branch analysis
> Class-specific attention
    """
    
    axes[2, 2].text(0.05, 0.95, summary_text, transform=axes[2, 2].transAxes,
                   fontsize=8, verticalalignment='top', fontfamily='monospace',
                   bbox=dict(boxstyle="round,pad=0.3", facecolor=bg_color, alpha=0.3))
    
    # Overall title
    status = 'CORRECT' if correct else 'INCORRECT'
    plt.suptitle(f'CLAM-MB TEST Analysis (Fold {fold_num}): {slide_id} - {status}\n'
                f'True: {true_label_cap} | Predicted: {pred_label} | Confidence: {prob[prediction]:.3f} | Dominant: {dominant_branch}', 
                fontsize=16, fontweight='bold', 
                color='green' if correct else 'red')
    
    plt.tight_layout()
    
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        save_path = os.path.join(output_dir, f'TEST_MB_fold_{fold_num}_{slide_id}.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"[SAVED] {save_path}")
        
        # Also save individual attention maps as numpy arrays
        np.save(os.path.join(output_dir, f'{slide_id}_attention_branch_a.npy'), attention_a)
        np.save(os.path.join(output_dir, f'{slide_id}_attention_branch_b.npy'), attention_b)
        np.save(os.path.join(output_dir, f'{slide_id}_attention_combined.npy'), attention_combined)
    
    plt.show()
    
    return correct

def analyze_fold_test_attention(fold_num, model_path, features_dir, csv_dir, output_dir, max_slides=8):
    """
    Analyze attention for test slides in a specific fold (CLAM-MB version)
    """
    print(f"TEST ATTENTION ANALYSIS - FOLD {fold_num} (CLAM-MB)")
    print("=" * 60)
    
    # Load test CSV directly
    test_csv_path = os.path.join(csv_dir, f'fold_{fold_num}', 'test.csv')
    
    if not os.path.exists(test_csv_path):
        print(f"[ERROR] Test CSV not found: {test_csv_path}")
        return None
    
    print(f"Using test CSV: {test_csv_path}")
    
    # Load test data
    test_df = pd.read_csv(test_csv_path)
    test_slides = test_df.groupby('slide_id').first().reset_index()
    
    print(f"Test set info:")
    print(f"   Total test slides: {len(test_slides)}")
    
    # Show label distribution
    label_counts = test_slides['label'].value_counts()
    print(f"   Benign: {label_counts.get('benign', 0)}")
    print(f"   Malignant: {label_counts.get('malignant', 0)}")
    
    # Load model with dimension detection
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"   Device: {device}")
    
    if not os.path.exists(model_path):
        print(f"[ERROR] Model not found: {model_path}")
        return None
    
    # Load checkpoint and detect input dimension
    print("Loading CLAM-MB model checkpoint...")
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    
    # Detect input dimension from model weights
    fc_weight_shape = checkpoint['model_state_dict']['fc.0.weight'].shape
    input_dim = fc_weight_shape[1]
    print(f"Detected input dimension: {input_dim}")
    
    # Create CLAM-MB model with correct dimensions
    model = CLAM_MB_Fixed(
        input_dim=input_dim,  # Use detected dimension
        size_arg='small', 
        dropout=True, 
        k_sample=8, 
        n_classes=2,
        subtyping=True  # Enable subtyping for full multi-branch functionality
    )
    
    # Load the state dict
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    # Get validation metrics if available
    val_metrics = checkpoint.get('val_metrics', {})
    val_auc = val_metrics.get('auc_roc', 'Unknown')
    print(f"   Model validation AUC: {val_auc}")
    
    # Select slides to analyze
    selected_slides = test_slides.head(max_slides)
    
    print(f"\nAnalyzing {len(selected_slides)} test slides with CLAM-MB:")
    
    # Analyze each slide
    results = []
    correct_predictions = 0
    
    for i, (_, slide_info) in enumerate(selected_slides.iterrows()):
        slide_id = slide_info['slide_id']
        print(f"\nProcessing slide {i+1}/{len(selected_slides)}: {slide_id}")
        
        try:
            result = analyze_test_slide(model, device, features_dir, slide_info, fold_num)
            if result:
                correct = visualize_test_slide_mb(result, output_dir)
                results.append(result)
                if correct:
                    correct_predictions += 1
                    
        except Exception as e:
            print(f"[ERROR] Processing {slide_id}: {e}")
            import traceback
            traceback.print_exc()
    
    # Summary with multi-branch analysis
    if results:
        total = len(results)
        accuracy = correct_predictions / total if total > 0 else 0
        
        print(f"\nFOLD {fold_num} CLAM-MB TEST SUMMARY")
        print("=" * 40)
        print(f"Slides analyzed: {total}")
        print(f"Correct predictions: {correct_predictions}/{total} ({accuracy:.1%})")
        print(f"Model validation AUC: {val_auc}")
        
        # Calculate average confidence and branch statistics
        confidences = [r['probability'][r['prediction']] for r in results]
        avg_confidence = np.mean(confidences)
        print(f"Average confidence: {avg_confidence:.3f}")
        
        # Multi-branch statistics
        branch_a_activities = [r['attention_a'].mean() for r in results]
        branch_b_activities = [r['attention_b'].mean() for r in results]
        correlations = [np.corrcoef(r['attention_a'], r['attention_b'])[0, 1] for r in results]
        
        print(f"\nMulti-Branch Analysis:")
        print(f"Average Branch A activity: {np.mean(branch_a_activities):.4f}")
        print(f"Average Branch B activity: {np.mean(branch_b_activities):.4f}")
        print(f"Average branch correlation: {np.mean(correlations):.3f}")
        
        # Per-label accuracy
        benign_results = [r for r in results if r['true_label'] == 'benign']
        malignant_results = [r for r in results if r['true_label'] == 'malignant']
        
        if benign_results:
            benign_correct = sum(1 for r in benign_results if (r['prediction'] == 0))
            benign_acc = benign_correct / len(benign_results)
            print(f"Benign accuracy: {benign_acc:.1%} ({benign_correct}/{len(benign_results)})")
            
        if malignant_results:
            malignant_correct = sum(1 for r in malignant_results if (r['prediction'] == 1))
            malignant_acc = malignant_correct / len(malignant_results)
            print(f"Malignant accuracy: {malignant_acc:.1%} ({malignant_correct}/{len(malignant_results)})")
        
        print(f"\nThese results show true generalization on unseen test data with multi-branch attention!")
        print(f"Visualizations saved to: {output_dir}")
    
    return results

def main():
    parser = argparse.ArgumentParser(description='CLAM-MB Test Attention Analysis')
    parser.add_argument('--fold', type=int, required=True, help='Fold number (0-4)')
    parser.add_argument('--csv_dir', type=str, default=r'C:\CLAM_enhacned\dataset',
                       help='Directory containing fold directories')
    parser.add_argument('--features_dir', type=str, default=r'C:\CLAM_enhacned\densenet_features',
                       help='Features directory')
    parser.add_argument('--results_dir', type=str, default=r'C:\CLAM_enhacned\clam_mb_results_complete',
                       help='Results directory with trained models')
    parser.add_argument('--output_dir', type=str, default=None,
                       help='Output directory (default: auto-generated)')
    parser.add_argument('--max_slides', type=int, default=8,
                       help='Maximum number of slides to analyze')
    
    args = parser.parse_args()
    
    # Auto-generate output directory if not provided
    if args.output_dir is None:
        args.output_dir = rf'C:\CLAM_enhaacned\clean_test_attention_mb_fold_{args.fold}'
    
    # Build paths
    model_path = os.path.join(args.results_dir, f'best_model_fold_{args.fold}.pth')
    
    print("CLAM-MB TEST ATTENTION ANALYZER")
    print("=" * 50)
    print(f"Fold: {args.fold}")
    print(f"Model: {model_path}")
    print(f"Output: {args.output_dir}")
    print("=" * 50)
    
    # Run analysis
    results = analyze_fold_test_attention(
        args.fold, model_path, args.features_dir, 
        args.csv_dir, args.output_dir, args.max_slides
    )
    
    if results:
        print(f"\nCLAM-MB analysis completed successfully!")
    else:
        print(f"\nCLAM-MB analysis failed!")

if __name__ == "__main__":
    main()