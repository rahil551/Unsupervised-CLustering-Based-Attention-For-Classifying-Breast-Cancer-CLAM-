# train_clam_mb_complete_fixed.py - Complete CLAM Multi-Branch training script with proper train/val/test splits
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

import pandas as pd
import numpy as np
import h5py
import os
import argparse
from sklearn.metrics import (accuracy_score, roc_auc_score, precision_recall_fscore_support, 
                           balanced_accuracy_score, confusion_matrix, average_precision_score)
from sklearn.utils.class_weight import compute_class_weight
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import time
import pickle
import warnings

class BreakHisDatasetBalanced(Dataset):
    """
    Dataset class for BreakHis features with imbalance handling
    """
    def __init__(self, csv_path, features_dir, label_dict={'benign': 0, 'malignant': 1}):
        self.csv_path = csv_path
        self.features_dir = features_dir
        self.label_dict = label_dict
        
        # Load CSV and get unique slides
        df = pd.read_csv(csv_path)
        self.slide_data = df.groupby('slide_id').first().reset_index()
        
        # Calculate sample weights for balanced sampling
        labels = [self.label_dict[label] for label in self.slide_data['label']]
        class_counts = np.bincount(labels)
        
        # Calculate class weights (inverse frequency)
        self.class_weights = len(labels) / (len(class_counts) * class_counts)
        
        # Calculate sample weights for each slide
        self.sample_weights = [self.class_weights[label] for label in labels]
        
        print(f"Dataset loaded: {len(self.slide_data)} slides")
        label_counts = dict(self.slide_data['label'].value_counts())
        print(f"Labels: {label_counts}")
        
        # Calculate and display class ratio
        if 'malignant' in label_counts and 'benign' in label_counts:
            ratio = label_counts['malignant'] / label_counts['benign']
            print(f"Class ratio (malignant/benign): {ratio:.3f}")
            print(f"Class weights: benign={self.class_weights[0]:.3f}, malignant={self.class_weights[1]:.3f}")
    
    def __len__(self):
        return len(self.slide_data)
    
    def __getitem__(self, idx):
        slide_info = self.slide_data.iloc[idx]
        slide_id = slide_info['slide_id']
        label = self.label_dict[slide_info['label']]
        
        # Load features
        feature_path = os.path.join(self.features_dir, f"{slide_id}.h5")
        
        try:
            with h5py.File(feature_path, 'r') as f:
                features = torch.from_numpy(f['features'][:]).float()
                
                # Handle different feature dimensions
                if features.shape[0] == 0:
                    # Handle empty feature files
                    print(f"Warning: Empty features for {slide_id}")
                    features = torch.zeros((1, 1280), dtype=torch.float32)
                
        except Exception as e:
            print(f"Error loading {feature_path}: {e}")
            # Return dummy data if file is corrupted
            features = torch.zeros((1, 1280), dtype=torch.float32)
        
        return features, torch.tensor(label, dtype=torch.long), slide_id
    
    def get_sample_weights(self):
        """Return sample weights for WeightedRandomSampler"""
        return torch.FloatTensor(self.sample_weights)
    
    def get_class_weights(self):
        """Return class weights for loss function"""
        return torch.FloatTensor(self.class_weights)

class WeightedFocalLoss(nn.Module):
    """
    Weighted Focal Loss for handling class imbalance
    """
    def __init__(self, class_weights=None, alpha=0.25, gamma=2.0, reduction='mean'):
        super().__init__()
        self.class_weights = class_weights
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
    
    def forward(self, inputs, targets):
        # Standard cross entropy
        ce_loss = F.cross_entropy(inputs, targets, weight=self.class_weights, reduction='none')
        
        # Calculate p_t for focal loss
        pt = torch.exp(-ce_loss)
        
        # Focal loss
        focal_loss = (1 - pt) ** self.gamma * ce_loss
        
        # Apply alpha weighting
        if self.alpha is not None:
            alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
            focal_loss = alpha_t * focal_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss

class CLAM_MB_Fixed(nn.Module):
    """
    CLAM Multi-Branch Model - Fixed for all issues
    Multi-branch allows for class-specific attention mechanisms
    """
    def __init__(self, input_dim=1280, size_arg="small", dropout=True, k_sample=8, n_classes=2, subtyping=True):
        super(CLAM_MB_Fixed, self).__init__()
        
        self.size_dict = {"small": [1024, 512, 256], "big": [1024, 512, 384]}
        size = self.size_dict[size_arg]
        
        self.input_dim = input_dim
        self.n_classes = n_classes
        self.k_sample = k_sample
        self.subtyping = subtyping
        
        # Feature projection - FIXED: No BatchNorm for MIL compatibility
        fc_layers = [nn.Linear(input_dim, size[0])]
        if dropout:
            fc_layers.append(nn.Dropout(0.5))  # Increased dropout
        self.fc = nn.Sequential(*fc_layers)
        
        # Multi-branch attention mechanisms - one for each class
        self.attention_net_a = nn.Sequential(
            nn.Linear(size[0], size[1]),
            nn.ReLU(),
            nn.Dropout(0.4) if dropout else nn.Identity(),
            nn.Linear(size[1], size[2]),
            nn.ReLU(),
            nn.Dropout(0.3) if dropout else nn.Identity(),
            nn.Linear(size[2], 1)
        )
        
        self.attention_net_b = nn.Sequential(
            nn.Linear(size[0], size[1]),
            nn.ReLU(),
            nn.Dropout(0.4) if dropout else nn.Identity(),
            nn.Linear(size[1], size[2]),
            nn.ReLU(),
            nn.Dropout(0.3) if dropout else nn.Identity(),
            nn.Linear(size[2], 1)
        )
        
        # Classifier for each branch
        self.classifier_a = nn.Sequential(
            nn.Linear(size[0], size[1]),
            nn.ReLU(),
            nn.Dropout(0.5) if dropout else nn.Identity(),
            nn.Linear(size[1], 1)
        )
        
        self.classifier_b = nn.Sequential(
            nn.Linear(size[0], size[1]),
            nn.ReLU(),
            nn.Dropout(0.5) if dropout else nn.Identity(),
            nn.Linear(size[1], 1)
        )
        
        # Final classifier combining both branches
        if self.subtyping:
            self.classifier = nn.Linear(size[0] * 2, n_classes)
        else:
            self.classifier = nn.Linear(size[0], n_classes)
        
        print(f"CLAM-MB model initialized:")
        print(f"  Input dim: {input_dim}")
        print(f"  Hidden dims: {size}")
        print(f"  Output classes: {n_classes}")
        print(f"  Subtyping mode: {subtyping}")
        print(f"  Regularization: {'Enabled' if dropout else 'Disabled'}")
        
    def forward(self, h, return_features=False, attention_only=False):
        """
        h: [num_patches, feature_dim] - features for one slide
        """
        # Handle edge cases
        if h.size(0) == 0:
            dummy_output = torch.zeros(1, self.n_classes, device=h.device)
            dummy_attention_a = torch.zeros(1, 1, device=h.device)
            dummy_attention_b = torch.zeros(1, 1, device=h.device)
            dummy_pred = torch.zeros(1, 1, device=h.device, dtype=torch.long)
            return dummy_output, torch.softmax(dummy_output, dim=1), dummy_pred, (dummy_attention_a, dummy_attention_b)
        
        # Feature projection
        h = self.fc(h)  # [num_patches, projected_dim]
        
        # Branch A attention
        A_a = self.attention_net_a(h)  # [num_patches, 1]
        A_a = torch.transpose(A_a, 1, 0)  # [1, num_patches]
        A_a = F.softmax(A_a, dim=1)  # Attention weights for branch A
        
        # Branch B attention
        A_b = self.attention_net_b(h)  # [num_patches, 1]
        A_b = torch.transpose(A_b, 1, 0)  # [1, num_patches]
        A_b = F.softmax(A_b, dim=1)  # Attention weights for branch B
        
        if attention_only:
            return A_a, A_b
        
        # Attention-weighted pooling for each branch
        M_a = torch.mm(A_a, h)  # [1, projected_dim] - representation for branch A
        M_b = torch.mm(A_b, h)  # [1, projected_dim] - representation for branch B
        
        # Branch-specific classification
        logits_a = self.classifier_a(M_a)  # [1, 1] - branch A logits
        logits_b = self.classifier_b(M_b)  # [1, 1] - branch B logits
        
        # Combine branches for final classification
        if self.subtyping:
            # Concatenate both branch representations
            M_combined = torch.cat([M_a, M_b], dim=1)  # [1, projected_dim * 2]
            logits = self.classifier(M_combined)  # [1, n_classes]
        else:
            # Use average of branch representations
            M_avg = (M_a + M_b) / 2
            logits = self.classifier(M_avg)  # [1, n_classes]
        
        Y_prob = F.softmax(logits, dim=1)
        Y_hat = torch.topk(logits, 1, dim=1)[1]
        
        if return_features:
            return logits, Y_prob, Y_hat, (A_a, A_b), h, (M_a, M_b), (logits_a, logits_b)
        else:
            return logits, Y_prob, Y_hat, (A_a, A_b)

def collate_features(batch):
    """
    Custom collate function for variable-length feature sequences
    """
    features_list = []
    labels_list = []
    slide_ids_list = []
    
    for features, label, slide_id in batch:
        features_list.append(features)
        labels_list.append(label)
        slide_ids_list.append(slide_id)
    
    return features_list, torch.stack(labels_list), slide_ids_list

def compute_balanced_metrics(y_true, y_pred, y_probs):
    """
    Compute comprehensive metrics for imbalanced classification
    """
    # Basic metrics
    accuracy = accuracy_score(y_true, y_pred)
    balanced_acc = balanced_accuracy_score(y_true, y_pred)
    
    # Class-wise metrics
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average=None, zero_division=0)
    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(y_true, y_pred, average='macro', zero_division=0)
    
    # AUC metrics
    try:
        auc_roc = roc_auc_score(y_true, y_probs)
        auc_pr = average_precision_score(y_true, y_probs)
    except ValueError:
        # Handle cases where only one class is present
        auc_roc = 0.5
        auc_pr = 0.5
    
    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
    else:
        # Handle cases with only one class
        specificity = 0.0
        sensitivity = 0.0
        tp = fp = tn = fn = 0
    
    return {
        'accuracy': accuracy,
        'balanced_accuracy': balanced_acc,
        'sensitivity': sensitivity,
        'specificity': specificity,
        'precision_benign': precision[0] if len(precision) > 0 else 0,
        'precision_malignant': precision[1] if len(precision) > 1 else 0,
        'recall_benign': recall[0] if len(recall) > 0 else 0,
        'recall_malignant': recall[1] if len(recall) > 1 else 0,
        'f1_benign': f1[0] if len(f1) > 0 else 0,
        'f1_malignant': f1[1] if len(f1) > 1 else 0,
        'f1_macro': f1_macro,
        'auc_roc': auc_roc,
        'auc_pr': auc_pr,
        'true_positives': tp,
        'true_negatives': tn,
        'false_positives': fp,
        'false_negatives': fn
    }

def train_epoch_balanced(model, dataloader, optimizer, criterion, device):
    """
    Train for one epoch with balanced metrics (CLAM-MB version)
    """
    model.train()
    total_loss = 0
    all_labels = []
    all_preds = []
    all_probs = []
    
    for batch_idx, (features_list, labels, slide_ids) in enumerate(tqdm(dataloader, desc="Training")):
        labels = labels.to(device)
        batch_loss = 0
        batch_preds = []
        batch_probs = []
        
        optimizer.zero_grad()
        
        # Process each slide in the batch
        for i, features in enumerate(features_list):
            features = features.to(device)
            
            # Forward pass - CLAM-MB returns attention tuple
            logits, Y_prob, Y_hat, attention_tuple = model(features)
            
            # Calculate loss for this slide
            slide_label = labels[i:i+1]
            slide_loss = criterion(logits, slide_label)
            batch_loss += slide_loss
            
            # Store predictions
            batch_preds.append(Y_hat.item())
            batch_probs.append(Y_prob[0, 1].item())  # Probability of malignant class
        
        # Backward pass
        batch_loss = batch_loss / len(features_list)
        batch_loss.backward()
        
        # Gradient clipping for stability
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        
        total_loss += batch_loss.item()
        all_labels.extend(labels.cpu().numpy())
        all_preds.extend(batch_preds)
        all_probs.extend(batch_probs)
    
    # Calculate comprehensive metrics
    metrics = compute_balanced_metrics(all_labels, all_preds, all_probs)
    metrics['loss'] = total_loss / len(dataloader)
    
    return metrics

def validate_epoch_balanced(model, dataloader, criterion, device):
    """
    Validate for one epoch with balanced metrics (CLAM-MB version)
    """
    model.eval()
    total_loss = 0
    all_labels = []
    all_preds = []
    all_probs = []
    
    with torch.no_grad():
        for batch_idx, (features_list, labels, slide_ids) in enumerate(tqdm(dataloader, desc="Validation")):
            labels = labels.to(device)
            batch_loss = 0
            batch_preds = []
            batch_probs = []
            
            for i, features in enumerate(features_list):
                features = features.to(device)
                
                # Forward pass - CLAM-MB returns attention tuple
                logits, Y_prob, Y_hat, attention_tuple = model(features)
                
                slide_label = labels[i:i+1]
                slide_loss = criterion(logits, slide_label)
                batch_loss += slide_loss
                
                batch_preds.append(Y_hat.item())
                batch_probs.append(Y_prob[0, 1].item())
            
            total_loss += (batch_loss / len(features_list)).item()
            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(batch_preds)
            all_probs.extend(batch_probs)
    
    # Calculate comprehensive metrics
    metrics = compute_balanced_metrics(all_labels, all_preds, all_probs)
    metrics['loss'] = total_loss / len(dataloader)
    metrics['predictions'] = all_preds
    metrics['probabilities'] = all_probs
    metrics['labels'] = all_labels
    
    return metrics

def train_clam_complete(args):
    """
    Complete training function with proper train/val/test splits (CLAM-MB version)
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Training CLAM-MB (Complete Fixed Version) on {device}")
    
    # Load datasets for specific fold - FIXED: Proper train/val/test splits
    if args.fold >= 0:
        train_csv = os.path.join(args.csv_dir, f'fold_{args.fold}', 'train.csv')
        val_csv = os.path.join(args.csv_dir, f'fold_{args.fold}', 'val.csv')
        test_csv = os.path.join(args.csv_dir, f'fold_{args.fold}', 'test.csv')
    else:
        train_csv = os.path.join(args.csv_dir, 'train.csv')
        val_csv = os.path.join(args.csv_dir, 'val.csv')
        test_csv = os.path.join(args.csv_dir, 'test.csv')
    
    print(f"Loading datasets:")
    print(f"  Train: {train_csv}")
    print(f"  Val: {val_csv}")
    print(f"  Test: {test_csv}")
    
    # Verify all files exist
    for file_path, name in [(train_csv, "Train"), (val_csv, "Validation"), (test_csv, "Test")]:
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"{name} file not found: {file_path}")
    
    # Create datasets with imbalance handling
    train_dataset = BreakHisDatasetBalanced(train_csv, args.features_dir)
    val_dataset = BreakHisDatasetBalanced(val_csv, args.features_dir)
    test_dataset = BreakHisDatasetBalanced(test_csv, args.features_dir)
    
    # Display dataset sizes
    print(f"\nDataset sizes:")
    print(f"  Training: {len(train_dataset)} slides")
    print(f"  Validation: {len(val_dataset)} slides")
    print(f"  Test: {len(test_dataset)} slides")
    print(f"  Total: {len(train_dataset) + len(val_dataset) + len(test_dataset)} slides")
    
    # Get class weights for loss function
    class_weights = train_dataset.get_class_weights().to(device)
    print(f"Using class weights for loss: {class_weights}")
    
    # Create balanced sampler for training
    if args.balanced_sampling:
        train_sampler = WeightedRandomSampler(
            weights=train_dataset.get_sample_weights(),
            num_samples=len(train_dataset),
            replacement=True
        )
        shuffle = False
        print("Using balanced sampling for training")
    else:
        train_sampler = None
        shuffle = True
        print("Using standard random sampling")
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset, 
        batch_size=args.batch_size, 
        shuffle=shuffle,
        sampler=train_sampler,
        collate_fn=collate_features,
        num_workers=0
    )
    
    val_loader = DataLoader(
        val_dataset, 
        batch_size=args.batch_size, 
        shuffle=False, 
        collate_fn=collate_features,
        num_workers=0
    )
    
    # Create test loader (for final unbiased evaluation only)
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_features,
        num_workers=0
    )
    
    # Determine input dimension from first batch
    sample_features, _, _ = next(iter(train_loader))
    input_dim = sample_features[0].shape[1]
    print(f"Detected feature dimension: {input_dim}")
    
    # Create CLAM-MB model with detected input dimension
    model = CLAM_MB_Fixed(
        input_dim=input_dim,
        size_arg=args.model_size,
        dropout=True,  # Always use dropout
        k_sample=args.k_sample,
        n_classes=args.n_classes,
        subtyping=args.subtyping
    )
    model = model.to(device)
    
    print(f"Model: CLAM-MB (Multi-Branch Fixed Version)")
    print(f"  Total parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"  Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    
    # Setup optimizer with improved settings
    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()), 
        lr=args.lr, 
        weight_decay=args.weight_decay
    )
    
    # Use weighted focal loss for imbalance handling
    if args.use_focal_loss:
        criterion = WeightedFocalLoss(class_weights=class_weights, alpha=0.25, gamma=2.0)
        print("Using Weighted Focal Loss")
    else:
        criterion = nn.CrossEntropyLoss(weight=class_weights)
        print("Using Weighted Cross Entropy Loss")
    
    # Learning rate scheduler
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=args.lr_step, gamma=args.lr_gamma)
    
    # Training loop
    best_balanced_acc = 0
    train_history = []
    val_history = []
    patience_counter = 0
    
    print(f"\nStarting training for {args.max_epochs} epochs...")
    print(f"Early stopping patience: {args.patience}")
    print(f"Early stopping based on VALIDATION set performance")
    
    for epoch in range(args.max_epochs):
        print(f"\nEpoch {epoch+1}/{args.max_epochs}")
        
        # Train and validate (using proper validation set)
        train_metrics = train_epoch_balanced(model, train_loader, optimizer, criterion, device)
        val_metrics = validate_epoch_balanced(model, val_loader, criterion, device)
        
        # Update learning rate
        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]
        
        # Store history
        train_history.append(train_metrics)
        val_history.append(val_metrics)
        
        # Print comprehensive metrics
        print(f"Train - Loss: {train_metrics['loss']:.4f}, "
              f"Bal_Acc: {train_metrics['balanced_accuracy']:.4f}, "
              f"Sens: {train_metrics['sensitivity']:.4f}, "
              f"Spec: {train_metrics['specificity']:.4f}")
        print(f"Val   - Loss: {val_metrics['loss']:.4f}, "
              f"Bal_Acc: {val_metrics['balanced_accuracy']:.4f}, "
              f"Sens: {val_metrics['sensitivity']:.4f}, "
              f"Spec: {val_metrics['specificity']:.4f}, "
              f"AUC: {val_metrics['auc_roc']:.4f}")
        print(f"LR: {current_lr:.2e}")
        
        # Save best model based on validation balanced accuracy
        if val_metrics['balanced_accuracy'] > best_balanced_acc:
            best_balanced_acc = val_metrics['balanced_accuracy']
            patience_counter = 0
            
            model_save_path = os.path.join(args.results_dir, f'best_model_fold_{args.fold}.pth')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'val_balanced_acc': best_balanced_acc,
                'val_metrics': val_metrics,
                'class_weights': class_weights.cpu(),
                'input_dim': input_dim,
                'args': vars(args)
            }, model_save_path)
            print(f"New best model saved (Val Balanced Acc: {best_balanced_acc:.4f})")
        else:
            patience_counter += 1
            print(f"No improvement for {patience_counter}/{args.patience} epochs")
        
        # Early stopping
        if patience_counter >= args.patience:
            print(f"Early stopping after {epoch+1} epochs")
            break
    
    # Save training history
    history_save_path = os.path.join(args.results_dir, f'training_history_fold_{args.fold}.pkl')
    with open(history_save_path, 'wb') as f:
        pickle.dump({
            'train_history': train_history,
            'val_history': val_history,
            'best_balanced_acc': best_balanced_acc,
            'class_weights': class_weights.cpu().numpy(),
            'input_dim': input_dim,
            'args': vars(args)
        }, f)
    
    # FINAL TEST EVALUATION (unbiased) - use test set only once
    print(f"\n" + "="*50)
    print("FINAL TEST EVALUATION (Unbiased)")
    print("="*50)
    print("Loading best model for final test evaluation...")
    
    # Load the best model - FIXED: Set weights_only=False
    checkpoint = torch.load(model_save_path, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # Evaluate on truly held-out test set (NEVER seen during training)
    print("Evaluating on held-out test set...")
    test_metrics = validate_epoch_balanced(model, test_loader, criterion, device)
    
    print(f"Final Test Results (True Unbiased Performance):")
    print(f"  Test Set Size: {len(test_dataset)} slides")
    print(f"  Balanced Accuracy: {test_metrics['balanced_accuracy']:.4f}")
    print(f"  Sensitivity (Recall): {test_metrics['sensitivity']:.4f}")
    print(f"  Specificity: {test_metrics['specificity']:.4f}")
    print(f"  AUC-ROC: {test_metrics['auc_roc']:.4f}")
    print(f"  AUC-PR: {test_metrics['auc_pr']:.4f}")
    print(f"  F1-Score (Macro): {test_metrics['f1_macro']:.4f}")
    print(f"  Precision (Benign): {test_metrics['precision_benign']:.4f}")
    print(f"  Precision (Malignant): {test_metrics['precision_malignant']:.4f}")
    print(f"  Recall (Benign): {test_metrics['recall_benign']:.4f}")
    print(f"  Recall (Malignant): {test_metrics['recall_malignant']:.4f}")
    
    # Confusion matrix details
    print(f"\nConfusion Matrix Details:")
    print(f"  True Positives: {test_metrics['true_positives']}")
    print(f"  True Negatives: {test_metrics['true_negatives']}")
    print(f"  False Positives: {test_metrics['false_positives']}")
    print(f"  False Negatives: {test_metrics['false_negatives']}")
    
    # Save test results
    test_results_path = os.path.join(args.results_dir, f'test_results_fold_{args.fold}.pkl')
    with open(test_results_path, 'wb') as f:
        pickle.dump({
            'test_metrics': test_metrics,
            'best_val_balanced_acc': best_balanced_acc,
            'model_path': model_save_path,
            'args': vars(args)
        }, f)
    
    print(f"\nTraining completed!")
    print(f"Best validation balanced accuracy: {best_balanced_acc:.4f}")
    print(f"Final test balanced accuracy (unbiased): {test_metrics['balanced_accuracy']:.4f}")
    print(f"Model saved to: {model_save_path}")
    print(f"History saved to: {history_save_path}")
    print(f"Test results saved to: {test_results_path}")
    
    return best_balanced_acc, test_metrics  # Return both validation and test results

def train_all_folds(args, num_folds=5):
    """
    Train all folds and compute cross-validation results
    """
    print("="*60)
    print("CROSS-VALIDATION TRAINING - ALL FOLDS (CLAM-MB)")
    print("="*60)
    
    fold_results = {}
    fold_metrics = {}
    
    for fold in range(num_folds):
        print(f"\n" + "="*50)
        print(f"TRAINING FOLD {fold}")
        print("="*50)
        
        # Update args for current fold
        args.fold = fold
        
        try:
            # Train this fold
            best_val_score, test_metrics = train_clam_complete(args)
            
            # Store results
            fold_results[fold] = {
                'best_val_balanced_acc': best_val_score,
                'test_metrics': test_metrics
            }
            
            # Extract key metrics for aggregation
            fold_metrics[fold] = {
                'val_balanced_acc': best_val_score,
                'test_balanced_acc': test_metrics['balanced_accuracy'],
                'test_sensitivity': test_metrics['sensitivity'],
                'test_specificity': test_metrics['specificity'],
                'test_auc_roc': test_metrics['auc_roc'],
                'test_auc_pr': test_metrics['auc_pr'],
                'test_f1_macro': test_metrics['f1_macro'],
                'test_precision_benign': test_metrics['precision_benign'],
                'test_precision_malignant': test_metrics['precision_malignant'],
                'test_recall_benign': test_metrics['recall_benign'],
                'test_recall_malignant': test_metrics['recall_malignant']
            }
            
            print(f"Fold {fold} completed successfully!")
            print(f"  Val Balanced Acc: {best_val_score:.4f}")
            print(f"  Test Balanced Acc: {test_metrics['balanced_accuracy']:.4f}")
            
        except Exception as e:
            print(f"Error in fold {fold}: {e}")
            print("Continuing with next fold...")
            continue
    
    # Compute aggregate statistics
    if len(fold_metrics) > 0:
        aggregate_stats = compute_fold_statistics(fold_metrics)
        
        # Save combined results
        combined_results_path = os.path.join(args.results_dir, 'cross_validation_results.pkl')
        with open(combined_results_path, 'wb') as f:
            pickle.dump({
                'fold_results': fold_results,
                'fold_metrics': fold_metrics,
                'aggregate_stats': aggregate_stats,
                'num_folds': len(fold_metrics),
                'args': vars(args)
            }, f)
        
        # Display final cross-validation results
        display_cross_validation_results(aggregate_stats, len(fold_metrics))
        
        # Save summary report
        save_cv_summary_report(aggregate_stats, fold_metrics, args.results_dir)
        
        print(f"\nCross-validation results saved to: {combined_results_path}")
        return aggregate_stats
    else:
        print("No folds completed successfully!")
        return None

def compute_fold_statistics(fold_metrics):
    """
    Compute mean and standard deviation across folds
    """
    import numpy as np
    
    # Get all metric names
    metric_names = list(fold_metrics[list(fold_metrics.keys())[0]].keys())
    
    stats = {}
    for metric in metric_names:
        values = [fold_metrics[fold][metric] for fold in fold_metrics.keys()]
        stats[metric] = {
            'mean': np.mean(values),
            'std': np.std(values),
            'min': np.min(values),
            'max': np.max(values),
            'values': values
        }
    
    return stats

def display_cross_validation_results(aggregate_stats, num_folds):
    """
    Display formatted cross-validation results
    """
    print(f"\n" + "="*70)
    print(f"CROSS-VALIDATION RESULTS SUMMARY (CLAM-MB, {num_folds} FOLDS)")
    print("="*70)
    
    # Key metrics to display
    key_metrics = [
        ('test_balanced_acc', 'Test Balanced Accuracy'),
        ('test_sensitivity', 'Test Sensitivity'),
        ('test_specificity', 'Test Specificity'),
        ('test_auc_roc', 'Test AUC-ROC'),
        ('test_auc_pr', 'Test AUC-PR'),
        ('test_f1_macro', 'Test F1-Score (Macro)'),
        ('test_precision_malignant', 'Test Precision (Malignant)'),
        ('test_recall_malignant', 'Test Recall (Malignant)')
    ]
    
    print(f"{'Metric':<30} {'Mean':<8} {'±Std':<8} {'Min':<8} {'Max':<8}")
    print("-" * 70)
    
    for metric_key, metric_name in key_metrics:
        if metric_key in aggregate_stats:
            stats = aggregate_stats[metric_key]
            print(f"{metric_name:<30} "
                  f"{stats['mean']:.4f}   "
                  f"±{stats['std']:.4f}   "
                  f"{stats['min']:.4f}   "
                  f"{stats['max']:.4f}")
    
    print("="*70)
    
    # Print individual fold results
    print(f"\nINDIVIDUAL FOLD RESULTS:")
    print(f"{'Fold':<6} {'Val Bal Acc':<12} {'Test Bal Acc':<13} {'Test Sens':<10} {'Test Spec':<10} {'Test AUC':<10}")
    print("-" * 70)
    
    for fold in range(num_folds):
        if 'val_balanced_acc' in aggregate_stats:
            val_acc = aggregate_stats['val_balanced_acc']['values'][fold] if fold < len(aggregate_stats['val_balanced_acc']['values']) else 0
            test_acc = aggregate_stats['test_balanced_acc']['values'][fold] if fold < len(aggregate_stats['test_balanced_acc']['values']) else 0
            test_sens = aggregate_stats['test_sensitivity']['values'][fold] if fold < len(aggregate_stats['test_sensitivity']['values']) else 0
            test_spec = aggregate_stats['test_specificity']['values'][fold] if fold < len(aggregate_stats['test_specificity']['values']) else 0
            test_auc = aggregate_stats['test_auc_roc']['values'][fold] if fold < len(aggregate_stats['test_auc_roc']['values']) else 0
            
            print(f"{fold:<6} {val_acc:<12.4f} {test_acc:<13.4f} {test_sens:<10.4f} {test_spec:<10.4f} {test_auc:<10.4f}")
    
    print("="*70)

def save_cv_summary_report(aggregate_stats, fold_metrics, results_dir):
    """
    Save a comprehensive text report of cross-validation results
    """
    report_path = os.path.join(results_dir, 'cross_validation_summary.txt')
    
    with open(report_path, 'w') as f:
        f.write("CLAM-MB Cross-Validation Results Summary\n")
        f.write("="*50 + "\n\n")
        
        f.write(f"Number of folds: {len(fold_metrics)}\n\n")
        
        # Overall performance
        f.write("OVERALL PERFORMANCE (Mean ± Std):\n")
        f.write("-" * 40 + "\n")
        
        key_metrics = [
            ('test_balanced_acc', 'Balanced Accuracy'),
            ('test_sensitivity', 'Sensitivity'),
            ('test_specificity', 'Specificity'),
            ('test_auc_roc', 'AUC-ROC'),
            ('test_f1_macro', 'F1-Score'),
            ('test_precision_malignant', 'Precision (Malignant)'),
            ('test_recall_malignant', 'Recall (Malignant)')
        ]
        
        for metric_key, metric_name in key_metrics:
            if metric_key in aggregate_stats:
                stats = aggregate_stats[metric_key]
                f.write(f"{metric_name:<25}: {stats['mean']:.4f} ± {stats['std']:.4f}\n")
        
        f.write("\n" + "=" * 50 + "\n")
        f.write("DETAILED FOLD RESULTS:\n")
        f.write("=" * 50 + "\n\n")
        
        for fold in range(len(fold_metrics)):
            f.write(f"FOLD {fold}:\n")
            if fold in fold_metrics:
                metrics = fold_metrics[fold]
                for key, value in metrics.items():
                    f.write(f"  {key}: {value:.4f}\n")
            f.write("\n")
    
    print(f"Detailed summary report saved to: {report_path}")

def plot_training_history(history_path, save_path=None):
    """
    Plot training history for CLAM-MB
    """
    with open(history_path, 'rb') as f:
        data = pickle.load(f)
    
    train_history = data['train_history']
    val_history = data['val_history']
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    
    epochs = range(1, len(train_history) + 1)
    
    # Loss
    axes[0, 0].plot(epochs, [h['loss'] for h in train_history], label='Train')
    axes[0, 0].plot(epochs, [h['loss'] for h in val_history], label='Val')
    axes[0, 0].set_title('Loss (CLAM-MB)')
    axes[0, 0].legend()
    
    # Balanced Accuracy
    axes[0, 1].plot(epochs, [h['balanced_accuracy'] for h in train_history], label='Train')
    axes[0, 1].plot(epochs, [h['balanced_accuracy'] for h in val_history], label='Val')
    axes[0, 1].set_title('Balanced Accuracy (CLAM-MB)')
    axes[0, 1].legend()
    
    # Sensitivity
    axes[1, 0].plot(epochs, [h['sensitivity'] for h in train_history], label='Train')
    axes[1, 0].plot(epochs, [h['sensitivity'] for h in val_history], label='Val')
    axes[1, 0].set_title('Sensitivity (CLAM-MB)')
    axes[1, 0].legend()
    
    # Specificity
    axes[1, 1].plot(epochs, [h['specificity'] for h in train_history], label='Train')
    axes[1, 1].plot(epochs, [h['specificity'] for h in val_history], label='Val')
    axes[1, 1].set_title('Specificity (CLAM-MB)')
    axes[1, 1].legend()
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
    plt.show()

def plot_cross_validation_results(results_path, save_path=None):
    """
    Plot cross-validation results across folds for CLAM-MB
    """
    with open(results_path, 'rb') as f:
        data = pickle.load(f)
    
    aggregate_stats = data['aggregate_stats']
    fold_metrics = data['fold_metrics']
    
    # Create subplots
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('CLAM-MB Cross-Validation Results', fontsize=16)
    
    # Key metrics to plot
    metrics_to_plot = [
        ('test_balanced_acc', 'Test Balanced Accuracy'),
        ('test_sensitivity', 'Test Sensitivity'),
        ('test_specificity', 'Test Specificity'),
        ('test_auc_roc', 'Test AUC-ROC')
    ]
    
    for idx, (metric_key, metric_name) in enumerate(metrics_to_plot):
        ax = axes[idx // 2, idx % 2]
        
        if metric_key in aggregate_stats:
            values = aggregate_stats[metric_key]['values']
            mean_val = aggregate_stats[metric_key]['mean']
            std_val = aggregate_stats[metric_key]['std']
            
            # Bar plot for each fold
            folds = list(range(len(values)))
            bars = ax.bar(folds, values, alpha=0.7, color='lightcoral', edgecolor='darkred')
            
            # Add mean line
            ax.axhline(y=mean_val, color='blue', linestyle='--', linewidth=2, 
                      label=f'Mean: {mean_val:.4f}±{std_val:.4f}')
            
            # Add error band
            ax.fill_between([-0.5, len(values)-0.5], 
                          [mean_val - std_val, mean_val - std_val],
                          [mean_val + std_val, mean_val + std_val],
                          alpha=0.2, color='blue')
            
            # Customize plot
            ax.set_xlabel('Fold')
            ax.set_ylabel(metric_name)
            ax.set_title(f'{metric_name} Across Folds')
            ax.set_xticks(folds)
            ax.legend()
            ax.grid(True, alpha=0.3)
            
            # Add value labels on bars
            for bar, value in zip(bars, values):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                       f'{value:.3f}', ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()

def main():
    parser = argparse.ArgumentParser(description='Complete CLAM-MB Training with Proper Train/Val/Test Splits')
    
    # Dataset arguments
    parser.add_argument('--csv_dir', type=str, required=True,
                       help='Directory containing fold CSV files (each fold should have train.csv, val.csv, test.csv)')
    parser.add_argument('--features_dir', type=str, required=True,
                       help='Directory containing feature H5 files')
    parser.add_argument('--results_dir', type=str, default='./clam_mb_results_complete',
                       help='Directory to save results')
    
    # Model arguments
    parser.add_argument('--model_size', type=str, choices=['small', 'big'], default='small')
    parser.add_argument('--drop_out', action='store_true', default=True)
    parser.add_argument('--k_sample', type=int, default=8)
    parser.add_argument('--n_classes', type=int, default=2)
    parser.add_argument('--subtyping', action='store_true', default=True,
                       help='Use subtyping mode (concatenate branch features)')
    
    # Imbalance handling arguments
    parser.add_argument('--balanced_sampling', action='store_true', default=True,
                       help='Use balanced sampling during training')
    parser.add_argument('--use_focal_loss', action='store_true', default=True,
                       help='Use focal loss instead of weighted cross entropy')
    
    # Training arguments
    parser.add_argument('--fold', type=int, default=0,
                       help='Fold number to train (0-4), or -1 for simple split, or -2 for all folds')
    parser.add_argument('--batch_size', type=int, default=1,
                       help='Batch size (recommended: 1 for CLAM)')
    parser.add_argument('--max_epochs', type=int, default=100)
    parser.add_argument('--lr', type=float, default=1e-5)  # Reduced default
    parser.add_argument('--weight_decay', type=float, default=1e-4)  # Increased default
    parser.add_argument('--lr_step', type=int, default=30)
    parser.add_argument('--lr_gamma', type=float, default=0.5)
    parser.add_argument('--patience', type=int, default=15)
    
    # Cross-validation arguments
    parser.add_argument('--num_folds', type=int, default=5,
                       help='Number of folds for cross-validation')
    parser.add_argument('--all_folds', action='store_true',
                       help='Train all folds for cross-validation')
    
    # Utility arguments
    parser.add_argument('--plot_history', action='store_true',
                       help='Plot training history after completion')
    parser.add_argument('--plot_cv_results', action='store_true',
                       help='Plot cross-validation results')
    
    args = parser.parse_args()
    
    # Create results directory
    os.makedirs(args.results_dir, exist_ok=True)
    
    # Suppress specific warnings
    warnings.filterwarnings("ignore", message="Unexpected feature dimension")
    
    # Check if training all folds or single fold
    if args.all_folds or args.fold == -2:
        # Train all folds for cross-validation
        print("="*60)
        print("CLAM-MB Cross-Validation Training (All Folds)")
        print("="*60)
        print(f"Configuration:")
        print(f"  Model: CLAM Multi-Branch")
        print(f"  Number of folds: {args.num_folds}")
        print(f"  Model size: {args.model_size}")
        print(f"  Subtyping mode: {args.subtyping}")
        print(f"  Learning rate: {args.lr}")
        print(f"  Weight decay: {args.weight_decay}")
        print(f"  Balanced sampling: {args.balanced_sampling}")
        print(f"  Focal loss: {args.use_focal_loss}")
        print("="*60)
        
        aggregate_results = train_all_folds(args, args.num_folds)
        
        # Plot cross-validation results if requested
        if args.plot_cv_results and aggregate_results:
            cv_results_path = os.path.join(args.results_dir, 'cross_validation_results.pkl')
            if os.path.exists(cv_results_path):
                plot_save_path = os.path.join(args.results_dir, 'cross_validation_plot.png')
                plot_cross_validation_results(cv_results_path, plot_save_path)
                print(f"Cross-validation plot saved to: {plot_save_path}")
        
        return aggregate_results
    
    else:
        # Train single fold
        print("="*60)
        print("CLAM-MB Training with Proper Train/Val/Test Splits")
        print("="*60)
        print(f"Configuration:")
        print(f"  Model: CLAM Multi-Branch")
        print(f"  Fold: {args.fold}")
        print(f"  Model size: {args.model_size}")
        print(f"  Subtyping mode: {args.subtyping}")
        print(f"  Learning rate: {args.lr}")
        print(f"  Weight decay: {args.weight_decay}")
        print(f"  Balanced sampling: {args.balanced_sampling}")
        print(f"  Focal loss: {args.use_focal_loss}")
        print("="*60)
        
        best_score, final_metrics = train_clam_complete(args)
        
        print(f"\n" + "="*60)
        print("FINAL RESULTS SUMMARY (CLAM-MB)")
        print("="*60)
        print(f"Best Validation Balanced Accuracy: {best_score:.4f}")
        if final_metrics:
            print(f"Final Test Sensitivity: {final_metrics.get('sensitivity', 0):.4f}")
            print(f"Final Test Specificity: {final_metrics.get('specificity', 0):.4f}")
            print(f"Final Test AUC-ROC: {final_metrics.get('auc_roc', 0):.4f}")
            print(f"Final Test F1-Score: {final_metrics.get('f1_macro', 0):.4f}")
        
        # Plot training history if requested
        if args.plot_history:
            history_path = os.path.join(args.results_dir, f'training_history_fold_{args.fold}.pkl')
            if os.path.exists(history_path):
                plot_save_path = os.path.join(args.results_dir, f'training_plot_fold_{args.fold}.png')
                plot_training_history(history_path, plot_save_path)
                print(f"Training plot saved to: {plot_save_path}")
        
        print("="*60)
        return best_score

if __name__ == "__main__":
    # Example usage:
    # Train single fold: python train_clam_mb.py --csv_dir ./data --features_dir ./features --fold 0
    # Train all folds: python train_clam_mb.py --csv_dir ./data --features_dir ./features --all_folds --plot_cv_results
    # 
    # Expected directory structure:
    # data/
    #   fold_0/
    #     train.csv
    #     val.csv  
    #     test.csv
    #   fold_1/
    #     train.csv
    #     val.csv
    #     test.csv
    #   ...
    main()