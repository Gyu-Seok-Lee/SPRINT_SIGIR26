import os
import argparse
from pathlib import Path
from copy import deepcopy
from time import time

import pandas as pd
import torch
from torch.utils.data import DataLoader
from torch.optim import Adam
from torch.nn import BCEWithLogitsLoss, CrossEntropyLoss

from utils import (
    set_random_seed, load_pickle, get_model_size_mb, 
    HMS_time_format, get_gpu_memory, print_cpu_gpu, 
    print_command_with_args
)
from data_loader import SessionDataset
from eval_utils import evaluate
from load_method import load_method


# ==================== Setup Functions ====================

def setup_device(cuda_id=None):
    """Configure CUDA device"""
    if cuda_id is not None:
        os.environ['CUDA_VISIBLE_DEVICES'] = str(cuda_id)
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        print(f"Using GPU {cuda_id} (visible as cuda:0)")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print(f"Device: {device}")
    return device


def load_data(args):
    """Load train/valid/test datasets and popular items"""
    data_path = os.path.join(args.data_folder, args.data)
    
    df_train = load_pickle(os.path.join(data_path, "df_train.pkl"))
    df_valid = load_pickle(os.path.join(data_path, "df_valid.pkl"))
    df_test = load_pickle(os.path.join(data_path, "df_test.pkl"))
    
    # Get popular items for evaluation
    pop_items = (
        df_train["item_id"]
        .value_counts()
        .head(max(args.eval_K_list))
        .index
        .tolist()
    )
    
    return df_train, df_valid, df_test, pop_items


def load_session_metadata(args):
    """Load session difficulty metadata if available"""
    data_path = os.path.join(args.data_folder, args.data)
    intent_path = args.intent_path or data_path
    
    try:
        session_df_path = os.path.join(intent_path, "session_df.pkl")
        session_df = load_pickle(session_df_path)
        
        # Reindex to match training sessions
        num_train_session = session_df.index.max() + 1
        session_df = session_df.reindex(range(num_train_session), fill_value=[])
        
        # Filter valid hard samples
        session_df["hard_samples"] = session_df["hard_samples"].apply(
            lambda x: [i for i in x if isinstance(i, int)]
        )        
        return session_df
        
    except Exception as e:
        print(f"[Warning] Could not load session metadata: {e}")
        return None


def create_dataloaders(df_train, df_valid, df_test, session_df, device, args):
    """Create train/valid/test data loaders"""
    train_dataset = SessionDataset(
        df_train, device, args, "Train", session_df=session_df
    )
    valid_dataset = SessionDataset(
        df_valid, device, args, "Valid"
    )
    test_dataset = SessionDataset(
        df_test, device, args, "Test"
    )
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=args.batch_size, 
        shuffle=True, 
        num_workers=1, 
        pin_memory=True
    )
    valid_loader = DataLoader(
        valid_dataset, 
        batch_size=args.batch_size, 
        shuffle=False, 
        num_workers=1, 
        pin_memory=True
    )
    test_loader = DataLoader(
        test_dataset, 
        batch_size=args.batch_size, 
        shuffle=False, 
        num_workers=1, 
        pin_memory=True
    )
    
    return train_loader, valid_loader, test_loader


# ==================== Training Functions ====================

def train_epoch(model, train_loader, optimizer, criterion, losses, device, args):
    """Train for one epoch"""
    model.train()
    train_loader.dataset.mode = "Train"
    
    epoch_losses = deepcopy(losses)
    
    for batch in train_loader:
        batch = {key: value.to(device) for key, value in batch.items()}
        
        # Forward pass
        batch_losses = model.loss(criterion, **batch)
        total_loss = batch_losses['total_loss']
        
        # Backward pass
        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()
        
        # Accumulate losses
        for k, v in batch_losses.items():
            epoch_losses[k] += v.item()
    
    # Average losses
    for k in epoch_losses:
        epoch_losses[k] = round(epoch_losses[k] / len(train_loader), 4)
    
    return epoch_losses


def validate(model, train_loader, valid_loader, device, args, criterion):
    """Run validation and return metrics"""
    # Evaluate on training set
    print("\n\t[Train Evaluation]")
    train_loader.dataset.mode = "Valid"
    evaluate(model, train_loader, device, args, criterion, training=True)
    
    # Evaluate on validation set
    print("\n\t[Validation]")
    valid_result = evaluate(model, valid_loader, device, args, criterion)
    
    train_loader.dataset.mode = "Train"
    
    return valid_result


def update_intents(model, train_loader, epoch, args):
    """Update intent assignments if applicable"""
    if not getattr(args, "use_new_intents", False):
        return
    
    if not hasattr(model, "get_new_intents"):
        return
    
    # Update intents every 5 epochs starting from epoch 6
    if epoch >= 6 and (epoch - 6) % 5 == 0:
        model.get_new_intents(train_loader)
        train_loader.dataset.mode = "Train"


def train_model(model, train_loader, valid_loader, optimizer, criterion, losses, device, args):
    """Main training loop"""
    patience = 0
    best_score = float("-inf")
    best_metric = "H@20"
    best_param = None
    total_training_time = 0
    
    for epoch in range(1, args.max_epoch + 1):
        print(f"\n[Epoch {epoch}/{args.max_epoch}]")
        
        if hasattr(model, "epoch"):
            model.epoch = epoch
        
        # Negative sampling
        if epoch == 1 or (epoch - 1) % args.neg_cycle == 0:
            print("[Negative Sampling]")
            train_loader.dataset.neg_sampling()
        
        # Train epoch
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        
        epoch_start = time()
        epoch_losses = train_epoch(model, train_loader, optimizer, criterion, losses, device, args)
        
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        
        epoch_elapsed = time() - epoch_start
        total_training_time += epoch_elapsed
        
        # Report
        print(f"Elapsed: {HMS_time_format(epoch_elapsed)}, LR: {optimizer.param_groups[0]['lr']:.6f}")
        print(f"Losses: {epoch_losses}")
        
        # Validation
        if epoch == 1 or epoch % args.valid_cycle == 0:
            valid_result = validate(model, train_loader, valid_loader, device, args, criterion)
            
            target_score = valid_result[best_metric]
            
            if best_score < target_score:
                patience = 0
                best_score = target_score
                best_param = deepcopy({k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
                print(f"\t[New best {best_metric}: {best_score:.4f}]")
            else:
                if epoch >= args.warming:
                    patience += args.valid_cycle
                    print(f"\t[Patience: {patience}/{args.early_stop}]")
                    
                    if patience >= args.early_stop:
                        print("\t[Early Stopping]")
                        break
        
        # Update intents
        update_intents(model, train_loader, epoch, args)
        
        # Memory check
        get_gpu_memory()
        
        # Fast check for debugging
        if args.fast_check and epoch >= 5:
            break
    
    # Report training time
    print(f"\nTotal training time: {HMS_time_format(total_training_time)}")
    print(f"Average epoch time: {HMS_time_format(total_training_time / epoch)}")
    
    return best_param


def test_model(model, test_loader, best_param, device, args, criterion):
    """Evaluate model on test set"""
    model.load_state_dict(best_param)
    model = model.to(device)
    
    print("\n\t[Test Evaluation]")
    test_result = evaluate(model, test_loader, device, args, criterion)
    
    return test_result


# ==================== Save Functions ====================

def save_results(test_result, args):
    """Save test results to CSV"""
    if args.result_folder is None:
        return
    
    result_folder = Path(args.result_folder)
    result_folder.mkdir(parents=True, exist_ok=True)
    
    test_result_df = pd.DataFrame.from_dict(
        test_result, 
        orient='index', 
        columns=[f'rs_{args.random_seed}']
    )
    
    test_result_df.to_csv(result_folder / f'rs_{args.random_seed}.csv')
    print(f"Results saved to {result_folder}")


def save_checkpoint(best_param, args):
    """Save model checkpoint"""
    if args.ckpt_folder is None:
        return
    
    ckpt_folder = Path(args.ckpt_folder)
    ckpt_folder.mkdir(parents=True, exist_ok=True)
    
    checkpoint = {'best_param': best_param}
    torch.save(checkpoint, ckpt_folder / f'rs_{args.random_seed}.pth')
    print(f"Checkpoint saved to {ckpt_folder}")


# ==================== Main Function ====================

def main(args):
    """Main training and evaluation pipeline"""
    # Setup
    set_random_seed(args.random_seed)
    print(f"Random seed: {args.random_seed}")
    
    device = setup_device(args.cuda)
    
    # Load data
    df_train, df_valid, df_test, pop_items = load_data(args)
    session_df = load_session_metadata(args)
    
    # Create dataloaders
    train_loader, valid_loader, test_loader = create_dataloaders(
        df_train, df_valid, df_test, session_df, device, args
    )
    
    # Load model
    print(f"Dataset: {args.data}")
    print(f"Backbone: {args.backbone}, Method: {args.method}")
    
    model, losses, metadata = load_method(
        len(train_loader.dataset.all_items), 
        pop_items, 
        train_loader, 
        device, 
        args
    )
    
    # Loss function
    if args.backbone == "BERT4Rec":
        criterion = CrossEntropyLoss(ignore_index=-100)
    else:
        criterion = BCEWithLogitsLoss()
    
    # Optimizer
    optimizer = Adam(model.parameters(), lr=args.lr, weight_decay=args.reg)
    
    # Report model info
    model_size = get_model_size_mb(model)
    print(f"\n[Model]\n{model}")
    print(f"Model size: {model_size:.2f} MB")
    print(f"Loss: {criterion}")
    
    # Training
    best_param = train_model(
        model, train_loader, valid_loader, 
        optimizer, criterion, losses, device, args
    )
    
    # Testing
    test_result = test_model(model, test_loader, best_param, device, args, criterion)
    
    # Save
    save_results(test_result, args)
    save_checkpoint(best_param, args)


# ==================== Argument Parser ====================

def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description="Session-Based Recommendation Training")
    
    # Get current working directory for default paths
    cwd = os.getcwd()
    
    # Paths
    parser.add_argument('--data_folder', type=str, default=os.path.join(cwd, 'dataset'))
    parser.add_argument('--intent_path', type=str, default=None)
    parser.add_argument('--result_folder', '--rf', type=str, default=None)
    parser.add_argument('--ckpt_folder', '--cf', type=str, default=None)
    
    # Data
    parser.add_argument('--data', '--d', type=str, default='beauty')
    parser.add_argument('--random_seed', '--rs', type=int, default=0)
    parser.add_argument('--window_size', '--ws', type=int, default=20)
    parser.add_argument('--batch_size', '--bs', type=int, default=256)
    parser.add_argument('--neg_size', '--ns', type=int, default=2)
    
    # Model architecture
    parser.add_argument('--item_dims', type=int, default=64)
    parser.add_argument('--hidden_dims', '--dims', type=int, default=64)
    parser.add_argument('--last_dims', type=int, default=64)
    parser.add_argument('--dropout_rate', '--dr', type=float, default=0.2)
    parser.add_argument('--num_layers', type=int, default=2)
    parser.add_argument('--num_heads', type=int, default=2)
    
    # Training
    parser.add_argument('--max_epoch', type=int, default=100)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--reg', type=float, default=1e-3)
    parser.add_argument('--warming', type=int, default=30)
    parser.add_argument('--neg_cycle', type=int, default=5)
    parser.add_argument('--valid_cycle', type=int, default=5)
    parser.add_argument('--early_stop', type=int, default=15)
    parser.add_argument('--eval_K_list', type=list, default=[5, 10, 20])
    parser.add_argument('--fast_check', '--fc', action="store_true")
    
    # Method
    parser.add_argument('--backbone', '--b', type=str, default='SASRec')
    parser.add_argument('--method', '--m', type=str, default='backbone')
    
    # GPU
    parser.add_argument('--cuda', type=int, default=None)
    
    # Semantic embeddings
    parser.add_argument('--use_semantic_embs', '--use_sem', action=argparse.BooleanOptionalAction)
    
    # SPRINT specific
    parser.add_argument('--ortho_lambda', type=float, default=1e-1)
    parser.add_argument('--intent_lambda', type=float, default=1e-2)
    parser.add_argument('--num_k', type=int, default=10)
    parser.add_argument('--alpha', type=float, default=1.5)
    parser.add_argument('--tau', type=float, default=40.0)
    parser.add_argument('--use_fine_intents', '--use_fine', action=argparse.BooleanOptionalAction)
    parser.add_argument('--use_new_intents', '--use_ni', action=argparse.BooleanOptionalAction)
    parser.add_argument('--use_pseudo_intents', '--use_pi', action=argparse.BooleanOptionalAction)
    
    # Ablation study (top x%)
    parser.add_argument('--rank_q', type=int, default=-1)
    
    return parser.parse_args()


def configure_args(args):
    """Configure arguments based on dataset and method"""
    
    # Adjust dimensions for semantic embeddings
    if args.use_semantic_embs:
        args.item_dims //= 2
        args.hidden_dims //= 2

    # Dataset-specific window size
    window_sizes = {
        "beauty": 20,
        "book": 15,
        "yelp": 8
    }
    args.window_size = window_sizes.get(args.data, args.window_size)
    
    return args


# ==================== Entry Point ====================

if __name__ == "__main__":
    args = parse_args()
    args = configure_args(args)
    
    print_cpu_gpu()
    print_command_with_args(args, call_running_start=True)
    
    main(args)
    
    print_command_with_args(args, call_running_start=False)
    print_cpu_gpu()