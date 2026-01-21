from time import time
import numpy as np
import torch
from utils import HMS_time_format


# ==================== Prediction Functions ====================

def get_predictions(model, batch, use_cand, args, device):
    """Get model predictions and scores"""
    if use_cand and args.method == "SPRINT":
        logits = model.predict(use_cand=True, **batch)
    else:
        logits = model.predict(**batch)
    
    scores = torch.sigmoid(logits)
    return logits, scores


def compute_pos_loss(logits, batch, criterion, use_cand, device, args):
    """Compute positive item loss"""
    if criterion is None:
        return 0.0
    
    B = batch['seq'].shape[0]
    
    if args.backbone == "BERT4Rec":
        pos_loss = criterion(logits, batch['target_item'])
    else:
        if use_cand:
            pos_logits = logits[:, 0]
        else:
            pos_logits = logits[torch.arange(B).to(device), batch['target_item']]
        
        pos_loss = criterion(pos_logits, torch.ones_like(pos_logits))
    
    return pos_loss.item()


# ==================== Ranking Functions ====================

def compute_rankings_with_candidates(scores):
    """Compute rankings when using candidate items"""
    sorted_indices = torch.argsort(scores, descending=True, dim=1)
    pos_rank = (sorted_indices == 0).nonzero()[:, 1] + 1
    return pos_rank


def compute_rankings_full(scores, batch, device):
    """Compute rankings over all items (masking seen items)"""
    B, L = batch['seq'].shape
    
    # Create mask for seen items
    row = torch.arange(B).repeat_interleave(L)
    col = batch['seq'].view(-1)
    
    # Mask seen items and padding
    scores = scores.clone()
    scores[row, col] = -np.inf
    scores[:, 0] = -np.inf
    
    # Compute rankings
    sorted_indices = torch.argsort(scores, descending=True, dim=1)
    pos_rank = (sorted_indices == batch['target_item'].view(-1, 1)).nonzero()[:, 1] + 1
    
    return pos_rank


# ==================== Precision Calculation ====================

def compute_precision_metrics(model, dataloader, device):
    """Compute precision for intent prediction (Q_LLM)"""
    total_Q_logits = []
    total_Q = []
    
    for batch in dataloader:
        batch = {key: value.to(device) for key, value in batch.items()}
        
        Q_logits = model.get_Q_logits(batch['seq'])
        Q = model.origin_SF_map.coalesce().to_dense()[batch['idx'].cpu()].to(device)
        
        # Only include samples with at least one intent
        valid_mask = Q.sum(1) > 0
        if valid_mask.any():
            total_Q_logits.append(Q_logits[valid_mask])
            total_Q.append(Q[valid_mask])
    
    if not total_Q_logits:
        return {}
    
    total_Q_logits = torch.cat(total_Q_logits, dim=0)
    total_Q = torch.cat(total_Q, dim=0)
    
    # Compute precision at K
    precision_list = [1, 3, 5, 10, 20]
    k_max = max(precision_list)
    
    topk_idx = total_Q_logits.topk(k_max, dim=-1).indices
    label_count = total_Q.sum(dim=1).float()
    
    precision_results = {}
    for K in precision_list:
        preds = topk_idx[:, :K]
        hits = total_Q.gather(1, preds).sum(dim=1).float()
        denom = torch.min(label_count, torch.tensor(K, device=device)) + 1e-8
        precision_per_sample = hits / denom
        precision_results[f"P@{K}"] = round(precision_per_sample.mean().item(), 4)
    
    return precision_results


# ==================== Metric Calculation ====================

def compute_ranking_metrics(pos_ranks, eval_K_list):
    """Compute Hit@K, MRR@K, and NDCG@K metrics"""
    metrics = {}
    
    # Precompute base tables
    mrr_base = 1.0 / pos_ranks
    ndcg_base = (1.0 / np.log2(pos_ranks + 1)) / (1.0 / np.log2(2))
    
    for K in eval_K_list:
        hit_table = pos_ranks <= K
        mrr_table = mrr_base * hit_table
        ndcg_table = ndcg_base * hit_table
        
        metrics[f"H@{K}"] = float(round(hit_table.mean(), 4))
        metrics[f"M@{K}"] = float(round(mrr_table.mean(), 4))
        metrics[f"N@{K}"] = float(round(ndcg_table.mean(), 4))
    
    return metrics


# ==================== Main Evaluation Function ====================

def evaluate(model, dataloader, device, args, criterion=None, use_cand=None, training=False):
    """
    Evaluate model on given dataloader.
    
    Args:
        model: Model to evaluate
        dataloader: DataLoader for evaluation
        device: Device to run evaluation on
        args: Configuration arguments
        criterion: Loss function (optional)
        use_cand: Whether to use candidate items
        training: Whether this is called during training (affects precision computation)
        
    Returns:
        eval_result: Dictionary of evaluation metrics
    """
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    
    start_time = time()
    
    # Initialize results
    eval_result = {'pos_loss': 0.0}
    total_pos_rank = []
    
    # Set model to evaluation mode
    model.eval()
    
    with torch.no_grad():
        for batch in dataloader:
            batch = {key: value.to(device) for key, value in batch.items()}
            
            # Get predictions
            logits, scores = get_predictions(model, batch, use_cand, args, device)
            
            # Compute loss
            pos_loss = compute_pos_loss(logits, batch, criterion, use_cand, device, args)
            eval_result['pos_loss'] += pos_loss
            
            # Compute rankings
            if use_cand:
                pos_rank = compute_rankings_with_candidates(scores)
            else:
                pos_rank = compute_rankings_full(scores, batch, device)
            
            total_pos_rank.append(pos_rank.detach().cpu().numpy())
    
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    
    elapsed_time = time() - start_time
    
    # Aggregate results
    total_pos_rank = np.concatenate(total_pos_rank)
    eval_result['pos_loss'] = round(eval_result['pos_loss'] / len(dataloader), 4)
    
    # Compute ranking metrics
    ranking_metrics = compute_ranking_metrics(total_pos_rank, args.eval_K_list)
    eval_result.update(ranking_metrics)
    
    # Compute precision metrics for intent prediction (if applicable)
    if args.method == "SPRINT" and training:
        precision_metrics = compute_precision_metrics(model, dataloader, device)
        eval_result.update(precision_metrics)
    
    # Report
    print(f"\tEvaluation time: {HMS_time_format(elapsed_time)}")
    print(f"\t{eval_result}")
    
    return eval_result