import os
import re
from pathlib import Path
import pandas as pd
import torch
import torch.nn.functional as F

from utils import load_pickle, save_pickle

from model.SASRec import SASRec
from model.BERT4Rec import BERT4Rec
from model.SPRINT import SPRINT

# ==================== Helper Functions ====================

def _score_and_mtime(path: Path):
    """Extract score and modification time from path"""
    score_match = re.search(r"avg_score([-+]?[0-9]*\.?[0-9]+)", path.name)
    score = float(score_match.group(1)) if score_match else float("-inf")
    
    try:
        mtime = path.stat().st_mtime
    except OSError:
        mtime = 0.0
    
    return score, mtime


def _select_best_run(group_dir: Path):
    """Select the best run directory based on score and timestamp"""
    run_dirs = [p for p in group_dir.iterdir() if p.is_dir()]
    if not run_dirs:
        return None
    
    run_dirs.sort(key=lambda p: _score_and_mtime(p), reverse=True)
    return run_dirs[0]


def _find_warmup_backbone_checkpoint(args):
    """Find warmup backbone checkpoint"""
    ckpt_root = Path(__file__).resolve().parent / "ckpt"

    # Direct path: ckpt/backbone/{data}/{backbone}/rs_{seed}.pth
    direct_path = ckpt_root / "backbone" / args.data / args.backbone / f"rs_{args.random_seed}.pth"
    if direct_path.exists():
        return direct_path

    # Fallback: ckpt/{data}/{backbone}/backbone_best/
    group_dir = ckpt_root / args.data / args.backbone / "backbone_best"

    if not group_dir.exists():
        return None

    best_run = _select_best_run(group_dir)
    if best_run is None:
        return None

    candidate_seeds = [args.random_seed, 0]
    for seed in candidate_seeds:
        ckpt_path = best_run / f"rs_{seed}.pth"
        if ckpt_path.exists():
            return ckpt_path

    return None


# ==================== Data Loading Functions ====================

def load_embeddings(data_path, intent_path=None):
    """Load semantic and intent embeddings"""
    # Load semantic embeddings
    semantic_embs = load_pickle(os.path.join(data_path, "llm_item_emb.pkl")).float()
    semantic_embs.requires_grad = False
    
    # Load intent embeddings
    intent_data_path = intent_path if intent_path is not None else data_path
    loaded_intent_embs = load_pickle(os.path.join(intent_data_path, "intent_emb.pkl"))
    id2intent = load_pickle(os.path.join(intent_data_path, "id2intent.pkl"))
    
    # Sort and stack intent embeddings
    sorted_embs = [loaded_intent_embs[id2intent[i]] for i in range(len(id2intent))]
    intent_embs = torch.stack([torch.from_numpy(emb) for emb in sorted_embs]).float()
    intent_embs.requires_grad = False
    
    return semantic_embs, intent_embs


def load_metadata(args):
    """Load metadata with LLM-generated features"""
    data_path = os.path.join(args.data_folder, args.data)
    
    filename = "metadata_with_llm.pkl"
    metadata = load_pickle(os.path.join(data_path, filename))
    
    # Extract first category
    metadata["categories"] = metadata["categories"].apply(lambda x: x[0])
    
    return metadata, data_path


def load_intent_map(data_path, intent_path, train_dataloader, args):
    """Load and preprocess session-intent map"""
    intent_path = intent_path or data_path
    SF_map = load_pickle(os.path.join(intent_path, "SF_map.pkl"))
    
    print(f"[Original SF_map] size={SF_map.size()}, nnz={SF_map._nnz()}")
    
    # Pad to match dataset size
    orig_len, feat_dim = SF_map.shape
    total_len = len(train_dataloader.dataset)
    
    if orig_len < total_len:
        pad_size = total_len - orig_len
        pad = torch.zeros((pad_size, feat_dim), device=SF_map.device)
        SF_map = torch.cat([SF_map.to_dense(), pad], dim=0).to_sparse()
        
    # Apply rank quartile filtering
    if args.rank_q != -1:
        SF_map = _apply_rank_filter(SF_map, args)
    
    print(f"[Processed SF_map] size={SF_map.size()}, nnz={SF_map._nnz()}")
    
    return SF_map


def _apply_ratio_filter(SF_map, ratio):
    """Filter SF_map by keeping only a ratio of sessions"""
    session_ids = SF_map.indices()[0, :].unique()
    len_session = len(session_ids)
    
    perm = torch.randperm(len_session)
    idx = perm[:int(len_session * ratio)]
    keep_rows = session_ids[idx]
    
    dense = SF_map.to_dense()
    mask = torch.zeros(dense.size(0), dtype=torch.bool)
    mask[keep_rows] = True
    dense[~mask] = 0
    
    return dense.to_sparse()


def _apply_rank_filter(SF_map, args):
    """Filter SF_map by rank quartiles"""
    difficulty_path = (
        Path(__file__).resolve().parent
        / "uncertainty"
        / args.data
        / args.backbone
        / f"rs_{args.random_seed}.csv"
    )
    
    if not difficulty_path.exists():
        raise FileNotFoundError(f"Difficulty file not found: {difficulty_path}")
    
    rank_df = pd.read_csv(difficulty_path)
    rank_df["rank_quartile"] = pd.qcut(rank_df["rank_rrf"], 10, labels=False) + 1
    
    keep_rows = (
        rank_df.loc[rank_df["rank_quartile"] <= args.rank_q, "session_id"]
        .astype(int)
        .tolist()
    )
    
    if not keep_rows:
        raise ValueError(f"No sessions matched quartiles {args.rank_q}")
    
    dense = SF_map.to_dense()
    mask = torch.zeros(dense.size(0), dtype=torch.bool, device=dense.device)
    mask[keep_rows] = True
    dense[~mask] = 0
    
    return dense.to_sparse()


def load_warmup_backbone(backbone, args):
    """Load warmup backbone weights if available"""
    if args.rank_q == -1:
        return
    
    ckpt_path = _find_warmup_backbone_checkpoint(args)
    
    if ckpt_path is None or not Path(ckpt_path).exists():
        print("[Warning] Warmup backbone not found; using random initialization")
        return
    
    try:
        checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        state_dict = checkpoint.get("best_param", checkpoint)
        
        # Extract backbone weights
        backbone_state = {
            key.split("backbone.", 1)[1]: value
            for key, value in state_dict.items()
            if key.startswith("backbone.")
        }

        if not backbone_state:
            backbone_state = state_dict

        # Filter out size-mismatched keys
        model_state = backbone.state_dict()
        compatible_state = {
            k: v for k, v in backbone_state.items()
            if k in model_state and v.shape == model_state[k].shape
        }
        skipped = set(backbone_state.keys()) - set(compatible_state.keys())
        if skipped:
            print(f"[Info] Skipped keys due to size mismatch: {skipped}")

        missing, unexpected = backbone.load_state_dict(compatible_state, strict=False)
        
        if missing:
            print(f"[Warning] Missing keys: {missing}")
        if unexpected:
            print(f"[Warning] Unexpected keys: {unexpected}")
        
        print(f"[Info] Loaded warmup backbone from {ckpt_path}")
        
    except Exception as e:
        print(f"[Warning] Failed to load warmup backbone: {e}")


# ==================== Main Function ====================

def load_method(num_item, pop_items, train_dataloader, device, args):
    """
    Load and initialize the specified recommendation model.
    
    Args:
        num_item: Total number of items
        pop_items: Popular items for PopRec baseline
        train_dataloader: Training data loader
        device: Device to load model on
        args: Configuration arguments
        
    Returns:
        model: Initialized model
        losses: Loss dictionary template
        metadata: Item metadata
    """
    # Load metadata and data
    metadata, data_path = load_metadata(args)
    
    # Initialize backbone
    backbone = eval(args.backbone)(num_item, device, args)
    
    # Initialize loss template
    losses = {
        'total_loss': 0.0,
        'pos_loss': 0.0,
        'neg_loss': 0.0
    }
    
    if args.backbone == "BERT4Rec":
        del losses['pos_loss'], losses['neg_loss']
    
    # Build model based on method
    method = args.method
    
    if method == "backbone":
        model = backbone
    
    elif method == "SPRINT":
        # Load warmup backbone if needed
        load_warmup_backbone(backbone, args)
        
        # Load embeddings
        semantic_embs, intent_embs = load_embeddings(data_path, args.intent_path)
        
        # Load intent map
        SF_map = load_intent_map(data_path, args.intent_path, train_dataloader, args)
        
        # Build SPRINT model
        model = SPRINT(
            backbone, 
            semantic_embs, 
            intent_embs, 
            SF_map, 
            train_dataloader, 
            device, 
            args
        )
        
        # Add SPRINT-specific losses
        losses.update({
            'ortho_loss': 0.0,
            'intent_loss': 0.0
        })
    
    else:
        raise ValueError(f"Unsupported method: {method}. Only 'backbone' and 'SPRINT' are supported.")
    
    return model.to(device), losses, metadata