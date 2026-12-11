import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from model.MLP import MLP
from model.Intent_Attention import Intent_Attention
from entmax import entmax_bisect


class SPRINT(nn.Module):
    """LLM-based Intent-Guided Session-Based Recommendation Model"""
    
    def __init__(self, backbone, semantic_embs, intent_embs, SF_map, train_dataloader, device, args):
        super().__init__()
        
        self.backbone = backbone.to(device)
        self.device = device
        self.backbone_type = args.backbone
        self.epoch = 0
        
        # Hyperparameters
        self.last_dims = args.last_dims
        self.ortho_lambda = args.ortho_lambda
        self.intent_lambda = args.intent_lambda
        self.num_k = args.num_k
        self.tau = args.tau
        
        # Intent usage flags
        self.use_fine = args.use_fine_intents
        self.use_pseudo = args.use_pseudo_intents
        self.use_new = args.use_new_intents
        
        # Initialize components
        self._init_semantic_encoder(semantic_embs, args)
        self._init_intent_components(intent_embs, SF_map, args)
        
    def _init_semantic_encoder(self, semantic_embs, args):
        """Initialize semantic embedding encoder"""
        if not args.use_semantic_embs:
            self.semantic_embs = None
            return
            
        dims = semantic_embs.size(1)
        padding_emb = torch.zeros(1, dims)
        
        if self.backbone_type == "BERT4Rec":
            mask_emb = semantic_embs.mean(dim=0, keepdim=True)
            padded = torch.cat([padding_emb, semantic_embs, mask_emb], dim=0)
        else:
            padded = torch.cat([padding_emb, semantic_embs], dim=0)
            
        self.semantic_embs = nn.Embedding.from_pretrained(padded, freeze=True).to(self.device)
        layer_dims = [dims, args.item_dims]
        self.semantic_encoder = MLP(layer_dims, args.dropout_rate).to(self.device)
    
    def _init_intent_components(self, intent_embs, SF_map, args):
        """Initialize intent-related components"""
        # Intent map setup
        if not self.use_fine:
            SF_map = (torch.zeros(SF_map.shape) + 1e-8).to_sparse()
            
        self.register_buffer('origin_SF_map', SF_map.clone())
        self.register_buffer('SF_map', SF_map.clone())
        
        # Intent weights and loss
        self._set_intent_weights()
        
        # Intent embeddings and attention
        self.num_intents = self.SF_map.shape[1]
        dims = intent_embs.size(1)
        
        self.fine_intent_embs = nn.Embedding.from_pretrained(intent_embs, freeze=True).to(self.device)
        self.intent_encoder = MLP([dims, args.last_dims], args.dropout_rate).to(self.device)
        self.intent_att = Intent_Attention(args.last_dims).to(self.device)
        
        # Guidance normalization
        self.g_dropout = nn.Dropout(args.dropout_rate)
        self.g_norm = nn.LayerNorm(args.last_dims, eps=1e-8)
        
        # Clean up if not using intents
        if not any((self.use_fine, self.use_pseudo, self.use_new)):
            del self.intent_att, self.fine_intent_embs, self.g_dropout, self.g_norm
    
    def _set_intent_weights(self):
        """Initialize intent weights based on frequency"""
        counts = self.SF_map.to_dense().sum(dim=0).clamp(min=1.0)
        inv = 1.0 / counts.sqrt()
        weights = inv / inv.mean()
        
        self.register_buffer('weights', weights)
        self.mm_loss = nn.MultiLabelSoftMarginLoss(weight=weights)
    
    def _compute_momentum(self):
        """Compute exponential moving average momentum"""
        return 1 - math.exp(-self.epoch / self.tau)
    
    # ==================== Feature Extraction ====================
    
    def get_item_embs(self, idx=None):
        """Get item embeddings with optional semantic enhancement"""
        emb = self.backbone.item_emb(idx) if idx is not None else self.backbone.item_emb.weight
        
        if self.semantic_embs is None:
            return emb
            
        sem = self.semantic_encoder(
            self.semantic_embs(idx) if idx is not None else self.semantic_embs.weight
        )
        return torch.cat([sem, emb], dim=-1)
    
    def get_base_feats(self, seqs):
        """Extract base sequence features"""
        feat = self.backbone.log2feats(seqs, seqs_emb=None)
        
        if self.semantic_embs is not None:
            sem = self.semantic_encoder(self.semantic_embs(seqs))
            sem = self.backbone.log2feats(seqs, seqs_emb=sem)
            feat = torch.cat([sem, feat], dim=-1)
            
        return feat
    
    def get_intent_emb(self):
        """Get encoded intent embeddings"""
        return self.intent_encoder(self.fine_intent_embs.weight)
    
    def get_batch_intent_map(self, idxs):
        """Retrieve intent map for batch indices"""
        return self.SF_map.coalesce().to_dense()[idxs.cpu()].to(self.device)
    
    # ==================== Loss Functions ====================
    
    def get_cluster_loss(self):
        """Encourage diversity among intent embeddings"""
        intent_embs = self.get_intent_emb()
        norm = F.normalize(intent_embs, p=2, dim=-1)
        dist = torch.cdist(norm, norm, p=2).pow(2)
        
        C = dist.size(0)
        eye = torch.eye(C, device=dist.device, dtype=torch.bool)
        offdiag = dist[~eye]
        
        return -offdiag.mean()
    
    def get_kl_loss(self, P, Q):
        """KL divergence loss for intent prediction"""
        mask = Q.sum(1) > 0
        
        if not mask.any():
            return torch.tensor(0.0, device=self.device)
            
        Pm = P[mask]
        Qm = Q[mask]
        return self.mm_loss(Pm, Qm)
    
    def get_focal_loss(self, logits, Q, gamma=2.0):
        """Focal loss for handling class imbalance"""
        mask = Q.sum(dim=-1) > 0
        
        if not mask.any():
            return torch.tensor(0.0, device=self.device)
        
        logits_m = logits[mask]
        Qm = Q[mask].float()
        
        bce = F.binary_cross_entropy_with_logits(logits_m, Qm, reduction='none')
        probs = logits_m.sigmoid()
        p_t = probs * Qm + (1 - probs) * (1 - Qm)
        
        alpha_factor = self.weights.unsqueeze(0)
        focal_weight = alpha_factor * ((1 - p_t) ** gamma)
        loss = (focal_weight * bce).sum(dim=1)
        
        return loss.mean()
    
    # ==================== Intent Discovery ====================
    
    def get_pseudo_intents(self, Q, last):
        """Generate pseudo intents from similar sessions"""
        mask = Q.sum(dim=-1) > 0
        
        if not mask.any():
            return torch.zeros_like(Q)
        
        # Compute session similarity
        norm = F.normalize(last.detach(), p=2, dim=-1)
        sim_mat = norm @ norm.t()
        sim_mat.fill_diagonal_(-1e9)
        
        # Find k-nearest neighbors
        idxs = mask.nonzero(as_tuple=True)[0]
        K = min(self.num_k, idxs.size(0))
        sims, neigh = sim_mat[:, idxs].topk(K, dim=-1)
        sims = F.softmax(sims, dim=-1)
        
        # Aggregate neighbor intents
        Q_masked = Q[idxs]
        Q_neigh = Q_masked[neigh]
        Q_aug = torch.einsum('bk,bkc->bc', sims, Q_neigh)
        
        return Q_aug
    
    def get_new_intents(self, train_dataloader):
        """Discover and update intent assignments"""
        print(f"\t[get_new_intents]")
        
        self.eval()
        with torch.no_grad():
            train_dataloader.dataset.mode = "Valid"
            all_last = torch.zeros(self.SF_map.shape[0], self.last_dims, device=self.device)
            
            # Extract session features
            for batch in train_dataloader:
                seqs = batch['seq'].to(self.device)
                idxs = batch['idx'].to(self.device)
                
                H = self.get_base_feats(seqs)
                all_last[idxs] = H.mean(1) if self.backbone_type in ["BERT4Rec", "GRU4Rec"] else H[:, -1, :]
            
            # Compute intent logits
            intent_embs = self.get_intent_emb()
            logits = self.intent_att.get_logits(all_last, intent_embs)
            
            # Generate new intent assignments
            zeros_map = torch.zeros(self.SF_map.shape, device=self.device)
            row_topk = logits.topk(k=self.num_intents // 10, dim=1).indices
            col_topk = logits.topk(k=all_last.shape[0] // 10, dim=0).indices
            
            row_mask = zeros_map.scatter(1, row_topk, 1.0)
            col_mask = zeros_map.scatter(0, col_topk, 1.0)
            Q_new = row_mask * col_mask
            Q_old = self.SF_map.to_dense()
            
            # Exponential moving average
            m = self._compute_momentum()
            Q_ema = (1 - m) * Q_old + m * Q_new.float()
            
            # Select top-k intents per session
            topk_idx = Q_ema.topk(k=5, dim=-1)
            Q_final = torch.zeros_like(Q_ema).scatter_(1, topk_idx.indices, 1.0)
            mask = (Q_ema > 0).float()
            Q_final = Q_final * mask
            
            self.SF_map = Q_final.to_sparse()
            
            # Print statistics
            print(f"\tMomentum (m): {m:.4f}")
            print(f"\tAvg. old intents/session: {(Q_old * (Q_old > 0.5)).sum(dim=-1).mean():.4f}")
            print(f"\tAvg. new intents/session: {(Q_new * (Q_new > 0.5)).sum(dim=-1).mean():.4f}")
            print(f"\tAvg. EMA intents/session: {(Q_ema * (Q_ema > 0.5)).sum(dim=-1).mean():.4f}")
            print(f"\tAvg. final intents/session: {Q_final.sum(dim=-1).mean():.4f}")
            
            self._set_intent_weights()
    
    # ==================== Forward Pass ====================
    
    def log2feats(self, train_seqs, idxs):
        """Generate intent-guided sequence features"""
        # Extract base features
        H = self.get_base_feats(train_seqs)
        
        kl_loss = torch.tensor(0.0, device=self.device)
        dominance_penalty = torch.tensor(0.0, device=self.device)
        
        if not any((self.use_fine, self.use_pseudo, self.use_new)):
            return H, kl_loss
        
        # Apply intent guidance
        intent_embs = self.get_intent_emb()
        last = H.mean(1) if self.backbone_type in ["BERT4Rec", "GRU4Rec"] else H[:, -1, :]
        G, Q_logits, mask = self.intent_att(last, intent_embs)
        
        # Teacher forcing during training
        Q = None
        if self.training:
            Q = self.get_batch_intent_map(idxs)
            
            if torch.rand(1).item() > self._compute_momentum():
                # Use the same value space as Intent_Attention (Eq 8: v_c = W_v e_c);
                # otherwise teacher-forced G and inferred G live in different spaces.
                direct_guidance = Q @ self.intent_att.v_proj(intent_embs)
                G = direct_guidance
        
        # Combine features
        guided_feats = self.g_dropout(self.g_norm(G + last))
        feats = H + guided_feats.unsqueeze(1)
        
        # Compute losses during training
        if self.training:            
            if self.use_pseudo:
                Q_aug = self.get_pseudo_intents(Q, last)
                # Paper Eq (14): y_S^(t) = 0.5 * (y_hat_S + y_hat_S^nbr)
                # (was: torch.max(Q, Q_aug), which is not the stated formula)
                Q = (0.5 * (Q + Q_aug)).clamp(0.0, 1.0)
            else:
                Q = Q * (Q > 0.5).float()

            # NOTE: Eq (14) produces SOFT labels and the paper applies no
            # threshold to them, so the `Q * (Q > 0.5)` step is dropped on the
            # enrichment path. MultiLabelSoftMarginLoss accepts soft targets.
            # NOTE: Eq (14) averages the MODEL predictions y_hat_S, while Q here
            # is the LLM/SF_map label. Aligning that fully needs a rewrite of the
            # label pipeline; left as-is deliberately.
            kl_loss = self.get_kl_loss(Q_logits, Q)
            
            # Diversity regularization
            freq = mask.mean(0)
            dominance_penalty = (freq - freq.mean()).pow(2).mean()
        
        return feats, kl_loss + dominance_penalty
    
    def forward(self, train_seqs, idxs):
        """Forward pass"""
        return self.log2feats(train_seqs, idxs)
    
    # ==================== Training & Inference ====================
    
    def loss(self, criterion, **batch):
        """Compute total loss"""
        batch = self.backbone.make_batch(batch)
        feats, lik_loss = self.forward(batch['masked_seq'], batch['idx'])
        item_embs = self.get_item_embs()
        losses = self.backbone.loss(criterion, feats, item_embs, **batch)
        
        if self.use_fine:
            clust = self.ortho_lambda * self.get_cluster_loss()
            lik = self.intent_lambda * lik_loss
        else:
            clust = lik = torch.tensor(0.0, device=self.device)
        
        losses['ortho_loss'] = clust
        losses['intent_loss'] = lik
        losses['total_loss'] = losses['total_loss'] + clust + lik
        
        return losses
    
    def predict(self, use_cand=None, **batch):
        """Generate predictions"""
        feats, _ = self.log2feats(batch['seq'], batch['idx'])
        final = feats[:, -1, :]
        
        if use_cand:
            logits = torch.bmm(
                self.get_item_embs(batch['cand_items']), 
                final.unsqueeze(-1)
            ).squeeze()
        else:
            logits = torch.mm(final, self.get_item_embs().T)
        
        return logits
    
    def get_Q_logits(self, train_seqs):
        """Get intent prediction logits"""
        H = self.get_base_feats(train_seqs)
        intent_embs = self.get_intent_emb()
        last = H.mean(1) if self.backbone_type in ["BERT4Rec", "GRU4Rec"] else H[:, -1, :]
        _, Q_logits, _ = self.intent_att(last, intent_embs)
        return Q_logits