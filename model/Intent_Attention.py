import torch
import torch.nn as nn


class Intent_Attention(nn.Module):
    """
    Intent-based attention mechanism for session-based recommendation.
    
    Computes attention weights between session representations and intent embeddings,
    producing intent-guided session features.
    """
    
    def __init__(self, hidden_dims):
        """
        Args:
            hidden_dims: Dimension of hidden representations
        """
        super().__init__()
        
        self.hidden_dims = hidden_dims
        self.scale = 0.1
        
        # Projection layers for query, key, value
        self.q_proj = nn.Linear(hidden_dims, hidden_dims)
        self.k_proj = nn.Linear(hidden_dims, hidden_dims)
        self.v_proj = nn.Linear(hidden_dims, hidden_dims)
        
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights using Xavier uniform initialization"""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
    
    def get_logits(self, last, intent_embs):
        """
        Compute attention logits between session and intent embeddings.
        
        Args:
            last: Session representation (B, D)
            intent_embs: Intent embeddings (C, D)
            
        Returns:
            Attention logits (B, C)
        """
        q = self.q_proj(last)           # (B, D)
        k = self.k_proj(intent_embs)    # (C, D)
        logits = torch.mm(q, k.T)       # (B, C)
        return logits
    
    def forward(self, last, intent_embs):
        """
        Apply intent-based attention mechanism.
        
        Args:
            last: Session representation (B, D)
            intent_embs: Intent embeddings (C, D)
            
        Returns:
            G: Intent-guided features (B, D)
            logits: Attention logits (B, C)
            mask: Binary mask indicating active intents (B, C)
        """
        # Compute attention logits and scores
        logits = self.get_logits(last, intent_embs)  # (B, C)
        scores = torch.sigmoid(logits)                # (B, C)
        
        # Create binary mask for active intents
        mask = (scores > 0.5).float()                 # (B, C)
        
        # Compute weighted intent features
        # Paper Eq. (8): v_c = W_v e_c, used in the Eq. (15) sum.
        weights = scores * mask                       # (B, C)
        G = torch.mm(weights, self.v_proj(intent_embs))   # (B, D)
        
        return G, logits, mask