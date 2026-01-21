from typing import List
import numpy as np
import torch.nn as nn

class MLP(nn.Module):
    def __init__(self, layer_dims, dropout_rate = None):
        super(MLP, self).__init__()
        
        layers = list()
        for in_dim, out_dim in zip(layer_dims[:-1], layer_dims[1:]):
            layers.append(nn.Linear(in_dim, out_dim))
            layers.append(nn.Dropout(dropout_rate))
        
        self.layers = nn.Sequential(*layers)
        self.apply(self._init_weights)
        
    def _init_weights(self, module):
        
        """ Initialize the weights """
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=1.0 / np.sqrt(module.in_features))
            nn.init.zeros_(module.bias)
    
    def forward(self, x):
        return self.layers(x)
