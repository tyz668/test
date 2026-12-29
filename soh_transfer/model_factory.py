"""Use BatteryLife's original modules, adapting only SOH interfaces."""
import importlib
from types import SimpleNamespace
import torch
from torch import nn

class Adapter(nn.Module):
    def __init__(self, name, options):
        super().__init__()
        self.name = name
        c = SimpleNamespace(**options, charge_discharge_length=800, early_cycle_threshold=1,
                            task_name='classification', pred_len=1, enc_in=5, seq_len=800,
                            num_class=1, output_num=1, embed='timeF', freq='h', factor=1, activation='gelu')
        self.core = importlib.import_module('models.'+name).Model(c)
        if name == 'MLP':
            self.core.first_layer = nn.Linear(4000,c.d_model)
        elif name == 'LSTM':
            self.core.embedding = nn.Linear(5,c.d_model)
        elif name == 'CNN':
            self.core.cnn1 = nn.Conv2d(5,c.d_model,(1,5))
            self.core.cnn2 = nn.Conv2d(c.d_model,c.d_model,(1,5))
            # Original forward's pooling is square; override only spatial geometry.
            with torch.no_grad():
                self.core.flatten_projection = nn.Linear(self.conv(torch.zeros(1,800,5)).shape[-1],1)
    def conv(self,x):
        from torch.nn.functional import avg_pool2d
        x=x.transpose(1,2).unsqueeze(2)
        for layer in (self.core.cnn1,self.core.cnn2):
            x=avg_pool2d(layer(x).relu(),(1,5),stride=(1,2))
        return x.flatten(2)
    def forward(self,x):
        if x.ndim!=3 or tuple(x.shape[1:])!=(800,5): raise ValueError(f'Expected [B,800,5], got {x.shape}')
        if self.name=='Transformer':
            return self.core(x,x.new_ones(x.shape[:2]),None,None)
        if self.name=='CNN':
            return self.core.head(self.core.flatten_projection(self.conv(x)).squeeze(-1))
        return self.core(x.transpose(1,2).unsqueeze(1),torch.ones((len(x),1),dtype=torch.long,device=x.device))
