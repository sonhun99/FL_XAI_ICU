"""No-copy single KV-head expansion to permit PyTorch 2.5 efficient SDPA."""
from contextlib import contextmanager
from threading import RLock
from unittest.mock import patch
import torch
import torch.nn.functional as F

_LOCK=RLock()
@contextmanager
def expanded_kv_attention():
    if torch.__version__.split('+')[0]!='2.5.1':raise RuntimeError('Expanded KV adapter verified for torch 2.5.1 only')
    with _LOCK:
        original=F.scaled_dot_product_attention
        def attention(query,key,value,*args,**kwargs):
            if query.is_cuda and kwargs.get('enable_gqa',False) and key.size(-3)==value.size(-3)==1 and query.size(-3)>1:
                key=key.expand(*key.shape[:-3],query.size(-3),*key.shape[-2:])
                value=value.expand(*value.shape[:-3],query.size(-3),*value.shape[-2:])
                kwargs['enable_gqa']=False
            return original(query,key,value,*args,**kwargs)
        with patch.object(F,'scaled_dot_product_attention',attention):yield
