"""Pinned TabPFN 2.0.4 KV cache with scoped GPU residency; no checkpoint changes."""
from contextlib import contextmanager,nullcontext
from dataclasses import fields
from importlib.metadata import version
from threading import RLock
from unittest.mock import patch
import time
import torch
from tabpfn import TabPFNClassifier
import tabpfn.classifier as classifier_module
from tabpfn.inference import InferenceEngineCacheKV
from tabpfn.model.memory import MemoryUsageEstimator

_LOCK=RLock()

class ScopedCacheEngine(InferenceEngineCacheKV):
    resident=False
    def iter_outputs(self,X,*,device,autocast):
        if not self.resident:
            yield from super().iter_outputs(X,device=device,autocast=autocast)
            return
        for preprocessor,model,config,cat_ix,length in zip(
                self.preprocessors,self.models,self.configs,self.cat_ixs,self.n_train_samples):
            test=torch.as_tensor(preprocessor.transform(X).X,dtype=torch.float32,device=device).unsqueeze(1)
            MemoryUsageEstimator.reset_peak_memory_if_required(
                save_peak_mem=self.save_peak_mem,model=model,X=test,cache_kv=True,device=device,
                dtype_byte_size=self.dtype_byte_size,safety_factor=1.2,n_train_samples=length)
            if self.force_inference_dtype is not None:
                model=model.type(self.force_inference_dtype);test=test.type(self.force_inference_dtype)
            with torch.autocast(device.type,enabled=autocast),torch.inference_mode():
                output=model(None,test,None,only_return_standard_out=True,
                    categorical_inds=cat_ix,single_eval_pos=None)
            yield output.squeeze(1),config

class CachedTabPFNClassifier(TabPFNClassifier):
    def fit(self,X,y):
        if version('tabpfn')!='2.0.4':
            raise RuntimeError('Scoped cache is verified for TabPFN 2.0.4 only')
        if self.fit_mode!='fit_with_cache' or self.memory_saving_mode is not True:
            raise ValueError('Scoped cache requires fit_with_cache and explicit memory saving')
        with _LOCK:
            original=classifier_module.create_inference_engine
            def factory(**kwargs):
                kwargs['model'].reset_save_peak_mem_factor(MemoryUsageEstimator.SAVE_PEAK_MEM_FACTOR)
                engine=original(**kwargs)
                if not isinstance(engine,InferenceEngineCacheKV):raise TypeError('Unexpected TabPFN engine')
                return ScopedCacheEngine(**{f.name:getattr(engine,f.name) for f in fields(InferenceEngineCacheKV)})
            started=time.perf_counter()
            print('TEACHER CACHE FIT START','rows',len(X),'ensembles',self.n_estimators,flush=True)
            try:
                from .sdpa_adapter import expanded_kv_attention
                attention=expanded_kv_attention() if getattr(self,'expanded_kv_attention_',False) else nullcontext()
                with patch.object(classifier_module,'create_inference_engine',factory),attention:
                    super().fit(X,y)
                if self.inference_precision=='autocast' and not self.use_autocast_:
                    raise RuntimeError('Requested mixed precision was not enabled; silent precision fallback prohibited')
                if self.inference_precision is torch.float32 and self.use_autocast_:
                    raise RuntimeError('FP32 comparison unexpectedly enabled mixed precision')
                self.precision_metadata_={
                    'requested':'autocast' if self.inference_precision=='autocast' else str(self.inference_precision),
                    'autocast_enabled':bool(self.use_autocast_),
                    'autocast_dtype':str(torch.get_autocast_dtype(self.device_.type)) if self.use_autocast_ else None,
                    'device':str(self.device_),
                    'force_inference_dtype':str(self.executor_.force_inference_dtype),
                    'cache_dtype_byte_size':self.executor_.dtype_byte_size}
                # Keep cache construction memory-safe; query policy is an explicit,
                # hashed setting and never changes precision or the context budget.
                query_mode=getattr(self,'query_memory_saving_mode_',True)
                if query_mode not in (True,False,'auto'):raise ValueError('Invalid query memory policy')
                self.executor_.save_peak_mem=query_mode
                self._cache_depth=0
                self.cache_fit_seconds_=time.perf_counter()-started
                self.cache_tensor_bytes_=sum(t.numel()*t.element_size() for m in self.executor_.models
                    for t in list(m.parameters())+list(m.buffers()))
                print('TEACHER CACHE FIT COMPLETE','seconds',round(self.cache_fit_seconds_,2),
                    'cache_tensor_bytes',self.cache_tensor_bytes_,flush=True)
                return self
            finally:
                if torch.cuda.is_available():torch.cuda.empty_cache()

    @contextmanager
    def prediction_session(self):
        with _LOCK:
            outer=self._cache_depth==0
            if outer:
                try:
                    if self.device_.type=='cuda':
                        free,total=torch.cuda.mem_get_info(self.device_)
                        headroom=8*1024**3
                        if self.cache_tensor_bytes_+headroom>min(free,int(total*.90)):
                            raise MemoryError('Insufficient dedicated GPU memory for cache plus query headroom')
                    for model in self.executor_.models:model.to(self.device_)
                    self.executor_.resident=True
                except BaseException:
                    for model in self.executor_.models:model.cpu()
                    self.executor_.resident=False
                    if torch.cuda.is_available():torch.cuda.empty_cache()
                    raise
            self._cache_depth+=1
            try:
                from .sdpa_adapter import expanded_kv_attention
                attention=expanded_kv_attention() if outer and getattr(self,'expanded_kv_attention_',False) else nullcontext()
                with attention:yield
            finally:
                self._cache_depth-=1
                if outer:
                    self.executor_.resident=False
                    for model in self.executor_.models:model.cpu()
                    if torch.cuda.is_available():torch.cuda.empty_cache()

@contextmanager
def prediction_session(model):
    if isinstance(model,CachedTabPFNClassifier):
        with model.prediction_session():yield
    else:yield
