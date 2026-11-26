"""Atomic, immutable, dependency-addressed results; cooperative process locks."""
from pathlib import Path
from contextlib import contextmanager
from datetime import datetime
import json, os, pickle, socket, uuid, time
from .io import hash_file, hash_obj, write_json

def atomic_json(path, value):
    path=Path(path); temp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    write_json(temp,value); os.replace(temp,path)

def alive(pid):
    if os.name=='nt':
        import ctypes
        handle=ctypes.windll.kernel32.OpenProcess(0x1000,False,int(pid))
        if not handle:return False
        code=ctypes.c_ulong(); ok=ctypes.windll.kernel32.GetExitCodeProcess(handle,ctypes.byref(code))
        ctypes.windll.kernel32.CloseHandle(handle);return bool(ok and code.value==259)
    try:os.kill(int(pid),0);return True
    except ProcessLookupError:return False
    except PermissionError:return True

@contextmanager
def lock(path,wait=False):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    value={'pid':os.getpid(),'host':socket.gethostname(),'created':datetime.now().astimezone().isoformat()}
    while True:
        try:
            fd=os.open(path,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
        except FileExistsError:
            try:owner=json.loads(path.read_text(encoding='utf-8'))
            except FileNotFoundError:continue
            except json.JSONDecodeError:
                # An exclusive creator may still be publishing its tiny metadata.
                try:fresh=time.time()-path.stat().st_mtime<5
                except FileNotFoundError:continue
                if fresh:time.sleep(.05);continue
                raise RuntimeError(f'잠금 metadata 손상; 원본 보존: {path}')
            if owner['host']!=socket.gethostname():raise RuntimeError(f'다른 호스트의 작업 잠금: {path}')
            if alive(owner['pid']):
                if wait and owner['pid']!=os.getpid():time.sleep(.1);continue
                raise RuntimeError(f'작업 잠금 사용 중: {path}')
            # Only stale coordination metadata is replaced, never scientific results.
            # Serialize stale-owner recovery so two waiters cannot remove a new lock.
            with lock(path.with_name(path.name+'.recovery'),wait=True):
                try:current=json.loads(path.read_text(encoding='utf-8'))
                except FileNotFoundError:continue
                if current['host']==socket.gethostname() and not alive(current['pid']):path.unlink()
            continue
        else:
            with os.fdopen(fd,'w',encoding='utf-8') as stream:json.dump(value,stream)
            break
    try:yield
    finally:
        if path.exists():path.unlink()

class Store:
    def __init__(self,root):self.root=Path(root);self.root.mkdir(parents=True,exist_ok=True);self._verified={};self._sources={}
    def directory(self,key):return self.root/key[:20]
    def valid(self,key):
        p=self.directory(key)
        reference=p/"reference.json"
        if reference.is_file():
            m=json.loads(reference.read_text(encoding="utf-8"))
            if m["target_key"]!=key:raise ValueError("Imported reference key mismatch")
            source=self._sources.setdefault(m["source_store"],Store(m["source_store"]))
            if not source.valid(m["source_key"]):raise ValueError("Imported source checkpoint missing")
            if hash_file(source.directory(m["source_key"])/m.get("certificate_file","complete.json"))!=m["complete_hash"]:raise ValueError("Imported source certificate changed")
            return True
        if not (p/'complete.json').exists():return False
        m=json.loads((p/'complete.json').read_text(encoding='utf-8'))
        if m['key']!=key or hash_obj(m['spec'])!=key:raise ValueError('Checkpoint key mismatch')
        signature=[]
        for name in m['files']:
            target=(p/name).resolve()
            if not target.is_relative_to(p.resolve()) or not target.is_file():raise ValueError(f'Checkpoint 손상: {key}/{name}')
            stat=target.stat();signature.append((name,stat.st_size,stat.st_mtime_ns))
        signature=tuple(signature)
        if self._verified.get(key)==signature:return True
        for name,digest in m['files'].items():
            target=(p/name).resolve()
            if not target.is_relative_to(p.resolve()) or not target.is_file() or hash_file(target)!=digest:
                raise ValueError(f'Checkpoint 손상: {key}/{name}')
        self._verified[key]=signature
        return True
    def load(self,key):
        if not self.valid(key):raise ValueError(f'미완료 checkpoint: {key}')
        ref=self.directory(key)/'reference.json'
        if ref.is_file():
            m=json.loads(ref.read_text(encoding='utf-8'));return self._sources.setdefault(m['source_store'],Store(m['source_store'])).load(m['source_key'])
        with (self.directory(key)/'result.pkl').open('rb') as f:return pickle.load(f)
    def get(self,spec,compute):
        key=hash_obj(spec);p=self.directory(key);p.mkdir(exist_ok=True)
        if self.valid(key):return self.load(key)
        with lock(p/'lock.json',wait=True):
            if self.valid(key):return self.load(key)
            attempt=p/('a_'+datetime.now().strftime('%y%m%d%H%M%S%f'));attempt.mkdir()
            atomic_json(p/'state.json',{'state':'running','pid':os.getpid(),'spec':spec,'attempt':str(attempt)})
            try:
                result=compute(attempt)
                temp=attempt/'result.pkl'
                with temp.open('wb') as f:pickle.dump(result,f,protocol=5);f.flush();os.fsync(f.fileno())
                target=p/'result.pkl'
                if target.exists():
                    # Preserve an orphan result from interrupted publication.
                    os.replace(target,p/('orphan_'+uuid.uuid4().hex+'.pkl'))
                os.replace(temp,target)
                files={q.relative_to(p).as_posix():hash_file(q) for q in attempt.rglob('*') if q.is_file()}
                files['result.pkl']=hash_file(target)
                atomic_json(p/'complete.json',{'key':key,'spec':spec,'files':files,'completed':datetime.now().astimezone().isoformat()})
                atomic_json(p/'state.json',{'state':'completed','key':key})
                return result
            except BaseException as exc:
                atomic_json(p/'state.json',{'state':'stopped' if isinstance(exc,KeyboardInterrupt) else 'failed','error':str(exc),'attempt':str(attempt)})
                raise
