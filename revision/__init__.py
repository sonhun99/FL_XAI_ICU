"""Reviewer 1/2 리비전 파이프라인. import 시 데이터 접근이나 학습을 수행하지 않음."""
__version__ = '1.0.0'
from pathlib import Path as _Path
import sys as _sys
import os as _os
_deps=_Path(__file__).resolve().parents[1]/'vendor'
if _os.name=='nt' and _deps.exists():_sys.path.insert(0,str(_deps))
_sandbox_deps=_Path(__file__).resolve().parents[1]/'.deps'
if _os.name=='nt' and _sandbox_deps.exists():_sys.path.insert(0,str(_sandbox_deps))
# Windows pip temporary-directory ACLs differ between sandbox and host user.
# Both task-local copies contain the same pinned wheel; never silently use 3.2.
import xgboost as _xgb
if _xgb.__version__!='3.0.5':
    raise RuntimeError('Install xgboost==3.0.5 using the platform-specific setup script before running.')
