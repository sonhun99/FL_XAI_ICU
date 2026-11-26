"""전송 파일 및 고정된 PyTorch 환경의 실제 GPU 지원 여부 확인."""
import argparse
import json
from pathlib import Path
import torch
from revision.io import ROOT, hash_file, runtime

def verify_package():
    path = ROOT / 'portable_files.json'
    if path.is_file():
        for name, digest in json.loads(path.read_text(encoding='utf-8')).items():
            if hash_file(ROOT / name) != digest: raise ValueError(f'Portable file changed: {name}')

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--files-only', action='store_true')
    args = parser.parse_args()
    verify_package()
    if args.files_only:
        print('TRANSFER FILE HASHES PASSED'); return
    if torch.__version__ != '2.5.1+cu121': raise RuntimeError('Verified torch==2.5.1+cu121 required')
    if not torch.cuda.is_available(): raise RuntimeError('CUDA GPU unavailable')
    for i in range(torch.cuda.device_count()):
        prop = torch.cuda.get_device_properties(i)
        if prop.total_memory < 20 * 1024**3:
            raise RuntimeError(f'GPU {i}: current full cached model requires validation on this smaller GPU; do not reduce experiment settings silently')
        with torch.cuda.device(i):
            x = torch.ones((128,128), device=f'cuda:{i}')
            assert float((x @ x).mean()) == 128
    print(json.dumps(runtime(), ensure_ascii=False, indent=2))
    print('GPU BASIC PREFLIGHT PASSED; full-context validation still required')

if __name__ == '__main__': main()
