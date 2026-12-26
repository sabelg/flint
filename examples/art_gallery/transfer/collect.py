"""Download submitted models and acknowledge only after verified, durable local storage."""
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
from urllib.request import Request, urlopen

config = json.loads((Path.home()/'.config/flint-inbox/receiver.json').read_text())
folder = Path(config['folder'])
folder.mkdir(parents=True, exist_ok=True, mode=0o700)

def request(suffix='', method='GET'):
    req = Request(config['endpoint']+suffix, method=method, headers={'X-Flint-Key': config['key'], 'User-Agent':'Flint-ThinkStation/1.0'})
    return urlopen(req, timeout=90)

def collect(entry):
    identifier = entry['id']
    if not re.fullmatch('[0-9a-f]{64}', identifier) or not 28 <= entry['size'] <= 16*1024*1024:
        raise ValueError('Unexpected transfer metadata')
    name = re.sub(r'[^A-Za-z0-9 _-]', '', entry['label'])[:60].strip() or 'model'
    target = folder / (name+'-'+identifier+'.glb')
    with tempfile.NamedTemporaryFile(dir=folder, prefix='.receiving-',delete=False) as tmp:
        partial = Path(tmp.name)
        try:
            with request('/'+identifier) as source:
                remaining = entry['size']
                while remaining:
                    chunk = source.read(min(remaining, 1<<20))
                    if not chunk:
                        raise ValueError('Interrupted transfer')
                    tmp.write(chunk)
                    remaining -= len(chunk)
                if source.read(1):
                    raise ValueError('Unexpected transfer size')
            tmp.flush()
            os.fsync(tmp.fileno())
            with partial.open('rb') as f:
                if hashlib.file_digest(f,'sha256').hexdigest()!=identifier:
                    raise ValueError('Transfer checksum mismatch')
            try:
                os.link(partial, target)
            except FileExistsError:
                with target.open('rb') as f:
                    if hashlib.file_digest(f,'sha256').hexdigest()!=identifier:
                        raise ValueError('A different local file has the same name')
            directory = os.open(folder, os.O_DIRECTORY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        finally:
            partial.unlink(missing_ok=True)
    with request('/'+identifier,'DELETE'):
        pass

with request() as response:
    entries = json.load(response)
for entry in entries:
    collect(entry)
