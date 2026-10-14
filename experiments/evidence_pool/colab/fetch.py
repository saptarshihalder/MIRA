"""Unpack a base64 tar archive that was printed between <<< and >>> by the notebook and saved as page text.

    python colab/fetch.py <saved text file> <target folder>
"""
import base64, io, re, sys, tarfile
from pathlib import Path
s = Path(sys.argv[1]).read_text(encoding='utf-8'); a = re.search(r'<<<([A-Za-z0-9+/=\\n\s]+)>>>', s).group(1)
b = base64.b64decode(re.sub(r'(\\n|\s)', '', a)); out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
with tarfile.open(fileobj=io.BytesIO(b)) as t:
    t.extractall(out, filter='data'); print(len(b), 'bytes', [m.name for m in t.getmembers()])
