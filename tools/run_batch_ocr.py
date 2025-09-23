import sys
from pathlib import Path
# ensure repository root (backend/) is on sys.path so `modules` imports work
ROOT = str(Path(__file__).resolve().parents[1])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from modules.ocr_module import OCRProcessor
from PIL import Image
import io
import os

IMG_DIR = '.'
# FILES = ['test_doc_cin.jpg', 'test_document.png','test_document3.png','test_selfie.jpg','test_document_upscaled.png']
FILES = ['test_document.png','test_document3.png']

p = OCRProcessor()

for fn in FILES:
    path = os.path.join(IMG_DIR, fn)
    if not os.path.exists(path):
        print(fn, 'MISSING')
        continue
    print('\n---', fn)
    # handle rotated test_document3.png
    img = Image.open(path)
    if fn == 'test_document3.png':
        img = img.rotate(180, expand=True)
    with io.BytesIO() as buf:
        img.save(buf, format='PNG')
        data = buf.getvalue()
    res, err = p.extract_text_from_image(data)
    print('ERR:', err)
    if res:
        print('DOCTYPE:', res.get('document_type'))
        raw = res.get('raw_text') or ''
        print('RAW_SNIPPET:', raw[:300].replace('\n',' '))
        print('STRUCT:', res.get('structured_data'))
    else:
        print('No result')
