from PIL import Image, ImageOps
import os
src='test_document.png'
if not os.path.exists(src):
    raise SystemExit('source not found: '+src)
img=Image.open(src).convert('RGB')
# inverted
inv=ImageOps.invert(img)
inv.save('test_document_inverted.png')
# upscaled 2x
w,h=img.size
up=img.resize((w*2,h*2), Image.LANCZOS)
up.save('test_document_upscaled.png')
print('WROTE: test_document_inverted.png, test_document_upscaled.png')
