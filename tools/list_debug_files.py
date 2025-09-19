import os
files=['debug_gray.png','debug_clahe.png','debug_deskew.png','debug_binary.png','debug_ocr_rgb.png','diagnostic_output.png']
for f in files:
    if os.path.exists(f):
        print(f, os.path.getsize(f))
    else:
        print(f,'MISSING')
