import cv2
import numpy as np
from PIL import Image
from modules.ocr_module import OCRProcessor, TESSERACT_AVAILABLE

IMG_PATH = 'test_document.png'
OUT_PATH = 'diagnostic_output.png'

p = OCRProcessor()
# load color image for drawing
img_color = cv2.imread(IMG_PATH)
if img_color is None:
    raise SystemExit('Image not found: ' + IMG_PATH)
# read bytes for preprocessing
with open(IMG_PATH, 'rb') as f:
    b = f.read()

pre = p._preprocess_image(b)

# EasyOCR global
try:
    easy_res = p.reader.readtext(pre)
except Exception as e:
    easy_res = []

# zones from segmentation
try:
    zone_res = p._extract_text_by_zones(pre)
except Exception as e:
    zone_res = []

# tesseract if available
try:
    tess_res = p._ocr_with_tesseract(pre) if TESSERACT_AVAILABLE else []
except Exception:
    tess_res = []

# draw functions
def draw_bbox(img, bbox, text, color=(0,255,0)):
    # bbox may be list of points
    try:
        pts = []
        if isinstance(bbox, list) and len(bbox) and isinstance(bbox[0], (list, tuple)):
            for pt in bbox:
                pts.append((int(pt[0]), int(pt[1])))
            x_coords = [pt[0] for pt in pts]
            y_coords = [pt[1] for pt in pts]
            x0, x1 = min(x_coords), max(x_coords)
            y0, y1 = min(y_coords), max(y_coords)
        else:
            # assume flat
            x0, y0, x1, y1 = bbox
        cv2.rectangle(img, (x0,y0), (x1,y1), color, 2)
        # text background
        cv2.rectangle(img, (x0, max(0,y0-18)), (x0+min(300, x1-x0), y0), color, -1)
        cv2.putText(img, text[:40], (x0+2, y0-4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 1)
    except Exception:
        pass

# Draw easyocr results in green
for bbox, text, conf in easy_res:
    draw_bbox(img_color, bbox, f"E: {text} {conf:.2f}", color=(0,200,0))

# Draw zones (blue)
for bbox, text, conf in zone_res:
    draw_bbox(img_color, bbox, f"Z: {text} {conf:.2f}", color=(200,0,0))

# Draw tesseract (red)
for bbox, text, conf in tess_res:
    draw_bbox(img_color, bbox, f"T: {text} {conf:.2f}", color=(0,0,200))

cv2.imwrite(OUT_PATH, img_color)
print('Saved diagnostic image to', OUT_PATH)
print('Counts -> EasyOCR:', len(easy_res), 'Zones:', len(zone_res), 'Tesseract:', len(tess_res))
