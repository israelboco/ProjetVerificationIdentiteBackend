"""
Create multiple binarizations and save debug images for each, then run the existing OCR pipeline on each binary.
Usage: python tools/diag_binaries.py --input <image> --prefix <prefix>
Saves files: <prefix>_gray.png, <prefix>_otsu.png, <prefix>_adapt_mean.png, <prefix>_adapt_gauss.png, <prefix>_otsu_inv.png, etc.
Also prints counts from EasyOCR and zones.
"""
import argparse
import cv2
import numpy as np
from PIL import Image
import os
import easyocr


def save_png(img, path):
    cv2.imwrite(path, img)
    print('WROTE', path, os.path.getsize(path))


def run_on_binaries(img_path, prefix):
    img_cv = cv2.imread(img_path)
    if img_cv is None:
        print('ERROR: cannot read', img_path)
        return
    gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)
    save_png(gray, f'{prefix}_gray.png')

    # Otsu
    blur = cv2.GaussianBlur(gray, (5,5), 0)
    _, otsu = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    save_png(otsu, f'{prefix}_otsu.png')
    # Otsu invert
    otsu_inv = 255 - otsu
    save_png(otsu_inv, f'{prefix}_otsu_inv.png')

    # adaptive mean
    adapt_mean = cv2.adaptiveThreshold(gray,255,cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 25, 10)
    save_png(adapt_mean, f'{prefix}_adapt_mean.png')
    save_png(255-adapt_mean, f'{prefix}_adapt_mean_inv.png')

    # adaptive gaussian
    adapt_gauss = cv2.adaptiveThreshold(gray,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 25, 10)
    save_png(adapt_gauss, f'{prefix}_adapt_gauss.png')
    save_png(255-adapt_gauss, f'{prefix}_adapt_gauss_inv.png')

    # simple binary at low threshold (for faint text)
    _, thr60 = cv2.threshold(gray, 60, 255, cv2.THRESH_BINARY)
    save_png(thr60, f'{prefix}_thr60.png')
    save_png(255-thr60, f'{prefix}_thr60_inv.png')

    # run EasyOCR on each binary to see if detection appears
    reader = easyocr.Reader(['en'], gpu=False)
    binaries = [f for f in os.listdir('.') if f.startswith(prefix) and f.endswith('.png')]
    binaries.sort()
    for b in binaries:
        print('\n=== OCR on', b)
        img = cv2.imread(b)
        if img is None:
            print('cannot open', b)
            continue
        # convert to RGB for easyocr
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        results = reader.readtext(rgb)
        print('EasyOCR boxes:', len(results))
        # optionally print small sample
        for i,r in enumerate(results[:5]):
            print(i, r[1], 'conf', r[2])


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--input', '-i', required=True)
    p.add_argument('--prefix', '-p', default='diag')
    args = p.parse_args()
    run_on_binaries(args.input, args.prefix)
