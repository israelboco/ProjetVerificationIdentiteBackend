from pathlib import Path
import easyocr
import cv2
import numpy as np
from PIL import Image
import io
import re
import difflib
from datetime import datetime
from typing import Dict, List, Tuple, Optional
import logging
try:
    import pytesseract
    TESSERACT_AVAILABLE = True
except Exception:
    TESSERACT_AVAILABLE = False

# Configuration du logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class OCRProcessor:
    def __init__(self, languages=['fr']):
        self.reader = easyocr.Reader(languages)
        self.document_patterns = {
            'CNI_BIOMETRIQUE': {
                'keywords': ['république du bénin', "carte nationale d'identité", 'cni biométrique', 'npi'],
                'fields': ['nom', 'prénoms', 'date_naissance', 'lieu_naissance', 'sexe', 'npi', 'adresse', 'nationalité', 'date_delivrance', 'date_expiration']
            },
            'CIP': {
                'keywords': ["certificat d'identification", 'cip', 'cipr', 'document transitoire'],
                'fields': ['nom', 'prénoms', 'sexe', 'date_naissance', 'nationalité', 'adresse', 'validité']
            },
            'RAVIP': {
                'keywords': ['ravip', 'recensement administratif', 'fiche biométrique', 'enrôlement'],
                'fields': ['nom', 'prénoms', 'date_naissance', 'lieu_naissance', 'sexe', 'nationalité', 'adresse', 'profession', 'npi']
            },
            'PASSEPORT': {
                'keywords': ['passeport', 'république du bénin', 'passeport biométrique', 'autorité émettrice'],
                'fields': ['nom', 'prénoms', 'date_naissance', 'lieu_naissance', 'sexe', 'nationalité', 'numero_passeport', 'date_delivrance', 'date_expiration']
            }
        }
        # Cleanup configuration: toggle cleanup after each processed image
        # - cleanup_debug_files: if True, remove debug/variant/diagnostic files after processing
        # - cleanup_patterns: glob patterns to remove
        # - keep_last: keep the most recent N files per pattern (0 = delete all)
        self.cleanup_debug_files = True
        self.cleanup_patterns = [
            "debug_*.png",
            "variant_*_*.png",
            "variant_*.png",
            "diagnostic*.png",
            "ocr_*.log"
        ]
        self.keep_last = 0
    
    def extract_text_from_image(self, image_data: bytes) -> Tuple[Optional[Dict], Optional[str]]:
        """Extrait le texte d'une image de document d'identité"""
        try:
            # Try automated fallback trials (multiple preprocessing variants)
            best_candidate = self._run_fallback_trials(image_data)
            if not best_candidate:
                return None, "No OCR candidate produced results"

            ocr_image = best_candidate['ocr_image']
            results = best_candidate['results']
            chosen_variant = best_candidate.get('variant', 'default')

            # If Tesseract is available, execute a pass and merge (keep original tokens + unique tesseract tokens)
            if TESSERACT_AVAILABLE:
                try:
                    t_results = self._ocr_with_tesseract(ocr_image)
                    # merge: simply append tesseract tokens that are not duplicates
                    for tbbox, ttext, tconf in t_results:
                        # naive duplicate check by text
                        if ttext not in [r[1] for r in results]:
                            results.append((tbbox, ttext, tconf))
                except Exception:
                    pass

            # Formatage des résultats
            raw_text = " ".join([text for _, text, _ in results])
            cleaned_text = self._clean_text(raw_text)
            
            # Détection du type de document
            document_type = self._detect_document_type(cleaned_text)
            
            # Extraction structurée des données (essayer d'abord par proximité des labels)
            proximity_data = self._extract_by_label_proximity(results)
            if proximity_data:
                structured_data = proximity_data
            else:
                structured_data = self._extract_structured_data(cleaned_text, document_type)

            # Post-traitement (corrections spécifiques par champ)
            # Try to refine structured data using raw/cleaned text and label proximity (pass OCR tokens)
            structured_data = self._refine_structured_data(structured_data, raw_text, results)
            structured_data = self._postprocess_structured_data(structured_data)
            
            extracted_data = {
                "document_type": document_type,
                "raw_text": raw_text,
                "cleaned_text": cleaned_text,
                "structured_data": structured_data,
                "ocr_confidence": sum([conf for _, _, conf in results]) / len(results) if results else 0,
                "detailed_results": [
                    {
                        "bbox": [[float(x) for x in point] for point in bbox],
                        "text": text,
                        "confidence": float(confidence)
                    } for bbox, text, confidence in results
                ]
            }
            # also include which preprocessing variant succeeded
            extracted_data['chosen_variant'] = chosen_variant

            # Cleanup debug/variant files if requested (best-effort; failures are logged)
            if getattr(self, "cleanup_debug_files", False):
                try:
                    self._cleanup_debug_files()
                except Exception as e:
                    logger.warning(f"Cleanup failed: {e}")
                        
            return extracted_data, None
            
        except Exception as e:
            logger.error(f"Erreur OCR: {str(e)}")
            return None, f"Erreur OCR: {str(e)}"
    
    def _preprocess_image(self, image_data: bytes) -> np.ndarray:
        """Prétraitement de l'image pour améliorer l'OCR"""
        try:
            image = Image.open(io.BytesIO(image_data))
            image_np = np.array(image)
            
            # Conversion en niveaux de gris si nécessaire
            if len(image_np.shape) == 3:
                image_np = cv2.cvtColor(image_np, cv2.COLOR_RGB2GRAY)
            
            # Redimensionnement si l'image est trop grande
            height, width = image_np.shape
            if width > 1200 or height > 1600:
                scale = min(1200/width, 1600/height)
                new_width = int(width * scale)
                new_height = int(height * scale)
                image_np = cv2.resize(image_np, (new_width, new_height))
            
            # Amélioration du contraste local (CLAHE)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
            image_np = clahe.apply(image_np)

            # Réduction du bruit (préserver contours)
            image_np = cv2.bilateralFilter(image_np, d=9, sigmaColor=75, sigmaSpace=75)

            # Correction d'inclinaison (deskew)
            image_np = self._deskew_image(image_np)

            # Seuillage adaptatif pour binarisation (après corrections)
            image_np = cv2.adaptiveThreshold(
                image_np, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY, 15, 6
            )

            # Masquage des grandes zones non-textuelles (photo, QR)
            image_np = self._mask_large_blocks(image_np)

            return image_np
            
        except Exception as e:
            logger.error(f"Erreur prétraitement image: {str(e)}")
            # Fallback: retourner l'image originale en niveaux de gris
            try:
                image = Image.open(io.BytesIO(image_data))
                image_np = np.array(image)
                if len(image_np.shape) == 3:
                    image_np = cv2.cvtColor(image_np, cv2.COLOR_RGB2GRAY)
                return image_np
            except:
                raise e

    def _preprocess_images(self, image_data: bytes) -> Tuple[np.ndarray, np.ndarray]:
        """Create two images: gray_for_ocr (no heavy binarization) and binary_for_seg (for contour segmentation).
        Saves debug images `debug_gray.png`, `debug_clahe.png`, `debug_binary.png` in cwd.
        """
        image = Image.open(io.BytesIO(image_data))
        image_np = np.array(image)
        # convert to gray
        if len(image_np.shape) == 3:
            gray = cv2.cvtColor(image_np, cv2.COLOR_RGB2GRAY)
        else:
            gray = image_np.copy()

        # resize large images (to keep processing fast)
        h, w = gray.shape
        if w > 1600 or h > 2000:
            scale = min(1600/w, 2000/h)
            gray = cv2.resize(gray, (int(w*scale), int(h*scale)), interpolation=cv2.INTER_AREA)

        cv2.imwrite('debug_gray.png', gray)

        # CLAHE for OCR image (mild)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        gray_clahe = clahe.apply(gray)
        cv2.imwrite('debug_clahe.png', gray_clahe)

        # Deskew the CLAHE image
        deskewed = self._deskew_image(gray_clahe)
        cv2.imwrite('debug_deskew.png', deskewed)

        # Create a binary image for segmentation (more aggressive)
        binary = cv2.adaptiveThreshold(deskewed, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 15, 6)
        cv2.imwrite('debug_binary.png', binary)

        # For OCR, produce a 3-channel image (EasyOCR expects color or grayscale; use BGR here)
        ocr_rgb = cv2.cvtColor(deskewed, cv2.COLOR_GRAY2BGR)
        cv2.imwrite('debug_ocr_rgb.png', ocr_rgb)

        # return: ocr_rgb (BGR uint8), binary
        return ocr_rgb, binary

    def _run_fallback_trials(self, image_data: bytes) -> Optional[Dict]:
        """Run multiple preprocessing variants, run EasyOCR on each, optionally Tesseract, and pick the best by box count and avg confidence.
        Returns dict with keys: 'ocr_image', 'results', 'variant'
        """
        # build candidate variants: functions that produce (ocr_image (BGR), binary)
        def make_variant(fn_name: str):
            try:
                if fn_name == 'clahe_adapt_gauss':
                    ocr_img, binary = self._preprocess_images(image_data)
                else:
                    # load raw gray and apply specific transforms
                    image = Image.open(io.BytesIO(image_data))
                    arr = np.array(image)
                    if len(arr.shape) == 3:
                        gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
                    else:
                        gray = arr.copy()

                    if fn_name == 'otsu':
                        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                        ocr_img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
                    elif fn_name == 'adapt_mean':
                        binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 15, 6)
                        ocr_img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
                    elif fn_name == 'adapt_gauss':
                        binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 15, 6)
                        ocr_img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
                    elif fn_name == 'thr60':
                        _, binary = cv2.threshold(gray, 60, 255, cv2.THRESH_BINARY)
                        ocr_img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
                    elif fn_name == 'invert_adapt_gauss':
                        tmp = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 15, 6)
                        binary = 255 - tmp
                        ocr_img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
                    elif fn_name == 'upscale_adapt_gauss':
                        tmp = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 15, 6)
                        # upscale original for better OCR
                        h, w = gray.shape
                        scale = 2
                        big = cv2.resize(gray, (w*scale, h*scale), interpolation=cv2.INTER_CUBIC)
                        binary = cv2.adaptiveThreshold(big, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 15, 6)
                        ocr_img = cv2.cvtColor(big, cv2.COLOR_GRAY2BGR)
                    else:
                        return None

                    return {'ocr_image': ocr_img, 'binary': binary}
            except Exception:
                return None

        variants = ['clahe_adapt_gauss', 'adapt_gauss', 'adapt_mean', 'thr60', 'otsu', 'invert_adapt_gauss', 'upscale_adapt_gauss']

        best = None
        # try each variant, compute score = box_count + avg_confidence
        for v in variants:
            cand = make_variant(v)
            if not cand:
                continue
            ocr_img = cand['ocr_image']
            # run easyocr
            try:
                res = self.reader.readtext(ocr_img)
            except Exception:
                res = []

            box_count = len(res)
            avg_conf = (sum([c for _, _, c in res]) / box_count) if box_count else 0
            score = box_count + avg_conf

            # save debug images with variant name
            try:
                vn = v.replace('/', '_')
                # write binary if present
                if 'binary' in cand and cand['binary'] is not None:
                    cv2.imwrite(f'variant_{vn}_binary.png', cand['binary'])
                cv2.imwrite(f'variant_{vn}_ocr.png', ocr_img)
            except Exception:
                pass

            if best is None or score > best['score']:
                best = {'score': score, 'variant': v, 'ocr_image': ocr_img, 'results': res}

        return best
    
    def _clean_text(self, text: str) -> str:
        """Nettoie et normalise le texte extrait"""
        # Suppression des caractères spéciaux non désirés
        text = re.sub(r"[^\w\sàâäéèêëîïôöùûüçÀÂÄÉÈÊËÎÏÔÖÙÛÜÇ'.,-]", ' ', text)

        # Normalisation des espaces
        text = re.sub(r'\s+', ' ', text).strip()

        # Correction des erreurs courantes
        corrections = {
            'républiique': 'république',
            'bénin': 'bénin',
            'identité': 'identité',
            'nationaie': 'nationale',
            "de identité": "d'identité"
        }

        for wrong, correct in corrections.items():
            text = text.replace(wrong, correct)

        # Ne pas forcer en minuscules: garder casse pour l'extraction (les regex sont insensibles)
        return text

    def _deskew_image(self, gray: np.ndarray) -> np.ndarray:
        """Estimate and correct skew angle using edges / minAreaRect"""
        try:
            # On travaille sur une version lissée pour éviter faux contours
            blur = cv2.GaussianBlur(gray, (5,5), 0)
            edges = cv2.Canny(blur, 50, 150)
            coords = np.column_stack(np.where(edges > 0))
            if coords.shape[0] < 10:
                return gray

            rect = cv2.minAreaRect(coords)
            angle = rect[-1]
            if angle < -45:
                angle = 90 + angle

            # Rotation
            (h, w) = gray.shape
            center = (w // 2, h // 2)
            M = cv2.getRotationMatrix2D(center, angle, 1.0)
            rotated = cv2.warpAffine(gray, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
            return rotated
        except Exception:
            return gray

    def _extract_text_by_zones(self, image: np.ndarray) -> List[Tuple[List[Tuple[int,int]], str, float]]:
        """Detect text-like zones and run OCR per zone. Returns list of (bbox, text, conf).
        Simple approach: morphological ops -> contours -> crop -> OCR.
        """
        try:
            img = image.copy()
            # Ensure binary
            if img.dtype != np.uint8:
                img = img.astype(np.uint8)

            # Use morphological operations to join text components
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 3))
            morph = cv2.morphologyEx(255 - img, cv2.MORPH_CLOSE, kernel)
            contours, _ = cv2.findContours(morph, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            h, w = img.shape
            zone_results = []
            for cnt in contours:
                x, y, cw, ch = cv2.boundingRect(cnt)
                area = cw * ch
                if area < 1000 or cw < 0.1 * w:  # ignore tiny boxes; allow narrow but tall
                    continue
                # expand a bit
                pad_x = int(0.02 * w)
                pad_y = int(0.01 * h)
                x0 = max(0, x - pad_x)
                y0 = max(0, y - pad_y)
                x1 = min(w, x + cw + pad_x)
                y1 = min(h, y + ch + pad_y)
                crop = img[y0:y1, x0:x1]
                # upscale small crops
                chh, cww = crop.shape
                target_h = 128
                if chh < target_h:
                    scale = target_h / chh
                    crop = cv2.resize(crop, (int(cww * scale), int(chh * scale)), interpolation=cv2.INTER_CUBIC)

                # run OCR on crop
                res = self.reader.readtext(crop)
                if not res:
                    continue
                # Map bbox coords back (approx) and gather text
                text = " ".join([t for _, t, _ in res])
                conf = sum([c for _, _, c in res]) / len(res)
                bbox = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
                zone_results.append((bbox, text, conf))

            # Flatten zone_results to match reader.readtext output shape (bbox,text,conf)
            formatted = [ (bbox, text, conf) for bbox, text, conf in zone_results ]
            return formatted
        except Exception:
            return []

    def _ocr_with_tesseract(self, image: np.ndarray) -> List[Tuple[List[Tuple[int,int]], str, float]]:
        """Run pytesseract to obtain text boxes and confidences in a compatible format.
        Returns list of (bbox, text, conf)
        """
        try:
            # pytesseract expects RGB or PIL image
            if len(image.shape) == 2:
                pil = Image.fromarray(image)
            else:
                pil = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

            data = pytesseract.image_to_data(pil, output_type=pytesseract.Output.DICT, lang='fra')
            n = len(data['level'])
            out = []
            for i in range(n):
                text = data['text'][i].strip()
                if not text:
                    continue
                x = int(data['left'][i])
                y = int(data['top'][i])
                w = int(data['width'][i])
                h = int(data['height'][i])
                conf = float(data['conf'][i]) if data['conf'][i] not in ('-1','', None) else 0.0
                bbox = [[x,y],[x+w,y],[x+w,y+h],[x,y+h]]
                out.append((bbox, text, conf/100.0 if conf>1 else conf))
            return out
        except Exception:
            return []

    def _detect_document_type(self, text: str) -> str:
        """Détecte le type de document basé sur les mots-clés; utilise fuzzy matching pour tolérer erreurs OCR"""
        text_lower = text.lower()
        # Score-based fuzzy matching
        best_type = None
        best_score = 0.0
        for doc_type, patterns in self.document_patterns.items():
            keywords = patterns.get('keywords', [])
            score = 0.0
            for kw in keywords:
                kwl = kw.lower()
                if kwl in text_lower:
                    score += 1.0
                else:
                    # fuzzy ratio on short strings
                    # find close matches in text (use difflib)
                    matches = difflib.get_close_matches(kwl, [text_lower], n=1, cutoff=0.6)
                    if matches:
                        score += 0.7
            if score > best_score:
                best_score = score
                best_type = doc_type

        if best_score >= 0.7:
            logger.info(f"Document détecté (fuzzy): {best_type} (score={best_score})")
            return best_type

        logger.warning("Type de document non reconnu")
        return "DOCUMENT_NON_RECONNU"

    def _mask_large_blocks(self, binary_img: np.ndarray) -> np.ndarray:
        """Detect large rectangular regions (photo, QR) and mask them to avoid polluting OCR."""
        try:
            img = binary_img.copy()
            h, w = img.shape
            contours, _ = cv2.findContours(255 - img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            mask = np.ones_like(img) * 255
            area_thresh = 0.06 * (w * h)  # zones plus grandes que 6% de la surface
            for cnt in contours:
                x, y, cw, ch = cv2.boundingRect(cnt)
                area = cw * ch
                if area > area_thresh and (cw > 0.18*w or ch > 0.18*h):
                    # Mask the region (fill with white)
                    cv2.rectangle(mask, (x, y), (x + cw, y + ch), 0, -1)

            # Apply mask: keep text where mask==255
            res = cv2.bitwise_and(img, img, mask=mask)
            return res
        except Exception:
            return binary_img

    def _postprocess_structured_data(self, data: Dict) -> Dict:
        """Apply simple normalizations and corrections per field (dates, numeric OCR confusions)
        This helps with common OCR confusions like O/0, I/1, S/5 in numeric fields and normalizing dates.
        """
        def fix_numbers(s: str) -> str:
            if not s:
                return s
            s = s.strip()
            # Typical OCR substitutions
            s = s.replace('O', '0').replace('o', '0')
            s = s.replace('I', '1').replace('l', '1')
            s = s.replace('S', '5').replace('s', '5')
            s = re.sub(r'[^0-9\-\/]', '', s)
            return s

        def normalize_date(s: str) -> Optional[str]:
            if not s:
                return None
            s = s.strip()
            # try common formats
            patterns = ['%d/%m/%Y', '%d-%m-%Y', '%d %m %Y', '%d %b %Y', '%d %B %Y']
            # ensure hyphen is not interpreted as a range inside the character class
            s_clean = re.sub(r'[^0-9/\-A-Za-z ]', ' ', s)
            for p in patterns:
                try:
                    dt = datetime.strptime(s_clean, p)
                    return dt.strftime('%Y-%m-%d')
                except Exception:
                    continue
            # fallback: try to extract dd mm yyyy with regex
            m = re.search(r'(\d{2})[\/\-\s](\d{2})[\/\-\s](\d{4})', s)
            if m:
                try:
                    dt = datetime.strptime(m.group(0), '%d/%m/%Y')
                    return dt.strftime('%Y-%m-%d')
                except Exception:
                    pass
            return s

        for k, v in list(data.items()):
            if v is None:
                continue
            # NPI, passport numbers -> keep digits and uppercase
            if any(sub in k for sub in ['npi', 'numero', 'numero_passeport']):
                data[k] = fix_numbers(v).upper()
            # dates
            elif 'date' in k or 'naissance' in k or 'delivrance' in k or 'expiration' in k:
                data[k] = normalize_date(v)
            else:
                # generic cleanup: collapse spaces, trim
                data[k] = re.sub(r'\s+', ' ', v).strip()

        return data

    def _extract_by_label_proximity(self, ocr_results: List[Tuple[List[Tuple[int,int]], str, float]]) -> Dict:
        """Try to find labels like 'Nom', 'Prénom', 'Date de naissance', 'NPI' and extract nearby text.
        ocr_results: list of (bbox, text, conf) where bbox is either list of points or similar.
        Returns a dict with keys found or empty dict.
        """
        try:
            # Normalize results into rectangles with center points
            tokens = []
            for bbox, text, conf in ocr_results:
                # bbox may be list of 4 points or a flat list; handle common shapes
                try:
                    if isinstance(bbox, list) and len(bbox) >= 2 and isinstance(bbox[0], (list, tuple)):
                        xs = [int(pt[0]) for pt in bbox]
                        ys = [int(pt[1]) for pt in bbox]
                        x0, x1 = min(xs), max(xs)
                        y0, y1 = min(ys), max(ys)
                    else:
                        x0, y0 = bbox[0]
                        x1, y1 = bbox[2]
                except Exception:
                    # fallback: try to parse as flat list
                    try:
                        x0, y0, x1, y1 = bbox
                    except Exception:
                        continue
                cx = (x0 + x1) // 2
                cy = (y0 + y1) // 2
                tokens.append({'box': (x0, y0, x1, y1), 'cx': cx, 'cy': cy, 'text': text.strip(), 'conf': conf})

            if not tokens:
                return {}

            # Candidate labels (lowercase, variants)
            label_map = {
                'nom': ['nom'],
                'prenoms': ['prénom', 'prenom', 'prénoms', 'prénom(s)'],
                'date_naissance': ['date de naissance', 'naissance', 'dob', 'date naissance'],
                'npi': ['npi', 'numéro personnel', 'numéro', 'numero']
            }

            found = {}
            # For each token that seems like a label, find nearest token to the right (cx greater) on same horizontal band
            for t in tokens:
                text_l = t['text'].lower()
                for field, variants in label_map.items():
                    for v in variants:
                        if v in text_l:
                            # find candidate tokens to the right within vertical proximity
                            candid = [u for u in tokens if u['cx'] > t['cx'] and abs(u['cy'] - t['cy']) < 40]
                            if not candid:
                                # try below
                                candid = [u for u in tokens if u['cy'] > t['cy'] and abs(u['cx'] - t['cx']) < 120]
                            if candid:
                                # choose highest confidence among candidates
                                best = max(candid, key=lambda x: x['conf'] if x.get('conf') else 0)
                                found[field] = best['text']
                            else:
                                # maybe label and value are on same token (e.g. 'Nom: BOCO')
                                m = re.search(r"[:\-]\s*(.+)$", t['text'])
                                if m:
                                    found[field] = m.group(1).strip()
            return found
        except Exception:
            return {}
    
    def _detect_document_type(self, text: str) -> str:
        """Détecte le type de document basé sur les mots-clés"""
        text_lower = text.lower()
        
        for doc_type, patterns in self.document_patterns.items():
            for keyword in patterns['keywords']:
                if keyword.lower() in text_lower:
                    logger.info(f"Document détecté: {doc_type}")
                    return doc_type
        
        logger.warning("Type de document non reconnu")
        return "DOCUMENT_NON_RECONNU"
    
    def _extract_structured_data(self, text: str, document_type: str) -> Dict:
        """Extrait les données structurées selon le type de document"""
        extracted_data = {}
        
        if document_type == "DOCUMENT_NON_RECONNU":
            return self._extract_generic_data(text)
        
        # Extraction spécifique selon le type de document
        if document_type == "CNI_BIOMETRIQUE":
            extracted_data = self._extract_cni_data(text)
        elif document_type == "CIP":
            extracted_data = self._extract_cip_data(text)
        elif document_type == "RAVIP":
            extracted_data = self._extract_ravip_data(text)
        elif document_type == "PASSEPORT":
            extracted_data = self._extract_passeport_data(text)
        
        return extracted_data
    
    def _extract_generic_data(self, text: str) -> Dict:
        """Extraction générique pour documents non reconnus"""
        patterns = {
            'nom': r'(?:nom|name)[:\s]*([A-ZÀÂÄÉÈÊËÎÏÔÖÙÛÜÇ\s\-]+)',
            'prenom': r'(?:prénom|prenom|prenoms|firstname)[:\s]*([A-ZÀÂÄÉÈÊËÎÏÔÖÙÛÜÇ\s\-]+)',
            'date_naissance': r'(?:naissance|birth|dob)[:\s]*(\d{2}[\/\-]\d{2}[\/\-]\d{4})',
            'npi': r'(?:npi|numéro personnel|identification)[:\s]*([A-Z0-9\-\s]+)',
        }
        
        return self._extract_with_patterns(text, patterns)
    
    def _extract_cni_data(self, text: str) -> Dict:
        """Extraction spécifique pour CNI Biométrique"""
        patterns = {
            'nom': r'(?:nom|name)[:\s]*([A-ZÀÂÄÉÈÊËÎÏÔÖÙÛÜÇ\s\-]+)',
            'prenoms': r'(?:prénom|prenom|prenoms|firstname)[:\s]*([A-ZÀÂÄÉÈÊËÎÏÔÖÙÛÜÇ\s\-]+)',
            'date_naissance': r'(?:naissance|birth|dob)[:\s]*(\d{2}[\/\-]\d{2}[\/\-]\d{4})',
            'lieu_naissance': r'(?:lieu.*naissance|birthplace)[:\s]*([A-ZÀÂÄÉÈÊËÎÏÔÖÙÛÜÇ\s\-]+)',
            'sexe': r'(?:sexe|gender)[:\s]*([MF])',
            'npi': r'(?:npi|numéro personnel)[:\s]*([A-Z0-9\-\s]+)',
            'adresse': r'(?:adresse|address|commune)[:\s]*([A-ZÀÂÄÉÈÊËÎÏÔÖÙÛÜÇ0-9\s\-\.,]+)',
            'nationalité': r'(?:nationalité|nationality)[:\s]*([A-ZÀÂÄÉÈÊËÎÏÔÖÙÛÜÇ\s]+)',
            'date_delivrance': r'(?:délivrance|delivery|date)[:\s]*(\d{2}[\/\-]\d{2}[\/\-]\d{4})',
            'date_expiration': r'(?:expiration|expiry|valid until)[:\s]*(\d{2}[\/\-]\d{2}[\/\-]\d{4})'
        }
        
        return self._extract_with_patterns(text, patterns)
    
    def _extract_cip_data(self, text: str) -> Dict:
        """Extraction spécifique pour CIP"""
        patterns = {
            'nom': r'(?:nom|name)[:\s]*([A-ZÀÂÄÉÈÊËÎÏÔÖÙÛÜÇ\s\-]+)',
            'prenoms': r'(?:prénom|prenom|prenoms|firstname)[:\s]*([A-ZÀÂÄÉÈÊËÎÏÔÖÙÛÜÇ\s\-]+)',
            'sexe': r'(?:sexe|gender)[:\s]*([MF])',
            'date_naissance': r'(?:naissance|birth|dob)[:\s]*(\d{2}[\/\-]\d{2}[\/\-]\d{4})',
            'nationalité': r'(?:nationalité|nationality)[:\s]*([A-ZÀÂÄÉÈÊËÎÏÔÖÙÛÜÇ\s]+)',
            'adresse': r'(?:adresse|address|commune)[:\s]*([A-ZÀÂÄÉÈÊËÎÏÔÖÙÛÜÇ0-9\s\-\.,]+)',
            'date_delivrance': r'(?:délivrance|delivery|date)[:\s]*(\d{2}[\/\-]\d{2}[\/\-]\d{4})',
            'validité': r'(?:validité|validity|valid until)[:\s]*(\d{2}[\/\-]\d{2}[\/\-]\d{4})'
        }
        
        return self._extract_with_patterns(text, patterns)
    
    def _extract_ravip_data(self, text: str) -> Dict:
        """Extraction spécifique pour RAVIP"""
        patterns = {
            'nom': r'(?:nom|name)[:\s]*([A-ZÀÂÄÉÈÊËÎÏÔÖÙÛÜÇ\s\-]+)',
            'prenoms': r'(?:prénom|prenom|prenoms|firstname)[:\s]*([A-ZÀÂÄÉÈÊËÎÏÔÖÙÛÜÇ\s\-]+)',
            'date_naissance': r'(?:naissance|birth|dob)[:\s]*(\d{2}[\/\-]\d{2}[\/\-]\d{4})',
            'lieu_naissance': r'(?:lieu.*naissance|birthplace)[:\s]*([A-ZÀÂÄÉÈÊËÎÏÔÖÙÛÜÇ\s\-]+)',
            'sexe': r'(?:sexe|gender)[:\s]*([MF])',
            'nationalité': r'(?:nationalité|nationality)[:\s]*([A-ZÀÂÄÉÈÊËÎÏÔÖÙÛÜÇ\s]+)',
            'adresse': r'(?:adresse|address|domicile)[:\s]*([A-ZÀÂÄÉÈÊËÎÏÔÖÙÛÜÇ0-9\s\-\.,]+)',
            'profession': r'(?:profession|job|occupation)[:\s]*([A-ZÀÂÄÉÈÊËÎÏÔÖÙÛÜÇ\s\-]+)',
            'npi': r'(?:npi|numéro.*identification)[:\s]*([A-Z0-9\-\s]+)'
        }
        
        return self._extract_with_patterns(text, patterns)
    
    def _extract_passeport_data(self, text: str) -> Dict:
        """Extraction spécifique pour Passeport"""
        patterns = {
            'nom': r'(?:nom|name|surname)[:\s]*([A-ZÀÂÄÉÈÊËÎÏÔÖÙÛÜÇ\s\-]+)',
            'prenoms': r'(?:prénom|prenom|prenoms|given names)[:\s]*([A-ZÀÂÄÉÈÊËÎÏÔÖÙÛÜÇ\s\-]+)',
            'date_naissance': r'(?:naissance|birth|date of birth|dob)[:\s]*(\d{2}[\/\-]\d{2}[\/\-]\d{4})',
            'lieu_naissance': r'(?:lieu.*naissance|place of birth)[:\s]*([A-ZÀÂÄÉÈÊËÎÏÔÖÙÛÜÇ\s\-]+)',
            'sexe': r'(?:sexe|gender|sex)[:\s]*([MF])',
            'nationalité': r'(?:nationalité|nationality)[:\s]*([A-ZÀÂÄÉÈÊËÎÏÔÖÙÛÜÇ\s]+)',
            'numero_passeport': r'(?:passeport|passport|n°)[:\s]*([A-Z0-9\-\s]+)',
            'date_delivrance': r'(?:délivrance|date of issue)[:\s]*(\d{2}[\/\-]\d{2}[\/\-]\d{4})',
            'date_expiration': r'(?:expiration|date of expiry)[:\s]*(\d{2}[\/\-]\d{2}[\/\-]\d{4})',
            'autorite_emettrice': r'(?:autorité|authority|émettrice)[:\s]*([A-ZÀÂÄÉÈÊËÎÏÔÖÙÛÜÇ\s\-]+)'
        }
        
        return self._extract_with_patterns(text, patterns)
    
    def _extract_with_patterns(self, text: str, patterns: Dict) -> Dict:
        """Extrait les données en utilisant des motifs regex"""
        extracted = {}
        
        for field, pattern in patterns.items():
            try:
                match = re.search(pattern, text, re.IGNORECASE)
                if match:
                    extracted[field] = match.group(1).strip()
                else:
                    extracted[field] = None
            except Exception as e:
                logger.warning(f"Erreur extraction champ {field}: {str(e)}")
                extracted[field] = None
        
        return extracted

    def _refine_structured_data(self, structured: Dict, raw_text: str, ocr_results: Optional[List[Tuple[List[Tuple[int,int]], str, float]]] = None) -> Dict:
        """Refine fields using label-aware parsing on raw_text and heuristics.
        Fixes common issues: concatenated phone numbers with NPI, mis-assigned place/date, split Nom/Prénoms.
        """
        text = raw_text or ""
        txt = text.replace('\n', ' ').replace('\r', ' ')

        # Helper: find label value after a label token in raw text (fallback)
        def find_after(label_variants):
            for lab in label_variants:
                m = re.search(rf"{re.escape(lab)}\s*[:\-]?\s*([A-Z0-9ÀÂÄÉÈÊËÎÏÔÖÙÛÜÇ\w\s\'\-\+\.,]+)", txt, re.IGNORECASE)
                if m:
                    return m.group(1).strip()
            return None

        # Build OCR token index if available for bbox-proximity extraction
        tokens = []
        if ocr_results:
            for bbox, text, conf in ocr_results:
                try:
                    if isinstance(bbox, list) and len(bbox) >= 2 and isinstance(bbox[0], (list, tuple)):
                        xs = [int(pt[0]) for pt in bbox]
                        ys = [int(pt[1]) for pt in bbox]
                        x0, x1 = min(xs), max(xs)
                        y0, y1 = min(ys), max(ys)
                    else:
                        x0, y0 = bbox[0]
                        x1, y1 = bbox[2]
                except Exception:
                    try:
                        x0, y0, x1, y1 = bbox
                    except Exception:
                        continue
                cx = (x0 + x1) // 2
                cy = (y0 + y1) // 2
                tokens.append({'box': (x0, y0, x1, y1), 'cx': cx, 'cy': cy, 'text': text.strip(), 'conf': conf})

        # small blacklist of label-like tokens that should not be appended as place names
        blacklist = set([
            'TITULAIRE', 'TITULAIRE:', 'NOM', 'PRENOM', 'PRENOMS', 'DATE', 'DATE:',
            'NUMERO', 'NUMÉRO', 'N°', 'NPI', 'NATIONALITE', 'NATIONALITÉ', 'ADRESSE', 'TEL', 'TÉL'
        ])

        # Helper: truncate at whole-word stop tokens
        def truncate_at_stops(value: str, stops: List[str]) -> str:
            if not value:
                return value
            for s in stops:
                m = re.search(r"\b" + re.escape(s) + r"\b", value, flags=re.I)
                if m:
                    return value[:m.start()].strip()
            return value.strip()

        out = dict(structured) if structured else {}

        # NPI: prefer label extraction; keep digits, prefer sequences of 8+ digits
        npi_val = out.get('npi') or None
        npi_label = find_after(['numéro personnel d\'identification', 'numéro personnel d identification', 'numéro personnel', 'npi', 'numéro', 'numero'])
        if npi_label:
            # extract longest contiguous digits substring
            digits = re.findall(r"\d{6,}", npi_label.replace(' ', ''))
            if digits:
                out['npi'] = digits[0]
        elif npi_val:
            # sanitize existing: remove non-digits, remove leading country code if phone-like
            clean = re.sub(r'[^0-9]', '', npi_val)
            # sometimes phone and npi concatenated; prefer the longer all-digit group
            groups = re.findall(r'(\d{6,})', clean)
            if groups:
                out['npi'] = groups[0]
            else:
                out['npi'] = clean

        # small helper to clean label tokens from captured values
        def clean_label_value(s: str) -> str:
            if not s:
                return s
            s = s.strip()
            # remove common label words that may be part of the capture
            s = re.sub(r'(?i)\b(prénom|prénoms|prénom\(s\)|nom|numéro|npi|numéro personnel|numéro personnel d\'identification|numero|telephone|téléphone|tel|adresse)\b[:\s\-]*', '', s)
            # remove stray colons, slashes and multiple spaces
            s = re.sub(r'[:\-/]+', ' ', s)
            s = re.sub(r'\s+', ' ', s).strip()
            return s

        # Nom / Prenoms: try to parse 'Nom : <LAST>' and 'Prénom(s) : <FIRSTS>'
        nom_label = find_after(['nom', 'nom :', 'nom:'])
        prenoms_label = find_after(['prénom', 'prénoms', "prénom(s)", 'prénom(s)'])
        # if both found, prefer label values (cleaned)
        if nom_label:
            cleaned = clean_label_value(nom_label)
            out['nom'] = cleaned
        if prenoms_label:
            cleaned = clean_label_value(prenoms_label)
            out['prenoms'] = cleaned

        # If prenoms missing but structured had same as nom, try split: if nom contains multiple words, assume last is given name
        if not out.get('prenoms') and out.get('nom'):
            parts = out['nom'].split()
            if len(parts) >= 2:
                # heuristic: if all caps or contains accented uppercase, assume format 'NOM PRENOMS' and split
                if out['nom'].upper() == out['nom'] or any(ch.isupper() for ch in out['nom']):
                    out['prenoms'] = ' '.join(parts[1:])
                    out['nom'] = parts[0]

        # Lieu de naissance: capture place if present
        # Lieu de naissance: prefer bbox-proximity extraction if tokens available
        def find_label_token(label_variants):
            if not tokens:
                return None
            for tok in tokens:
                t_l = tok['text'].lower()
                for lab in label_variants:
                    if re.search(r"\b" + re.escape(lab) + r"\b", t_l, flags=re.I):
                        return tok
            return None

        def get_value_near_label(label_variants, direction='right', max_dx=300, max_dy=60):
            # direction: 'right' or 'below'
            lab_tok = find_label_token(label_variants)
            if not lab_tok:
                return None
            # find nearby tokens
            if direction == 'right':
                cand = [u for u in tokens if u['cx'] > lab_tok['cx'] and abs(u['cy'] - lab_tok['cy']) < max_dy and (u['cx'] - lab_tok['cx']) < max_dx]
            else:
                cand = [u for u in tokens if u['cy'] > lab_tok['cy'] and abs(u['cx'] - lab_tok['cx']) < max_dx and (u['cy'] - lab_tok['cy']) < (max_dy*3)]
            if cand:
                best = max(cand, key=lambda x: x.get('conf', 0))
                return best['text']
            # same label token may contain 'Label: value'
            m = re.search(r"[:\-]\s*(.+)$", lab_tok['text'])
            if m:
                return m.group(1).strip()
            return None

        def assemble_adjacent_text(label_variants, direction='right', max_items=6, max_dx=600, max_dy=80):
            lab_tok = find_label_token(label_variants)
            if not lab_tok or not tokens:
                return None
            # collect tokens in reading order to the right/below
            if direction == 'right':
                # prefer tokens to the right on roughly the same line, but skip phone-like tokens
                def is_phone_like(s):
                    if s is None:
                        return False
                    s2 = re.sub(r"\D", "", s)
                    return len(s2) >= 8 or '+' in s

                seq_candidates = [u for u in tokens if u['cx'] >= lab_tok['cx'] and abs(u['cy'] - lab_tok['cy']) < max_dy*2]
                # exclude tokens that look like phone numbers or match already-detected tel
                tel_val = structured.get('tel')
                seq = sorted([u for u in seq_candidates if not is_phone_like(u.get('text')) and (not tel_val or u.get('text').strip() not in tel_val)], key=lambda x: (x['cy'], x['cx']))
            else:
                seq = sorted([u for u in tokens if u['cy'] >= lab_tok['cy'] and abs(u['cx'] - lab_tok['cx']) < max_dx], key=lambda x: (x['cy'], x['cx']))
            if not seq:
                return None
            # take up to max_items tokens after the label token
            out_tokens = []
            started = False
            for u in seq:
                if not started and (u['cx'] == lab_tok['cx'] and u['cy'] == lab_tok['cy']):
                    started = True
                    continue
                # accept first max_items tokens not equal to label
                if len(out_tokens) >= max_items:
                    break
                # skip tokens that are clearly dates or phone numbers
                if re.search(r"\d{1,2}\s+(?:janvier|février|fevrier|mars|avril|mai|juin|juillet|août|aout|septembre|octobre|novembre|décembre|decembre)\b", u['text'], flags=re.I):
                    break
                if re.search(r"[0-9]{4}|\d{2}[\-/]\d{2}[\-/]\d{4}", u['text']):
                    break
                if re.search(r"\+?\d{6,}", u['text']):
                    break
                # allow address-specific tokens (Com., Comm., Qt., Lieu) to be included, but stop on stronger labels
                if re.search(r"\b(?:nationalité|nationalite|tel|tél|telephone|numéro|numero|date|n°|passeport|autorité)\b", u['text'], flags=re.I):
                    break
                # include typical separators like 'Com.', 'Comm.', 'Qt.', 'Lieu', ':' as part of address
                out_tokens.append(u['text'])
            if not out_tokens:
                return None
            return ' '.join(out_tokens).strip()

        def assemble_adjacent_digits(label_variants, direction='right', max_items=6):
            lab_tok = find_label_token(label_variants)
            if not lab_tok or not tokens:
                return None
            cand = [u for u in tokens if (u['cx'] > lab_tok['cx'] and abs(u['cy'] - lab_tok['cy']) < 80) or (u['cy'] > lab_tok['cy'] and abs(u['cx'] - lab_tok['cx']) < 120)]
            cand = sorted(cand, key=lambda x: (x['cy'], x['cx']))
            digits = ''
            for u in cand[:max_items]:
                d = re.sub(r'[^0-9+]', '', u['text'])
                if not d:
                    continue
                digits += d
                if len(digits) >= 8:
                    break
            return digits if digits else None

        lieu_val = None
        # try proximity first but require explicit 'lieu de naissance' to avoid misassigning address
        lieu_val = get_value_near_label(['lieu de naissance', 'lieu naissance'])
        if not lieu_val:
            lieu_val = find_after(['lieu de naissance', 'lieu naissance'])
        if lieu_val:
            cleaned_lieu = clean_label_value(lieu_val)
            stops = ['nationalité','nationalite','numéro','numero','adresse','téléphone','telephone','tel']
            cleaned_lieu = truncate_at_stops(cleaned_lieu, stops)
            cleaned_lieu = re.sub(r'\+?\d[\d\s\-]{5,}$', '', cleaned_lieu).strip()
            cleaned_lieu = re.sub(r'\s+', ' ', cleaned_lieu).strip()
            # If cleaned_lieu looks truncated (e.g. 'Com' or very short), try to append adjacent tokens
            try:
                lab_tok = find_label_token(['lieu de naissance', 'lieu naissance'])
                if lab_tok and (len(cleaned_lieu) <= 4 or re.match(r'^com\.?$', cleaned_lieu, flags=re.I)):
                    # look for nearest alphabetic tokens to the right or below (wider tolerances)
                    neigh = [u for u in tokens if u is not lab_tok]
                    right_cands = [u for u in neigh if u['cx'] > lab_tok['cx'] and abs(u['cy'] - lab_tok['cy']) < 120 and (u['cx'] - lab_tok['cx']) < 600]
                    below_cands = [u for u in neigh if u['cy'] > lab_tok['cy'] and abs(u['cx'] - lab_tok['cx']) < 300 and (u['cy'] - lab_tok['cy']) < 240]
                    combined = []
                    # pick up to 2 alphabetic tokens (avoid dates/numbers)
                    # small blacklist of label-like tokens that should not be appended as place names
                    blacklist = set(['TITULAIRE', 'TITULAIRE:', 'NOM', 'PRENOM', 'PRENOMS', 'DATE', 'DATE:', 'NUMERO', 'NUMÉRO', 'N°', 'NPI', 'NATIONALITE', 'NATIONALITÉ'])
                    for cands in (right_cands, below_cands):
                        if not cands:
                            continue
                        for c in sorted(cands, key=lambda z: (z['cy'], z['cx'])):
                            ct = c['text'].strip()
                            # skip tokens that are labels or contain colons (likely 'Date de naissance :')
                            if ':' in ct or re.search(r"\b(date|naissance|nom|pr[eé]nom|nationalit|tel|adresse|num[eé]ro|n°)\b", ct, flags=re.I):
                                continue
                            letters = len(re.findall(r"[A-Za-zÀ-ÿ]", ct))
                            digits = len(re.findall(r"[0-9]", ct))
                            compact = re.sub(r'\W', '', ct)
                            # require alphabetic-heavy token, avoid dates/years
                            if letters >= 2 and digits == 0 and len(compact) >= 3:
                                if ct.strip().upper() in blacklist:
                                    continue
                                combined.append(ct)
                                if len(combined) >= 2:
                                    break
                        if combined:
                            break
                    if combined:
                        cleaned_lieu = (cleaned_lieu + ' ' + ' '.join(combined)).strip()
            except Exception:
                pass

            out['lieu_naissance'] = cleaned_lieu

    # Nationalité: prefer proximity and strict alphabetic short token
        nat_val = None
        nat_val = get_value_near_label(['nationalité', 'nationalite', 'nationality'])
        if not nat_val:
            nat_val = find_after(['nationalité', 'nationalite', 'nationality'])
        if nat_val:
            cand = clean_label_value(nat_val)
            words = [w for w in re.split(r'\s+', cand) if re.search(r"[A-Za-zÀ-ÿ]", w)]
            cand_short = ' '.join(words[:3]).strip()
            # accept only if mostly alphabetic
            if re.match(r"^[A-Za-zÀ-ÿ\s\-]{2,60}$", cand_short):
                # remove trailing small French prepositions/artifacts aggressively
                cand_short = re.sub(r"(\b(?:de|du|la|le|des|d'|de la|de l')\b\s*)+$", '', cand_short, flags=re.I).strip()
                if cand_short and len(cand_short) >= 2:
                    out['nationalité'] = cand_short

        # Téléphone: prefer explicit +229 near 'tel' label, otherwise assemble adjacent digit tokens near Tel label
        tel_val = None
        tel_val = assemble_adjacent_digits(['téléphone','telephone','tel','numéro de téléphone','numero de telephone'])
        if not tel_val:
            # fallback global search for +229
            m = re.search(r'(\+\s?229[\s\-]?\d{6,12})', txt)
            if m:
                tel_val = re.sub(r'\s+', '', m.group(1))
        if not tel_val:
            # fallback: first 8-12 digit sequence not equal to npi
            m2 = re.search(r'\b(\d{8,12})\b', txt)
            if m2:
                cand = m2.group(1)
                if not out.get('npi') or cand != out.get('npi'):
                    tel_val = cand
        if tel_val:
            candidate_tel = re.sub(r'[^0-9+]', '', tel_val)
            # prefer full numbers of reasonable length
            digits_only = re.sub(r'[^0-9]', '', candidate_tel)
            if len(digits_only) >= 8:
                # If number is 8 digits and looks local, try to add +229 when document is Benin or raw text contains +229
                if len(digits_only) == 8 and not candidate_tel.startswith('+'):
                    if re.search(r'\+?229', txt) or re.search(r'benin', txt, flags=re.I) or (out.get('nationalité') and re.search(r'benin', out.get('nationalité'), flags=re.I)):
                        out['tel'] = '+229' + digits_only
                    else:
                        out['tel'] = candidate_tel
                else:
                    out['tel'] = candidate_tel

        # Adresse: assemble multiple adjacent tokens after 'Adresse' label for a fuller address
        addr_val = None
        addr_val = assemble_adjacent_text(['adresse', 'address', 'domicile'], direction='right', max_items=8)
        if not addr_val:
            addr_val = find_after(['adresse', 'address', 'domicile'])
        if addr_val:
            addr = clean_label_value(addr_val)
            addr = truncate_at_stops(addr, ['tel', 'tél', 'telephone', 'nationalité', 'nationalite', 'date', 'n°', 'numéro', 'numero'])
            out['adresse'] = re.sub(r'\s+', ' ', addr).strip()

        # Attempt to extract finer place parts: arrondissement, quartier, ville/commune
        # Expanded gazetteer of Benin communes/cities (non-exhaustive)
        gazetteer = [
            'COTONOU','PORTO-NOVO','PARAKOU','ABOMEY','BOHICON','DASSA-ZOUME','NIKKI','KANDI','OUIDAH','SAVALOU',
            'BASSILA','COME','GANVIE','OUEGBO','POKOU','SOKODE','COVE','SEGBE','SAVASSE','KETOU'
        ]
        # Normalize tokens for matching
        def find_gazetteer_nearby():
            if not tokens:
                return None
            for tok in sorted(tokens, key=lambda x: (x['cy'], x['cx'])):
                rawtok = tok['text'].strip()
                txtt = re.sub(r'[^A-Za-zÀ-ÿ\-]', '', rawtok).upper()
                # prefer all-caps tokens and reasonably long tokens
                for city in gazetteer:
                    if len(txtt) >= 4 and (txtt == city or city.replace('-', ' ') in txtt or (txtt.isupper() and difflib.SequenceMatcher(None, city, txtt).ratio() > 0.85)):
                        return city
            # fallback: search raw text
            for city in gazetteer:
                if re.search(r"\b" + re.escape(city.split('-')[0]) + r"\b", txt, flags=re.I):
                    return city
            return None

        found_city = find_gazetteer_nearby()
        if found_city:
            # append city to adresse if available, otherwise set ville temporarily
            if out.get('adresse'):
                out['adresse'] = out['adresse'] + ', ' + found_city
            else:
                out['adresse'] = found_city

        # Try to extract quartier/arrondissement heuristically from address tokens
        if out.get('adresse') and tokens:
            # look for tokens like 'Qt', 'Quartier', 'Arr', 'Arrondissement'
            qtok = None
            for u in tokens:
                if re.search(r"\b(qt|quartier|arr|arrondiss|arrondissement)\b", u['text'], flags=re.I):
                    # next token may be the name
                    qtok = u
                    break
            if qtok:
                # find neighbor to the right or below
                neigh = [u for u in tokens if u['cx'] > qtok['cx'] and abs(u['cy'] - qtok['cy']) < 120]
                if not neigh:
                    neigh = [u for u in tokens if u['cy'] > qtok['cy'] and abs(u['cx'] - qtok['cx']) < 200]
                if neigh:
                    name = neigh[0]['text']
                    qname = re.sub(r'[^A-Za-zÀ-ÿ\s\-]', '', name).strip()
                    if qname.strip().upper() not in blacklist and len(qname) > 1:
                        # append quartier into adresse (do not keep as top-level)
                        if out.get('adresse'):
                            out['adresse'] = out['adresse'] + ', ' + qname
                        else:
                            out['adresse'] = qname

        # Date de naissance: look for textual month names (e.g., '01 mars 1999') near 'date de naissance' label
        dob_label = find_after(['date de naissance', 'date naissance', 'naissance', 'dob'])
        if dob_label:
            # normalize common french month names to numeric
            months = {
                'janvier':'01','fevrier':'02','février':'02','mars':'03','avril':'04','mai':'05','juin':'06',
                'juillet':'07','aout':'08','août':'08','septembre':'09','octobre':'10','novembre':'11','decembre':'12','décembre':'12'
            }
            m = re.search(r'(\d{1,2})\s+([A-Za-zéûàô]+)\s+(\d{4})', dob_label, re.IGNORECASE)
            if m:
                d, mon, y = m.group(1), m.group(2).lower(), m.group(3)
                monn = months.get(mon, None)
                if monn:
                    try:
                        dd = int(d)
                        out['date_naissance'] = f"{int(y):04d}-{int(monn):02d}-{dd:02d}"
                    except Exception:
                        out['date_naissance'] = f"{d} {mon} {y}"

        return out
    
    def validate_extracted_data(self, data: Dict) -> Dict:
        """Valide les données extraites"""
        validation_result = {
            'is_valid': False,
            'missing_fields': [],
            'invalid_fields': [],
            'score': 0
        }
        
        required_fields = {
            'CNI_BIOMETRIQUE': ['nom', 'prenoms', 'npi', 'date_naissance'],
            'CIP': ['nom', 'prenoms', 'date_naissance'],
            'RAVIP': ['nom', 'prenoms', 'npi'],
            'PASSEPORT': ['nom', 'prenoms', 'numero_passeport', 'date_naissance']
        }
        
        doc_type = data.get('document_type')
        structured_data = data.get('structured_data', {})
        
        if doc_type == "DOCUMENT_NON_RECONNU":
            # Pour les documents non reconnus, on vérifie les champs de base
            base_fields = ['nom', 'prenom', 'date_naissance']
            for field in base_fields:
                if not structured_data.get(field):
                    validation_result['missing_fields'].append(field)
            
            # Calcul du score basé sur le nombre de champs remplis
            filled_fields = sum(1 for field in base_fields if structured_data.get(field))
            validation_result['score'] = filled_fields / len(base_fields)
            validation_result['is_valid'] = filled_fields >= 2  # Au moins 2 champs sur 3
            
        elif doc_type in required_fields:
            fields_to_check = required_fields[doc_type]
            for field in fields_to_check:
                if not structured_data.get(field):
                    validation_result['missing_fields'].append(field)
            
            # Calcul du score
            filled_fields = sum(1 for field in fields_to_check if structured_data.get(field))
            validation_result['score'] = filled_fields / len(fields_to_check)
            validation_result['is_valid'] = validation_result['score'] >= 0.7  # 70% des champs requis
        
        return validation_result

    def _cleanup_debug_files(self, patterns: Optional[List[str]] = None, keep_last: Optional[int] = None, dry_run: bool = False):
        """Remove debug/variant/diagnostic files created during OCR processing.
        - patterns: list of glob patterns (defaults to self.cleanup_patterns)
        - keep_last: number of newest files to keep per pattern (defaults to self.keep_last)
        - dry_run: if True, only logs which files would be removed
        """
        patterns = patterns or getattr(self, "cleanup_patterns", [])
        keep_last = self.keep_last if keep_last is None else keep_last
        base = Path.cwd()
        for pat in patterns:
            try:
                files = sorted([p for p in base.glob(pat) if p.is_file()], key=lambda p: p.stat().st_mtime, reverse=True)
                # keep the N most recent files
                to_remove = files[keep_last:] if keep_last and keep_last > 0 else files
                for f in to_remove:
                    try:
                        if dry_run:
                            logger.info(f"[cleanup dry-run] would remove {f.name}")
                        else:
                            f.unlink()

                            logger.info(f"Removed debug file {f.name}")
                    except Exception as e:
                        logger.warning(f"Failed to remove {f}: {e}")
            except Exception as e:
                logger.warning(f"Failed scanning pattern {pat}: {e}")
