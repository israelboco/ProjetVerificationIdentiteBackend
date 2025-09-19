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
                'keywords': ['république du bénin', 'carte nationale d\'identité', 'cni biométrique', 'npi'],
                'fields': ['nom', 'prénoms', 'date_naissance', 'lieu_naissance', 'sexe', 'npi', 'adresse', 'nationalité', 'date_delivrance', 'date_expiration']
            },
            'CIP': {
                'keywords': ['certificat d\'identification', 'cip', 'cipr', 'document transitoire'],
                'fields': ['nom', 'prénoms', 'sexe', 'date_naissance', 'nationalité', 'adresse', 'date_delivrance', 'validité']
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
            m = re.search(r'(\d{2})[\/- ](\d{2})[\/- ](\d{4})', s)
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