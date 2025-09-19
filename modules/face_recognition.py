import os
import tempfile
from deepface import DeepFace
import cv2
import numpy as np
from PIL import Image
import io
import logging

logger = logging.getLogger(__name__)

class FaceRecognition:
    def __init__(self, model_name="Facenet", threshold=0.4):
        self.model_name = model_name
        self.threshold = threshold
    
    def verify_faces(self, document_image_data, selfie_image_data):
        """Compare le visage du document et du selfie"""
        doc_path = None
        selfie_path = None

        try:
            # Prétraitement des images avant sauvegarde
            doc_img = self._preprocess_and_detect_face(document_image_data, "document")
            selfie_img = self._preprocess_and_detect_face(selfie_image_data, "selfie")
            
            if doc_img is None or selfie_img is None:
                return None, "Aucun visage détecté dans une ou plusieurs images"
            
            # Sauvegarde temporaire pour DeepFace
            doc_path = "temp/temp_doc.jpg"
            selfie_path = "temp/temp_selfie.jpg"
            cv2.imwrite(doc_path, doc_img)
            cv2.imwrite(selfie_path, selfie_img)
          
            # Vérification des visages avec plusieurs backends
            backends = ['opencv', 'ssd', 'mtcnn']
            
            for backend in backends:
                try:
                    result = DeepFace.verify(
                        img1_path=doc_path,
                        img2_path=selfie_path,
                        model_name=self.model_name,
                        distance_metric='cosine',
                        detector_backend=backend,
                        enforce_detection=True
                    )
                    
                    logger.info(f"Reconnaissance faciale réussie avec backend: {backend}")
                    
                    return {
                        "verified": bool(result["verified"]),
                        "distance": float(result["distance"]),
                        "threshold": float(self.threshold),
                        "model": self.model_name,
                        "backend": backend
                    }, None
                    
                except Exception as e:
                    logger.warning(f"Backend {backend} a échoué: {str(e)}")
                    continue
            
            return None, "Tous les backends de reconnaissance faciale ont échoué"
            
        except Exception as e:
            logger.error(f"Erreur reconnaissance faciale: {str(e)}")
            return None, f"Erreur reconnaissance faciale: {str(e)}"
        
        finally:
            # Nettoyage des fichiers temporaires
            if doc_path and os.path.exists(doc_path):
                os.unlink(doc_path)
            if selfie_path and os.path.exists(selfie_path):
                os.unlink(selfie_path)
    
    def _preprocess_and_detect_face(self, image_data, image_type):
        """Prétraite l'image et détecte le visage"""
        try:
            # Conversion des bytes en image numpy
            image = Image.open(io.BytesIO(image_data))
            image_np = np.array(image)
            
            # Conversion en BGR pour OpenCV
            if len(image_np.shape) == 3:
                if image_np.shape[2] == 4:  # RGBA to RGB
                    image_np = cv2.cvtColor(image_np, cv2.COLOR_RGBA2BGR)
                else:  # RGB to BGR
                    image_np = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)
            else:  # Niveaux de gris to BGR
                image_np = cv2.cvtColor(image_np, cv2.COLOR_GRAY2BGR)
            
            # Détection de visage avec OpenCV
            face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
            gray = cv2.cvtColor(image_np, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.1, 4)
            
            if len(faces) == 0:
                logger.warning(f"Aucun visage détecté dans l'image {image_type}")
                return None
            
            # Prendre le plus grand visage détecté
            x, y, w, h = max(faces, key=lambda rect: rect[2] * rect[3])
            
            # Ajouter une marge autour du visage
            margin = 20
            x = max(0, x - margin)
            y = max(0, y - margin)
            w = min(image_np.shape[1] - x, w + 2 * margin)
            h = min(image_np.shape[0] - y, h + 2 * margin)
            
            # Recadrer l'image sur le visage
            face_img = image_np[y:y+h, x:x+w]
            
            # Redimensionner pour standardiser
            face_img = cv2.resize(face_img, (160, 160))
            
            # Amélioration du contraste
            face_img = cv2.convertScaleAbs(face_img, alpha=1.2, beta=10)
            
            return face_img
            
        except Exception as e:
            logger.error(f"Erreur prétraitement image {image_type}: {str(e)}")
            return None
        
    def _preprocess_image(self, image_data):
        """Prétraitement de l'image"""
        image = Image.open(io.BytesIO(image_data))
        image_np = np.array(image)
        
        if len(image_np.shape) == 3:
            if image_np.shape[2] == 4:  #RGBA to RGB
                image_np = cv2.cvtColor(image_np, cv2.COLOR_RGBA2RGB)
            elif image_np.shape[2] == 3:  #RGB to BGR
                image_np = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)
        
        return image_np