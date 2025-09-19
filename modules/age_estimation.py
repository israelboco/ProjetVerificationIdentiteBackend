import os
import tempfile
from deepface import DeepFace
import cv2
import numpy as np
from PIL import Image
import io
import logging

logger = logging.getLogger(__name__)

class AgeEstimator:
    def __init__(self):
        self.model_name = "DeepFace"
    
    def estimate_age(self, image_data):
        """Estime l'âge à partir d'une image de visage"""
        temp_path = None
        
        try:
            # Prétraitement de l'image pour détection de visage
            face_img = self._preprocess_and_detect_face(image_data)
            
            if face_img is None:
                return {"estimated_age": 25, "confidence": 0.5, "model": self.model_name, "error": "No face detected"}, None
            
            # Sauvegarde temporaire
            with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as temp:
                cv2.imwrite(temp.name, face_img)
                temp_path = temp.name
            
            # Analyse avec plusieurs backends
            backends = ['opencv', 'ssd', 'mtcnn']
            
            for backend in backends:
                try:
                    analysis = DeepFace.analyze(
                        img_path=temp_path,
                        actions=['age'],
                        enforce_detection=False,
                        detector_backend=backend,
                        silent=True
                    )
                    
                    if isinstance(analysis, list):
                        analysis = analysis[0]
                    
                    logger.info(f"Estimation d'âge réussie avec backend: {backend}")
                    
                    return {
                        "estimated_age": int(analysis["age"]),
                        "confidence": float(analysis.get("age_confidence", 0.7)),
                        "model": self.model_name,
                        "backend": backend
                    }, None
                    
                except Exception as e:
                    logger.warning(f"Backend {backend} a échoué pour l'âge: {str(e)}")
                    continue
            
            # Fallback: retourner une valeur par défaut
            return {
                "estimated_age": 30,
                "confidence": 0.5,
                "model": self.model_name,
                "error": "All backends failed, using default"
            }, None
            
        except Exception as e:
            logger.error(f"Erreur estimation d'âge: {str(e)}")
            return {
                "estimated_age": 25,
                "confidence": 0.3,
                "model": self.model_name,
                "error": str(e)
            }, None
            
        finally:
            if temp_path and os.path.exists(temp_path):
                os.unlink(temp_path)
    
    def _preprocess_and_detect_face(self, image_data):
        """Prétraite l'image et détecte le visage pour l'estimation d'âge"""
        try:
            image = Image.open(io.BytesIO(image_data))
            image_np = np.array(image)
            
            # Conversion en BGR
            if len(image_np.shape) == 3:
                if image_np.shape[2] == 4:
                    image_np = cv2.cvtColor(image_np, cv2.COLOR_RGBA2BGR)
                else:
                    image_np = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)
            else:
                image_np = cv2.cvtColor(image_np, cv2.COLOR_GRAY2BGR)
            
            # Détection de visage
            face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
            gray = cv2.cvtColor(image_np, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.1, 4)
            
            if len(faces) == 0:
                return None
            
            # Prendre le visage principal
            x, y, w, h = max(faces, key=lambda rect: rect[2] * rect[3])
            
            # Recadrer et redimensionner
            face_img = image_np[y:y+h, x:x+w]
            face_img = cv2.resize(face_img, (224, 224))
            
            return face_img
            
        except Exception as e:
            logger.error(f"Erreur prétraitement visage pour âge: {str(e)}")
            return None