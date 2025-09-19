from flask import Flask, request, jsonify
from flask_cors import CORS
from modules.ocr_module import OCRProcessor
from modules.face_recognition import FaceRecognition
from modules.age_estimation import AgeEstimator
import base64
import logging

logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app)  # Active CORS pour toutes les routes

# Initialisation des modules
ocr_processor = OCRProcessor()
face_recognizer = FaceRecognition()
age_estimator = AgeEstimator()

@app.route('/health', methods=['GET'])
def health_check():
    """Endpoint de santé de l'API"""
    return jsonify({"status": "healthy", "message": "API de vérification d'identité opérationnelle"})

@app.route('/verify', methods=['POST'])
def verify_identity():
    """Endpoint principal de vérification d'identité"""
    try:
        # Vérification des fichiers
        if 'document' not in request.files or 'selfie' not in request.files:
            return jsonify({"error": "Document et selfie requis"}), 400
        
        document_file = request.files['document']
        selfie_file = request.files['selfie']
        
        # Lecture des images
        document_data = document_file.read()
        selfie_data = selfie_file.read()
        
        # Traitement OCR
        ocr_result, ocr_error = ocr_processor.extract_text_from_image(document_data)
        if ocr_error:
            return jsonify({"error": ocr_error}), 500
        else:
            print(f"Type de document: {ocr_result['document_type']}")
            print(f"Données structurées: {ocr_result['structured_data']}")
            
            # Validation des données
            validation = ocr_processor.validate_extracted_data(ocr_result)
            print(f"Données valides: {validation['is_valid']}")
        
        # Reconnaissance faciale
        face_result, face_error = face_recognizer.verify_faces(document_data, selfie_data)
        # if face_error:
        #     return jsonify({"error": face_error}), 500
        if face_error:
            logger.warning(f"Erreur reconnaissance faciale: {face_error}")
            # Au lieu de retourner une erreur immédiate, on continue avec des valeurs par défaut
            face_result = {
                "verified": False,
                "distance": 1.0,
                "threshold": 0.4,
                "model": "Facenet",
                "error": face_error
            }
        else:
            logger.info(f"Reconnaissance faciale terminée: {face_result['verified']}")
        
        # Estimation d'âge
        age_result, age_error = age_estimator.estimate_age(selfie_data)
        if age_error:
            return jsonify({"error": age_error}), 500
        
        # Calcul du score de confiance
        confidence_score = _calculate_confidence_score(face_result, age_result)
        
        # Réponse finale
        response = {
            "status": "success",
            "data": {
                "ocr_extraction": ocr_result,
                "face_verification": face_result,
                "age_estimation": age_result,
                "confidence_score": confidence_score,
                "verdict": "IDENTITY_CONFIRMED" if confidence_score >= 0.7 else "VERIFICATION_FAILED"
            }
        }
        
        return jsonify(response)
        
    except Exception as e:
        return jsonify({"error": f"Erreur interne: {str(e)}"}), 500

def _calculate_confidence_score(face_result, age_result):
    """Calcule un score de confiance basé sur les résultats de reconnaissance faciale et d'estimation d'âge"""
    score = 0.0
    
    # Poids pour la reconnaissance faciale
    if face_result["verified"]:
        score += 0.6  # Poids élevé si les visages correspondent
        score += max(0, (face_result["threshold"] - face_result["distance"]) / face_result["threshold"]) * 0.2  # Ajustement basé sur la distance
    else:
        score += 0.0  # Pas de points si les visages ne correspondent pas
    
    # Poids pour l'estimation d'âge
    estimated_age = age_result["estimated_age"]
    if 18 <= estimated_age <= 100:  # Supposons que l'âge valide est entre 18 et 100 ans
        score += 0.2  # Points si l'âge est dans une plage raisonnable
    
    return round(score, 2)

@app.route('/ocr/extract', methods=['POST'])
def extract_ocr():
    """Endpoint dédié à l'extraction OCR seule"""
    try:
        if 'document' not in request.files:
            return jsonify({"error": "Document requis"}), 400
        
        document_file = request.files['document']
        document_data = document_file.read()
        
        ocr_result, error = ocr_processor.extract_text_from_image(document_data)
        if error:
            return jsonify({"error": error}), 500
        
        return jsonify({"status": "success", "data": ocr_result})
        
    except Exception as e:
        return jsonify({"error": f"Erreur OCR: {str(e)}"}), 500

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)