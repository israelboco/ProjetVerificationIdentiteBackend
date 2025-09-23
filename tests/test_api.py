import requests
import os
import json

def test_api():
    base_url = "http://localhost:5000"
    
    print("1. Test health check...")
    response = requests.get(f"{base_url}/health")
    print("Health Check:", response.json())
    
    print("\n2. Test OCR avec image test...")
    # Vérifier si les images de test existent, sinon les créer
    if not os.path.exists("test_document.png"):
        print("Création des images de test...")
        os.system("python create_test_image.py")
    
    try:
        with open("test_document.png", "rb") as f:
            files = {"document": f}
            response = requests.post(f"{base_url}/ocr/extract", files=files)
            print("OCR Status:", response.status_code)
            result = response.json()
            
            if response.status_code == 200:
                print("✅ OCR Success!")
                print(f"Data: {result['data']}")
                print(f"Document Type: {result['data']['document_type']}")
                print(f"Cleaned Text: {result['data']['cleaned_text'][:100]}...")
                print(f"Structured Data: {json.dumps(result['data']['structured_data'], indent=2)}")
            else:
                print("❌ OCR Error:", result.get('error', 'Unknown error'))
                
    except Exception as e:
        print(f"❌ OCR Test failed: {e}")
    
    print("\n3. Test vérification complète...")
    try:
        with open("test_document.png", "rb") as f1, open("test_selfie.jpg", "rb") as f2:
            files = {"document": f1, "selfie": f2}
            response = requests.post(f"{base_url}/verify", files=files)
            print("Verification Status:", response.status_code)
            result = response.json()
            
            if response.status_code == 200:
                print("✅ Verification Success!")
                print(f"Confidence Score: {result['data']['confidence_score']}")
                print(f"Verdict: {result['data']['verdict']}")
            else:
                print("❌ Verification Error:", result.get('error', 'Unknown error'))
                
    except Exception as e:
        print(f"❌ Verification Test failed: {e}")

if __name__ == "__main__":
    test_api()