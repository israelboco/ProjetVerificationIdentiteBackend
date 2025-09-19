from PIL import Image, ImageDraw, ImageFont
import numpy as np

def create_test_cni():
    # Créer une image de test simulant une CNI béninoise
    width, height = 800, 500
    image = Image.new('RGB', (width, height), 'white')
    draw = ImageDraw.Draw(image)
    
    # Ajouter du texte simulant une CNI
    text_data = [
        "RÉPUBLIQUE DU BÉNIN",
        "CARTE NATIONALE D'IDENTITÉ",
        "NOM: DOSSOU",
        "PRÉNOMS: Koffi Mensah",
        "NPI: AB123456789",
        "DATE NAISSANCE: 15/08/1990",
        "LIEU NAISSANCE: Cotonou",
        "SEXE: M",
        "NATIONALITÉ: Béninoise"
    ]
    
    y_position = 50
    for text in text_data:
        draw.text((50, y_position), text, fill='black')
        y_position += 30
    
    # Sauvegarder l'image
    image.save("test_document.jpg")
    print("Image test créée: test_document.jpg")

def create_test_selfie():
    # Créer une image de test pour le selfie
    width, height = 400, 400
    image = Image.new('RGB', (width, height), 'lightblue')
    draw = ImageDraw.Draw(image)
    
    # Dessiner un visage simple
    draw.ellipse((100, 100, 300, 300), fill='beige', outline='black')
    draw.ellipse((150, 150, 180, 180), fill='black')  # Œil gauche
    draw.ellipse((220, 150, 250, 180), fill='black')  # Œil droit
    draw.arc((150, 200, 250, 250), 0, 180, fill='black', width=2)  # Bouche
    
    image.save("test_selfie.jpg")
    print("Image selfie créée: test_selfie.jpg")

if __name__ == "__main__":
    create_test_cni()
    create_test_selfie()