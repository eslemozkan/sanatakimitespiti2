from flask import Flask, request, jsonify, render_template
import torch
import torchvision.transforms as transforms
from PIL import Image
import io
import base64
import os

app = Flask(__name__)

# Device seçimi
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# Model yükleme fonksiyonu
def load_model():
    model_path = r"C:\Users\elife\Downloads\artstyle_resnet50_finetuned.pth"
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model dosyası bulunamadı: {model_path}")
    
    # ResNet50 modelini yükle
    model = torch.hub.load('pytorch/vision:v0.10.0', 'resnet50', pretrained=False)
    model.fc = torch.nn.Linear(model.fc.in_features, 33)  # 33 sanat akımı için
    
    # Eğitilmiş ağırlıkları yükle
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint)
    model.to(device)
    model.eval()
    
    return model

# Sanat akımları sınıfları (33 sınıf)
ART_STYLES = [
    'Abstract Art', 'Abstract Expressionism', 'Academicism', 'Art Deco', 'Art Informel',
    'Art Nouveau (Modern)', 'Baroque', 'Color Field Painting', 'Concretism', 'Cubism',
    'Early Renaissance', 'Expressionism', 'Fauvism', 'High Renaissance', 'Impressionism',
    'Ink and wash painting', 'Lyrical Abstraction', 'Magic Realism', 'Mannerism (Late Renaissance)',
    'Naïve Art (Primitivism)', 'Neo-Romanticism', 'Neoclassicism', 'Northern Renaissance', 'Op Art',
    'Pointillism', 'Pop Art', 'Post-Impressionism', 'Realism', 'Rococo', 'Romanticism', 'Surrealism',
    'Symbolism', 'Ukiyo-e'
]

# Görüntü ön işleme
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Modeli yükle
try:
    model = load_model()
    print("Model loaded successfully!")
except Exception as e:
    print(f"Error loading model: {e}")
    model = None

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return jsonify({'error': 'Model not loaded'}), 500
    
    try:
        # Gelen görüntüyü al
        data = request.get_json()
        image_data = data['image']
        
        # Base64'ten görüntüye çevir
        image_data = image_data.split(',')[1]  # data:image/jpeg;base64, kısmını çıkar
        image_bytes = base64.b64decode(image_data)
        image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
        
        # Görüntüyü ön işle
        input_tensor = transform(image).unsqueeze(0).to(device)
        
        # Tahmin yap
        with torch.no_grad():
            outputs = model(input_tensor)
            probabilities = torch.nn.functional.softmax(outputs[0], dim=0)
            confidence, predicted = torch.max(probabilities, 0)
            
        # Sonuçları hazırla
        result = {
            'predicted_style': ART_STYLES[predicted.item()],
            'confidence': confidence.item(),
            'all_probabilities': {
                style: prob.item() for style, prob in zip(ART_STYLES, probabilities)
            }
        }
        
        return jsonify(result)
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
