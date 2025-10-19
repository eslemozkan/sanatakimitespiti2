# Sanat Akımı Tespiti Projesi

Bu proje, eğitilmiş bir ResNet50 modeli kullanarak sanat eserlerinin akımını tespit eden bir web uygulamasıdır.

## Özellikler

- 🎨 Resim sürükle-bırak özelliği
- 🤖 Eğitilmiş ResNet50 modeli ile sanat akımı tespiti
- 📊 Detaylı olasılık dağılımı
- 🌐 Modern ve kullanıcı dostu arayüz
- 📱 Responsive tasarım

## Desteklenen Sanat Akımları

- Baroque
- Cubism
- Expressionism
- Impressionism
- Neoclassicism
- Pop Art
- Realism
- Renaissance
- Romanticism
- Surrealism

## Kurulum

1. Gerekli paketleri yükleyin:
```bash
pip install -r requirements.txt
```

2. Eğitilmiş model dosyasının yolunu `app.py` dosyasında güncelleyin:
```python
model_path = r"C:\Users\elife\Downloads\artstyle_resnet50_finetuned.pth"
```

3. Uygulamayı çalıştırın:
```bash
python app.py
```

4. Tarayıcınızda `http://localhost:5000` adresine gidin.

## Kullanım

1. Web arayüzünde resim yükleme alanına bir sanat eseri resmi sürükleyin veya tıklayarak seçin
2. "Analiz Et" butonuna tıklayın
3. Sistem resmi analiz ederek en olası sanat akımını ve tüm akımların olasılık dağılımını gösterecektir

## Teknik Detaylar

- **Backend**: Flask
- **Model**: ResNet50 (PyTorch)
- **Frontend**: HTML5, CSS3, JavaScript
- **Görüntü İşleme**: PIL, torchvision
- **Model Format**: .pth (PyTorch checkpoint)

## Gereksinimler

- Python 3.7+
- PyTorch 2.0+
- Flask 2.3+
- PIL/Pillow
- Modern web tarayıcısı