# Projeto PDI - Reconhecimento Facial com ESP32-CAM

Sistema completo de reconhecimento facial usando ESP32-CAM, do treinamento à inferência em tempo real.

## 📋 Visão Geral

Este projeto acadêmico de **Processamento Digital de Imagens (PDI)** implementa um sistema completo de reconhecimento facial em três etapas:

1. **Coleta de Dataset** - ESP32-CAM captura milhares de fotos automaticamente
2. **Treinamento** - Rede neural aprende a reconhecer rostos autorizados
3. **Inferência** - ESP32-CAM reconhece rostos em tempo real

## 🗂️ Estrutura do Projeto

```
pdi/
├── ESP32_CAM_DATABASE/          # Etapa 1: Coleta de dados
│   ├── ESP32_CAM_DATABASE.ino   # Código Arduino
│   ├── README.md                # Instruções de uso
│   └── .gitignore
│
├── FACE_RECOGNITION_TRAINING/   # Etapa 2: Treinamento
│   ├── dataset/                 # Dataset organizado
│   │   ├── autorizado/
│   │   └── nao_autorizado/
│   ├── models/                  # Modelos treinados
│   ├── scripts/                 # Scripts Python
│   │   ├── prepare_dataset.py
│   │   ├── train_model.py
│   │   ├── convert_to_tflite.py
│   │   ├── test_model.py
│   │   └── pdi_masks_demo.py   # Demo educacional PDI
│   ├── requirements.txt
│   ├── README.md
│   └── .gitignore
│
├── ESP32_CAM_INFERENCE/         # Etapa 3: Inferência
│   ├── ESP32_CAM_INFERENCE.ino  # Código Arduino
│   ├── face_recognition_model.h # Modelo (exemplo)
│   ├── README.md
│   ├── BIBLIOTECAS_NECESSARIAS.md
│   └── .gitignore
│
├── .gitignore
└── README.md                    # Este arquivo
```

## 🚀 Fluxo de Trabalho Completo

### Etapa 1: Coleta de Dataset (ESP32_CAM_DATABASE)

Gera milhares de fotos para treinar a rede neural.

```bash
# 1. Configure o ESP32-CAM
cd ESP32_CAM_DATABASE

# 2. Abra ESP32_CAM_DATABASE.ino no Arduino IDE
# 3. Faça upload para o ESP32-CAM
# 4. Insira cartão SD
# 5. Sistema captura fotos automaticamente a cada 2 segundos
# 6. Para quando cartão encher

# Resultado: 10.000+ fotos salvas no cartão SD
```

**Características:**
- Captura automática a cada 2 segundos
- Para quando cartão SD encher
- LED flash em cada captura
- Resolução: UXGA (1600x1200)

### Etapa 2: Treinamento (FACE_RECOGNITION_TRAINING)

Treina rede neural para reconhecer rostos.

```bash
cd FACE_RECOGNITION_TRAINING

# 1. Instalar dependências
pip install -r requirements.txt

# 2. Demo de PDI (para relatório acadêmico)
python scripts/pdi_masks_demo.py --image foto.jpg --output ./pdi_results

# 3. Preparar dataset
python scripts/prepare_dataset.py \
    --input /caminho/para/fotos/ESP32_CAM_DATABASE \
    --output ./dataset

# 4. Treinar modelo
python scripts/train_model.py \
    --dataset ./dataset \
    --output ./models \
    --epochs 50

# 5. Converter para ESP32
python scripts/convert_to_tflite.py \
    --model ./models/best_model_*.h5 \
    --output ./models \
    --c-array

# 6. Copiar modelo
cp ./models/face_recognition_model.h ../ESP32_CAM_INFERENCE/
```

**Características:**
- Arquitetura: MobileNetV2 (Transfer Learning)
- Classes: Binário (Autorizado/Não Autorizado)
- Acurácia esperada: 85-95%
- Modelo otimizado para ESP32

### Etapa 3: Inferência em Tempo Real (ESP32_CAM_INFERENCE)

Usa modelo treinado no ESP32-CAM.

```bash
# 1. Certifique-se que o modelo foi copiado
cd ESP32_CAM_INFERENCE
ls face_recognition_model.h

# 2. Abra ESP32_CAM_INFERENCE.ino no Arduino IDE
# 3. Configure:
#    - Placa: AI Thinker ESP32-CAM
#    - Partition Scheme: Huge APP (3MB No OTA)
# 4. Faça upload
# 5. Abra Monitor Serial (115200 baud)
# 6. Posicione rosto na frente da câmera
# 7. Sistema classifica em tempo real:
#    ✓ APROVADO ou ✗ REPROVADO
```

**Características:**
- Inferência em tempo real (500ms por frame)
- Output via Serial
- LED acende quando APROVADO
- Tempo de inferência: ~250-350ms

## 🎨 Técnicas de PDI Implementadas

O projeto demonstra **7 técnicas fundamentais de PDI** com máscaras:

1. **Máscara Binária** - Segmentação ROI (Region of Interest)
2. **Detecção de Bordas (Sobel)** - Extração de características faciais
3. **Equalização CLAHE** - Normalização de iluminação
4. **Operações Morfológicas** - Erosão, Dilatação, Abertura, Fechamento
5. **Segmentação por Cor (HSV)** - Detecção automática de pele
6. **Filtro Gaussiano Seletivo** - Desfoque de fundo
7. **Visualização Completa** - Grid 4x4 com todas as etapas

Execute a demonstração:
```bash
cd FACE_RECOGNITION_TRAINING
python scripts/pdi_masks_demo.py --image foto.jpg --output ./pdi_results
```

Gera automaticamente:
- `pdi_techniques_complete.png` - Visualização com 16 etapas
- `pdi_report.txt` - Relatório técnico detalhado

## 📊 Requisitos

### Hardware:
- ESP32-CAM AI-THINKER com OV2640
- ESP32-CAM-MB (programador USB Tipo-C)
- Cartão microSD (8GB+ para coleta, formatado FAT32)
- Fonte 5V/2A

### Software:
- Arduino IDE 1.8.19+
- Python 3.8+
- TensorFlow 2.10+
- OpenCV
- MTCNN

## 📈 Desempenho Esperado

### Treinamento:
- Acurácia: 85-95%
- Precisão: 90-98%
- Recall: 85-95%
- Tempo de treinamento: 10-30min (GPU) / 2-4h (CPU)

### Inferência no ESP32:
- Frame rate: ~2 FPS
- Tempo por inferência: 250-350ms
- Memória RAM: ~400KB
- Tamanho do modelo: 500KB-1MB (quantizado)

## 🔧 Configurações Importantes

### Arduino IDE:
```
Placa: AI Thinker ESP32-CAM
Partition Scheme: Huge APP (3MB No OTA/1MB SPIFFS)
Upload Speed: 115200
CPU Frequency: 240MHz
PSRAM: Enabled
```

### Python (Training):
```python
IMG_SIZE = (160, 160)
BATCH_SIZE = 32
EPOCHS = 50
CONFIDENCE_THRESHOLD = 0.7
```

### ESP32 (Inference):
```cpp
#define IMG_WIDTH 160
#define IMG_HEIGHT 160
#define CONFIDENCE_THRESHOLD 0.7
unsigned long inferenceInterval = 500;  // ms
```

## 📚 Uso Acadêmico

Este projeto é ideal para:
- Trabalhos de PDI (Processamento Digital de Imagens)
- TCC de Engenharia/Ciência da Computação
- Projetos de IoT + IA
- Estudos de Deep Learning em dispositivos embarcados
- Apresentações acadêmicas (visualizações prontas)

### Demonstrações Incluídas:
- ✅ Técnicas de PDI com máscaras (7 técnicas)
- ✅ Visualizações automáticas (grid 4x4)
- ✅ Relatórios técnicos automáticos
- ✅ Código documentado e educacional
- ✅ Equações e explicações matemáticas

## 🎓 Conceitos Abordados

- Processamento Digital de Imagens
- Segmentação de imagens
- Detecção de bordas (Sobel)
- Morfologia matemática
- Transfer Learning
- Redes Neurais Convolucionais (CNN)
- MobileNetV2
- Quantização de modelos
- TensorFlow Lite Micro
- Sistemas embarcados
- Tempo real em IoT

## 📝 Documentação

Cada pasta contém README.md detalhado:

- [ESP32_CAM_DATABASE/README.md](ESP32_CAM_DATABASE/README.md) - Coleta de dados
- [FACE_RECOGNITION_TRAINING/README.md](FACE_RECOGNITION_TRAINING/README.md) - Treinamento
- [ESP32_CAM_INFERENCE/README.md](ESP32_CAM_INFERENCE/README.md) - Inferência

## 🐛 Troubleshooting

### Problemas Comuns:

**Erro: "Out of Memory" no ESP32**
```
Solução: Ferramentas > Partition Scheme > Huge APP (3MB)
```

**Modelo com baixa acurácia**
```
Solução:
- Colete mais fotos (mínimo 500 de cada classe)
- Balance dataset (50% autorizado, 50% não autorizado)
- Treine por mais épocas (--epochs 100)
```

**Inferência muito lenta (>500ms)**
```
Solução:
- Use quantização int8
- Reduza complexidade do modelo
- Verifique PSRAM habilitado
```

**Muitos falsos positivos**
```
Solução:
- Aumente CONFIDENCE_THRESHOLD (ex: 0.8)
- Adicione mais exemplos de pessoas NÃO autorizadas
```

## 🔒 Considerações de Privacidade

- Dataset deve ter **consentimento** das pessoas fotografadas
- Use apenas para fins autorizados e legais
- Não compartilhe fotos sem permissão
- Considere LGPD/GDPR se aplicável
- Imagens não são enviadas ao git (.gitignore)

## 📄 Licença

Este projeto é fornecido "como está" para fins educacionais.

## 🤝 Contribuindo

Para contribuir:
1. Fork o projeto
2. Crie uma branch (`git checkout -b feature/melhoria`)
3. Commit suas mudanças (`git commit -m 'Adiciona melhoria'`)
4. Push para a branch (`git push origin feature/melhoria`)
5. Abra um Pull Request

## 👥 Autores

Projeto desenvolvido para fins acadêmicos de PDI.

## 🔗 Referências

- [TensorFlow Lite Micro](https://www.tensorflow.org/lite/microcontrollers)
- [ESP32-CAM Documentation](https://github.com/espressif/esp32-camera)
- [MobileNetV2 Paper](https://arxiv.org/abs/1801.04381)
- [OpenCV Documentation](https://docs.opencv.org/)

---

**Desenvolvido com ESP32-CAM AI-THINKER**
