# FACE RECOGNITION TRAINING - Reconhecimento Facial para ESP32-CAM

Sistema completo de treinamento de rede neural para reconhecimento facial binário (Autorizado vs Não Autorizado), otimizado para uso em ESP32-CAM.

## 📋 Visão Geral

Este projeto permite:
1. **Preparar dataset** de imagens coletadas pelo ESP32_CAM_DATABASE
2. **Treinar rede neural** para reconhecimento facial usando Transfer Learning (MobileNetV2)
3. **Converter modelo** para TensorFlow Lite otimizado para ESP32
4. **Testar modelo** antes de implantar no ESP32-CAM

### Fluxo de Trabalho

```
ESP32_CAM_DATABASE (coleta fotos)
    ↓
FACE_RECOGNITION_TRAINING (treina modelo)
    ↓
ESP32_CAM_INFERENCE (usa modelo no ESP32)
```

## 🎯 Objetivo

Treinar uma rede neural que classifica rostos em:
- ✅ **AUTORIZADO**: Pessoa que deve ser reconhecida (ex: proprietário)
- ❌ **NÃO AUTORIZADO**: Outras pessoas

## 🗂️ Estrutura do Projeto

```
FACE_RECOGNITION_TRAINING/
├── dataset/                    # Dataset organizado
│   ├── autorizado/            # Rostos autorizados
│   ├── nao_autorizado/        # Rostos não autorizados
│   └── sem_rosto_detectado/   # Imagens rejeitadas
│
├── models/                     # Modelos treinados
│   ├── best_model_*.h5        # Melhor modelo Keras
│   ├── final_model_*.h5       # Modelo final
│   ├── face_recognition_model.tflite  # Modelo TFLite
│   └── face_recognition_model.h       # Array C para ESP32
│
├── scripts/                    # Scripts Python
│   ├── prepare_dataset.py     # Prepara dataset
│   ├── train_model.py         # Treina modelo
│   ├── convert_to_tflite.py   # Converte para TFLite
│   ├── test_model.py          # Testa modelo
│   └── pdi_masks_demo.py      # Demo de técnicas PDI com máscaras
│
├── pdi_results/                # Resultados de PDI
│   ├── pdi_techniques_complete.png  # Visualização de técnicas
│   └── pdi_report.txt          # Relatório técnico
│
├── requirements.txt            # Dependências Python
└── README.md                   # Este arquivo
```

## 🚀 Instalação

### 1. Requisitos

- Python 3.8 ou superior
- 4GB+ RAM (8GB+ recomendado)
- GPU NVIDIA (opcional, mas acelera muito o treinamento)

### 2. Instalar Dependências

```bash
# Navegue até a pasta do projeto
cd FACE_RECOGNITION_TRAINING

# Crie ambiente virtual (recomendado)
python -m venv venv

# Ative o ambiente virtual
# Linux/Mac:
source venv/bin/activate
# Windows:
venv\Scripts\activate

# Instale dependências
pip install -r requirements.txt
```

### 3. Verificar Instalação

```bash
python -c "import tensorflow as tf; print('TensorFlow:', tf.__version__); print('GPU:', len(tf.config.list_physical_devices('GPU')) > 0)"
```

## 📊 Passo 1: Preparar Dataset

### Organizar Imagens do ESP32_CAM_DATABASE

```bash
python scripts/prepare_dataset.py \
    --input /caminho/para/ESP32_CAM_DATABASE/cartao_sd \
    --output ./dataset
```

### Como Funciona:

1. Script detecta rostos em cada imagem
2. Mostra rosto detectado em uma janela
3. Você classifica cada rosto:
   - **A** = Autorizado (pessoa que deve ser reconhecida)
   - **N** = Não Autorizado (outras pessoas)
   - **S** = Pular esta imagem
   - **Q** = Sair

### Dicas Importantes:

- **Balanço de classes**: Tente ter quantidade similar de fotos autorizadas e não autorizadas
  - Ideal: 1000-5000 fotos de cada classe
  - Mínimo: 200-500 fotos de cada classe

- **Variedade**: Para pessoa autorizada, tenha fotos com:
  - Diferentes ângulos
  - Diferentes iluminações
  - Com/sem óculos
  - Diferentes expressões

- **Qualidade**: Imagens borradas ou com rostos muito pequenos serão rejeitadas

### Exemplo de Output:

```
ESTATÍSTICAS DO DATASET
========================================
Total de imagens processadas: 10000
Rostos autorizados: 2500
Rostos não autorizados: 3200
Imagens sem rosto: 4100
Imagens com múltiplos rostos: 200
Erros: 0
========================================
Taxa de aproveitamento: 57.0%
```

## 🧠 Passo 2: Treinar Modelo

```bash
python scripts/train_model.py \
    --dataset ./dataset \
    --output ./models \
    --epochs 50 \
    --batch-size 32
```

### Parâmetros:

- `--dataset`: Diretório com dataset preparado
- `--output`: Onde salvar modelos treinados
- `--epochs`: Número de épocas de treinamento (padrão: 50)
- `--batch-size`: Tamanho do batch (padrão: 32)

### Durante o Treinamento:

O script mostrará:
```
Epoch 1/50
45/45 [==============================] - 23s 512ms/step - loss: 0.4523 - accuracy: 0.8234 - val_loss: 0.3156 - val_accuracy: 0.8923
Epoch 2/50
45/45 [==============================] - 21s 467ms/step - loss: 0.2891 - accuracy: 0.8891 - val_loss: 0.2445 - val_accuracy: 0.9123
...
```

### O que Será Gerado:

1. **best_model_TIMESTAMP.h5**: Melhor modelo durante treinamento
2. **final_model_TIMESTAMP.h5**: Modelo após todas as épocas
3. **training_history_TIMESTAMP.png**: Gráficos de desempenho
4. **evaluation_report_TIMESTAMP.txt**: Relatório de avaliação

### Interpretando Resultados:

- **Acurácia > 90%**: Excelente
- **Acurácia 80-90%**: Bom
- **Acurácia < 80%**: Considere coletar mais dados ou treinar por mais épocas

### Tempo Estimado:

- Com GPU: ~10-30 minutos
- Sem GPU (CPU): ~2-4 horas

## 🔧 Passo 3: Converter para ESP32

```bash
# Conversão com quantização (reduz tamanho)
python scripts/convert_to_tflite.py \
    --model ./models/best_model_*.h5 \
    --output ./models \
    --c-array

# Sem quantização (maior precisão, mas modelo maior)
python scripts/convert_to_tflite.py \
    --model ./models/best_model_*.h5 \
    --output ./models \
    --no-quantize \
    --c-array
```

### O que Será Gerado:

1. **face_recognition_model.tflite**: Modelo otimizado
2. **face_recognition_model.h**: Array C (se usar --c-array)

### Estatísticas Típicas:

```
Tamanho original (.h5): 8750.34 KB
Tamanho TFLite: 2341.12 KB
Redução: 73.2%

Requisitos de memória:
  Memória total estimada: 456.78 KB
  ✓ Modelo deve caber na memória do ESP32-CAM
```

## 🧪 Passo 4: Testar Modelo

### Testar com Imagem:

```bash
python scripts/test_model.py \
    --model ./models/best_model_*.h5 \
    --image foto_teste.jpg
```

### Testar com Câmera (Tempo Real):

```bash
python scripts/test_model.py \
    --model ./models/best_model_*.h5 \
    --camera
```

### Output Esperado:

```
Testando imagem: foto_teste.jpg
Resultado: AUTORIZADO
Confiança: 95.67%
```

## 🎨 PDI: Técnicas de Processamento com Máscaras

### Demonstração Educacional para Projeto Acadêmico

Este projeto inclui um script educacional que demonstra **7 técnicas fundamentais de PDI** usando **máscaras** para processamento seletivo de imagens faciais.

### Por que Máscaras são Importantes?

**Máscara** em PDI é uma matriz binária (0/255) que define:
- **Região de Interesse (ROI)**: Pixels = 255 (processar)
- **Região Ignorada**: Pixels = 0 (não processar)

**Vantagens:**
- Processamento seletivo (apenas rosto, apenas fundo, etc.)
- Melhor desempenho (processa menos pixels)
- Preserva informação importante
- Fundamental para segmentação

### Executar Demo de PDI:

```bash
python scripts/pdi_masks_demo.py \
    --image foto_exemplo.jpg \
    --output ./pdi_results
```

### Técnicas Demonstradas:

#### 1. **Máscara Binária de Segmentação**
```
Objetivo: Isolar região do rosto (ROI)
Método: Matriz binária onde rosto = 255, fundo = 0
Aplicação: Base para todas as outras técnicas
```

#### 2. **Detecção de Bordas com Sobel + Máscara**
```
Objetivo: Identificar características faciais (olhos, nariz, boca)
Método: Operador Sobel aplicado apenas na região mascarada
Equação: G = √(Gx² + Gy²)
  - Gx: Gradiente horizontal
  - Gy: Gradiente vertical
Aplicação: Extração de features para reconhecimento
```

#### 3. **Equalização de Histograma com CLAHE**
```
Objetivo: Melhorar contraste e iluminação do rosto
Método: CLAHE aplicado apenas na região mascarada
Parâmetros: Clip Limit=2.0, Tile Grid=8x8
Vantagem: Normaliza iluminação sem afetar fundo
```

#### 4. **Operações Morfológicas**
```
Técnicas implementadas:
  - Erosão: Remove pixels da borda (reduz máscara)
  - Dilatação: Adiciona pixels na borda (expande máscara)
  - Abertura: Erosão + Dilatação (remove ruído)
  - Fechamento: Dilatação + Erosão (preenche buracos)

Kernel: Elipse 5x5
Aplicação: Refinamento de máscaras, remoção de ruído
```

#### 5. **Segmentação por Cor (Skin Detection)**
```
Objetivo: Criar máscara automática detectando tons de pele
Método: Thresholding em espaço HSV
Range HSV para pele humana:
  - H (Hue): [0-20] tons avermelhados
  - S (Saturation): [30-255] saturação mínima
  - V (Value): [50-255] brilho mínimo
Aplicação: Segmentação automática sem detector de rostos
```

#### 6. **Filtro Gaussiano com Máscara**
```
Objetivo: Desfoque seletivo (rosto nítido, fundo borrado)
Método: Gaussian Blur aplicado com máscara inversa
Kernel: 21x21
Efeito: Simulação de profundidade de campo (efeito retrato)
```

#### 7. **Visualização e Relatório**
```
Gera automaticamente:
  - Grid visual com todas as 16 etapas de processamento
  - Histogramas comparativos (antes/depois equalização)
  - Relatório técnico (.txt) documentando cada técnica
```

### Output do Script:

O script gera:

1. **pdi_techniques_complete.png**: Visualização completa com grid 4x4
   - 16 imagens mostrando cada etapa do processamento
   - Comparações lado a lado
   - Histogramas

2. **pdi_report.txt**: Relatório técnico detalhado
   - Explicação de cada técnica
   - Parâmetros utilizados
   - Estatísticas (pixels processados, percentuais, etc.)
   - Equações matemáticas

### Exemplo de Estatísticas Geradas:

```
MÁSCARA BINÁRIA:
  Pixels ROI (rosto): 45,678
  Pixels background: 162,322
  Percentual da imagem: 22.0%

DETECÇÃO DE BORDAS:
  Bordas detectadas (>50): 12,345 pixels
  Gradiente horizontal detectado: Sobel X
  Gradiente vertical detectado: Sobel Y

DETECÇÃO DE PELE:
  Pixels de pele: 52,891
  Percentual da imagem: 25.5%
  Método: HSV Thresholding

MORFOLOGIA:
  Erosão: 41,234 pixels (redução de 4,444)
  Dilatação: 50,122 pixels (aumento de 4,444)
```

### Uso Acadêmico:

Este script é ideal para:
- **Relatórios de PDI**: Demonstra múltiplas técnicas
- **Apresentações**: Visualizações claras e profissionais
- **Compreensão**: Cada técnica é explicada com comentários
- **Experimentação**: Fácil modificar parâmetros e ver resultados

### Modificar Técnicas:

O código é educacional e permite fácil experimentação:

```python
# Exemplo: Mudar kernel morfológico
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))  # Era 5x5

# Exemplo: Mudar range de detecção de pele
lower_skin = np.array([0, 20, 40], dtype=np.uint8)  # Mais restritivo

# Exemplo: Mudar blur gaussiano
blurred = cv2.GaussianBlur(self.image, (31, 31), 0)  # Mais borrado
```

### Aplicação no Reconhecimento Facial:

Todas essas técnicas são fundamentais porque:

1. **Segmentação**: Isola rosto do fundo (reduz ruído)
2. **Normalização**: Equalização melhora iluminação variável
3. **Features**: Detecção de bordas extrai características importantes
4. **Pré-processamento**: Morfologia limpa imagens antes do treinamento
5. **Robustez**: Detecção de pele funciona em diferentes condições

## 📈 Melhorando o Modelo

Se o modelo não estiver performando bem:

### 1. Aumentar Dataset
- Colete mais fotos da pessoa autorizada
- Adicione mais exemplos de pessoas não autorizadas
- Varie condições de iluminação

### 2. Balancear Classes
```bash
# Verifique balanceamento
ls -1 dataset/autorizado/ | wc -l
ls -1 dataset/nao_autorizado/ | wc -l

# Devem ser similares (±20%)
```

### 3. Ajustar Treinamento
```bash
# Mais épocas
python scripts/train_model.py --epochs 100

# Batch size menor (se tiver pouca memória)
python scripts/train_model.py --batch-size 16

# Batch size maior (se tiver muita memória)
python scripts/train_model.py --batch-size 64
```

### 4. Data Augmentation
O script já aplica automaticamente:
- Rotação (±20°)
- Deslocamento horizontal/vertical
- Zoom
- Espelhamento horizontal

## 🔍 Troubleshooting

### Erro: "Out of Memory"
```bash
# Reduza batch size
python scripts/train_model.py --batch-size 16
```

### Erro: "No module named 'tensorflow'"
```bash
pip install tensorflow
```

### Modelo com baixa acurácia
1. Verifique balanceamento do dataset
2. Colete mais fotos (mínimo 500 de cada classe)
3. Treine por mais épocas
4. Verifique qualidade das fotos

### Modelo muito grande para ESP32
```bash
# Use quantização mais agressiva
python scripts/convert_to_tflite.py --model ./models/best_model.h5 --c-array
```

## 📋 Checklist Completo

- [ ] Coletar 10.000+ fotos com ESP32_CAM_DATABASE
- [ ] Instalar dependências Python
- [ ] Preparar dataset (classificar rostos)
- [ ] Verificar balanceamento de classes
- [ ] Treinar modelo (acurácia > 90%)
- [ ] Analisar gráficos de treinamento
- [ ] Converter para TFLite
- [ ] Testar modelo com imagens
- [ ] Testar modelo com câmera
- [ ] Verificar tamanho do modelo (< 512KB)
- [ ] Copiar modelo para projeto ESP32

## 📊 Especificações Técnicas

### Arquitetura do Modelo
- **Base**: MobileNetV2 (Transfer Learning)
- **Input**: 160x160x3 (RGB)
- **Output**: 1 neurônio (sigmoid) - probabilidade de ser autorizado
- **Parâmetros**: ~2.5M (antes de quantização)

### Otimizações para ESP32
- Quantização int8
- Pruning automático
- Redução de precisão
- Tamanho final: ~2-3MB (sem quantização) / ~500KB-1MB (com quantização)

### Desempenho Esperado
- **Acurácia**: 85-95%
- **Precisão**: 90-98%
- **Recall**: 85-95%
- **Tempo de inferência no ESP32**: ~200-500ms por frame

## 🔗 Próximos Passos

Após treinar e converter o modelo:

1. **Criar projeto ESP32**: `ESP32_CAM_INFERENCE`
2. **Incluir TensorFlow Lite Micro**
3. **Carregar modelo treinado**
4. **Implementar sistema de controle de acesso**

## 📝 Notas Importantes

- Modelo treinado é **específico** para as pessoas do dataset
- Para adicionar novas pessoas autorizadas: **re-treinar** o modelo
- Mantenha backup dos modelos treinados
- Dataset deve ter **consentimento** das pessoas fotografadas
- Use apenas para fins autorizados e legais

## 🤝 Contribuindo

Se encontrar problemas ou tiver sugestões, abra uma issue no repositório.

## 📄 Licença

Este projeto é fornecido "como está" para fins educacionais.

---

**Desenvolvido para uso com ESP32-CAM**
