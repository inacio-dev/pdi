# CLAUDE.md - Contexto do Projeto

Este arquivo fornece contexto completo sobre o projeto para assistentes de IA (Claude) e desenvolvedores.

## 📋 Visão Geral do Projeto

**Nome:** Sistema de Reconhecimento Facial com ESP32-CAM
**Tipo:** Projeto acadêmico de PDI (Processamento Digital de Imagens)
**Objetivo:** Sistema completo end-to-end de reconhecimento facial em dispositivo embarcado
**Linguagens:** C++ (Arduino), Python
**Hardware:** ESP32-CAM AI-THINKER com OV2640

### Propósito Acadêmico

Este projeto foi desenvolvido para demonstrar:
- Técnicas de Processamento Digital de Imagens (PDI)
- Uso de máscaras em segmentação de imagens
- Deep Learning em dispositivos embarcados
- Pipeline completo de ML: coleta → treinamento → inferência
- Transfer Learning com MobileNetV2
- Quantização de modelos para IoT

## 🏗️ Arquitetura do Sistema

### Fluxo de Dados

```
┌─────────────────────────────────────────────────────────────┐
│                    ETAPA 1: COLETA                          │
│  ESP32_CAM_DATABASE                                         │
│  ┌──────────┐    ┌──────────┐    ┌──────────────┐         │
│  │ ESP32-CAM├───►│ Captura  ├───►│  Cartão SD   │         │
│  │  OV2640  │    │  2fps    │    │ 10.000+ fotos│         │
│  └──────────┘    └──────────┘    └──────┬───────┘         │
└────────────────────────────────────────────┼────────────────┘
                                            │
                                            ▼
┌─────────────────────────────────────────────────────────────┐
│                  ETAPA 2: TREINAMENTO                       │
│  FACE_RECOGNITION_TRAINING                                  │
│  ┌──────────┐    ┌──────────┐    ┌──────────────┐         │
│  │ Prepare  ├───►│  Train   ├───►│  Convert     │         │
│  │ Dataset  │    │MobileNetV2    │  to TFLite   │         │
│  │ Manual   │    │Acurácia:90%│  │  Quantize    │         │
│  └──────────┘    └──────────┘    └──────┬───────┘         │
│                                          │                  │
│  ┌──────────────────────────────────────┘                  │
│  │ face_recognition_model.h (500KB-1MB)                    │
│  └──────┬──────────────────────────────────────────────────┘
└─────────┼───────────────────────────────────────────────────┘
          │
          ▼
┌─────────────────────────────────────────────────────────────┐
│                  ETAPA 3: INFERÊNCIA                        │
│  ESP32_CAM_INFERENCE                                        │
│  ┌──────────┐    ┌──────────┐    ┌──────────────┐         │
│  │ ESP32-CAM├───►│ TFLite   ├───►│   Serial     │         │
│  │ Captura  │    │ Micro    │    │  ✓ APROVADO  │         │
│  │ 160x160  │    │ ~300ms   │    │  ✗ REPROVADO │         │
│  └──────────┘    └──────────┘    └──────────────┘         │
└─────────────────────────────────────────────────────────────┘
```

## 📁 Estrutura de Diretórios Detalhada

```
pdi/
│
├── README.md                         # Documentação principal do projeto
├── CLAUDE.md                         # Este arquivo - contexto para IA
├── .gitignore                        # Ignora imagens e modelos
│
├── ESP32_CAM_DATABASE/               # ═══ MÓDULO 1: COLETA ═══
│   │
│   ├── ESP32_CAM_DATABASE.ino       # Código Arduino principal
│   │   ├── Funções:
│   │   │   ├── setup()              # Inicializa câmera e SD
│   │   │   ├── loop()               # Captura a cada 2s
│   │   │   ├── inicializarCamera()  # Config OV2640
│   │   │   └── tirarFoto()          # Salva JPEG no SD
│   │   │
│   │   ├── Hardware:
│   │   │   ├── Câmera: OV2640 (UXGA 1600x1200)
│   │   │   ├── SD: FAT32, via SDMMC
│   │   │   └── LED Flash: GPIO 4
│   │   │
│   │   └── Configurações:
│   │       ├── INTERVALO_FOTOS: 2000ms
│   │       └── ESPACO_MINIMO_MB: 10MB
│   │
│   ├── README.md                     # Manual de uso da coleta
│   │   ├── Instruções de hardware
│   │   ├── Upload do código
│   │   ├── Estimativas de capacidade
│   │   └── Troubleshooting
│   │
│   └── .gitignore                    # Ignora *.jpg, *.png, dataset/
│
│
├── FACE_RECOGNITION_TRAINING/       # ═══ MÓDULO 2: TREINAMENTO ═══
│   │
│   ├── dataset/                      # Dataset organizado (criado ao executar)
│   │   ├── autorizado/              # Rostos da pessoa autorizada
│   │   │   └── face_00001.jpg ... face_NNNNN.jpg
│   │   ├── nao_autorizado/          # Rostos de outras pessoas
│   │   │   └── face_00001.jpg ... face_NNNNN.jpg
│   │   └── sem_rosto_detectado/     # Imagens rejeitadas
│   │       └── (imagens sem rosto)
│   │
│   ├── models/                       # Modelos treinados (criado ao treinar)
│   │   ├── best_model_TIMESTAMP.h5  # Melhor modelo Keras
│   │   ├── final_model_TIMESTAMP.h5 # Modelo final
│   │   ├── face_recognition_model.tflite  # TFLite quantizado
│   │   ├── face_recognition_model.h       # Array C para ESP32
│   │   ├── training_history_*.png   # Gráficos de treinamento
│   │   └── evaluation_report_*.txt  # Métricas de avaliação
│   │
│   ├── pdi_results/                  # Resultados de PDI (criado ao executar demo)
│   │   ├── pdi_techniques_complete.png  # Grid 4x4 de técnicas
│   │   └── pdi_report.txt           # Relatório técnico
│   │
│   ├── scripts/                      # Scripts Python
│   │   │
│   │   ├── prepare_dataset.py       # ───── SCRIPT 1 ─────
│   │   │   ├── Classe: DatasetPreparer
│   │   │   ├── Detector: MTCNN
│   │   │   ├── Função: detect_and_extract_face()
│   │   │   ├── Output: dataset/{autorizado,nao_autorizado}/
│   │   │   ├── Interativo: Usuário classifica cada rosto
│   │   │   └── Estatísticas: Taxa de aproveitamento
│   │   │
│   │   ├── train_model.py           # ───── SCRIPT 2 ─────
│   │   │   ├── Classe: FaceRecognitionTrainer
│   │   │   ├── Modelo: MobileNetV2 (Transfer Learning)
│   │   │   ├── Input: 160x160x3 RGB
│   │   │   ├── Output: 1 neurônio sigmoid (binário)
│   │   │   ├── Data Augmentation: rotação, shift, zoom, flip
│   │   │   ├── Callbacks: ModelCheckpoint, EarlyStopping
│   │   │   ├── Métricas: Accuracy, Precision, Recall
│   │   │   └── Output: .h5, gráficos, relatórios
│   │   │
│   │   ├── convert_to_tflite.py     # ───── SCRIPT 3 ─────
│   │   │   ├── Classe: ModelConverter
│   │   │   ├── Input: .h5 (Keras)
│   │   │   ├── Quantização: int8 (para ESP32)
│   │   │   ├── Output: .tflite + .h (array C)
│   │   │   ├── Redução: ~73% de tamanho
│   │   │   └── Testes: Verifica compatibilidade ESP32
│   │   │
│   │   ├── test_model.py            # ───── SCRIPT 4 ─────
│   │   │   ├── Classe: FaceRecognitionTester
│   │   │   ├── Modos: Imagem única ou câmera
│   │   │   ├── Detector: MTCNN
│   │   │   ├── Inferência: Keras model
│   │   │   └── Output: APROVADO/REPROVADO + confiança
│   │   │
│   │   └── pdi_masks_demo.py        # ───── SCRIPT 5 (PDI) ─────
│   │       ├── Classe: PDIMasksDemo
│   │       ├── Técnicas implementadas:
│   │       │   1. Máscara Binária (segmentação ROI)
│   │       │   2. Detecção de Bordas (Sobel Gx, Gy)
│   │       │   3. Equalização CLAHE
│   │       │   4. Morfologia (erosão, dilatação, abertura, fechamento)
│   │       │   5. Segmentação HSV (skin detection)
│   │       │   6. Filtro Gaussiano (blur seletivo)
│   │       │   7. Visualização completa
│   │       ├── Output: Grid 4x4 (16 imagens)
│   │       ├── Relatório: Equações e estatísticas
│   │       └── Propósito: Demonstração educacional PDI
│   │
│   ├── requirements.txt              # Dependências Python
│   │   ├── tensorflow>=2.10.0
│   │   ├── keras>=2.10.0
│   │   ├── opencv-python>=4.7.0
│   │   ├── mtcnn>=0.1.1
│   │   ├── numpy, pandas, matplotlib
│   │   └── scikit-learn, tqdm
│   │
│   ├── README.md                     # Manual completo de treinamento
│   │   ├── Instalação de dependências
│   │   ├── Guia passo a passo
│   │   ├── Seção PDI detalhada
│   │   ├── Troubleshooting
│   │   └── Especificações técnicas
│   │
│   └── .gitignore                    # Ignora dataset/, models/, *.jpg, *.h5
│
│
└── ESP32_CAM_INFERENCE/              # ═══ MÓDULO 3: INFERÊNCIA ═══
    │
    ├── ESP32_CAM_INFERENCE.ino      # Código Arduino principal
    │   ├── Bibliotecas:
    │   │   ├── esp_camera.h         # Controle da câmera
    │   │   ├── TensorFlowLite_ESP32.h  # TFLite Micro
    │   │   └── face_recognition_model.h # Modelo
    │   │
    │   ├── Configurações:
    │   │   ├── IMG_WIDTH: 160
    │   │   ├── IMG_HEIGHT: 160
    │   │   ├── CONFIDENCE_THRESHOLD: 0.7 (70%)
    │   │   ├── inferenceInterval: 500ms
    │   │   └── kTensorArenaSize: 400KB
    │   │
    │   ├── Funções principais:
    │   │   ├── setup()              # Inicializa câmera + TFLite
    │   │   ├── loop()               # Captura e infere a cada 500ms
    │   │   ├── setupCamera()        # Config OV2640 (QVGA 320x240)
    │   │   ├── setupTFLite()        # Carrega modelo e aloca tensors
    │   │   ├── processFrame()       # Executa inferência
    │   │   └── prepareImage()       # RGB565→RGB888, resize, normalize
    │   │
    │   ├── Fluxo de inferência:
    │   │   1. Captura frame (320x240 RGB565)
    │   │   2. Redimensiona para 160x160
    │   │   3. Converte RGB565 → RGB888
    │   │   4. Normaliza (0-255 → 0.0-1.0)
    │   │   5. Copia para tensor input
    │   │   6. interpreter->Invoke()
    │   │   7. Lê output (probabilidade 0.0-1.0)
    │   │   8. Compara com threshold
    │   │   9. Output serial: APROVADO ou REPROVADO
    │   │
    │   ├── LEDs:
    │   │   ├── LED_BUILTIN (GPIO 33): Acende durante inferência
    │   │   └── LED_FLASH (GPIO 4): Acende 200ms se APROVADO
    │   │
    │   └── Performance:
    │       ├── Tempo de inferência: 250-350ms
    │       ├── Frame rate: ~2 FPS
    │       ├── Memória RAM: ~400KB
    │       └── Memória Flash: ~3MB
    │
    ├── face_recognition_model.h     # Modelo TFLite em array C
    │   ├── Estrutura:
    │   │   ├── const unsigned char face_recognition_model[]
    │   │   └── const unsigned int face_recognition_model_len
    │   ├── Tamanho: 500KB-1MB (depende da quantização)
    │   ├── Formato: TFLite quantizado int8
    │   └── IMPORTANTE: Arquivo de exemplo, substituir pelo real
    │
    ├── README.md                     # Manual de uso completo
    │   ├── Preparação do modelo
    │   ├── Instalação de bibliotecas
    │   ├── Configuração Arduino IDE
    │   ├── Upload e uso
    │   ├── Configurações ajustáveis
    │   ├── Desempenho esperado
    │   └── Troubleshooting detalhado
    │
    ├── BIBLIOTECAS_NECESSARIAS.md   # Guia de instalação
    │   ├── ESP32 Board Support
    │   ├── TensorFlowLite_ESP32
    │   ├── Configurações Arduino IDE
    │   └── Verificação de instalação
    │
    └── .gitignore                    # Ignora face_recognition_model.h (real)

```

## 🔧 Tecnologias e Bibliotecas

### Hardware
- **ESP32-CAM AI-THINKER**: Microcontrolador com WiFi/BT e câmera
- **OV2640**: Sensor de imagem 2MP (UXGA 1600x1200)
- **PSRAM**: 4MB (essencial para TFLite)
- **Flash**: 4MB particionado (3MB para app)
- **SD Card**: FAT32 para armazenamento

### Software - ESP32 (C++)
- **Arduino IDE**: 1.8.19+
- **ESP32 Core**: 2.0.9+
- **TensorFlow Lite Micro**: Inferência on-device
- **esp_camera**: Driver oficial ESP32-CAM

### Software - Python
- **TensorFlow/Keras**: 2.10+
- **OpenCV**: Processamento de imagens
- **MTCNN**: Detecção de rostos
- **NumPy/Pandas**: Manipulação de dados
- **Matplotlib/Seaborn**: Visualizações

## 🎯 Decisões de Design Importantes

### 1. Por que MobileNetV2?
- Otimizado para dispositivos móveis/embarcados
- Depthwise Separable Convolutions (menos parâmetros)
- Boa precisão com modelo pequeno (~3MB → ~1MB quantizado)
- Suporte nativo no TFLite

### 2. Por que 160x160?
- Balanço entre acurácia e performance
- MobileNetV2 funciona bem com 160x160
- Cabe na memória do ESP32 (400KB arena)
- Tempo de inferência aceitável (~300ms)

### 3. Por que Classificação Binária?
- Simplifica o problema (1 pessoa vs. resto)
- Adequado para controle de acesso simples
- Modelo menor e mais rápido
- Mais fácil de treinar com dataset limitado

### 4. Por que Quantização int8?
- Reduz tamanho do modelo em ~75%
- Acelera inferência (operações inteiras)
- ESP32 tem suporte a int8
- Perda mínima de acurácia (<2%)

### 5. Por que MTCNN para Detecção?
- Alta precisão em detecção facial
- Detecta landmarks (olhos, nariz, boca)
- Open source e bem mantido
- Funciona bem em Python

### 6. Por que Transfer Learning?
- Menos dados necessários (500+ por classe vs. 10.000+)
- Convergência mais rápida (50 épocas vs. 200+)
- Melhor acurácia inicial
- ImageNet features são úteis para rostos

## 🔄 Fluxo de Desenvolvimento

### Caso de Uso Típico

```bash
# ═══ DIA 1: COLETA ═══
# 1. Prepare ESP32-CAM com cartão SD
# 2. Upload ESP32_CAM_DATABASE.ino
# 3. Deixe coletando por algumas horas
# 4. Resultado: 10.000+ fotos

# ═══ DIA 2: PREPARAÇÃO ═══
# 5. Configure ambiente Python
cd FACE_RECOGNITION_TRAINING
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt

# 6. (Opcional) Demo de PDI para relatório
python scripts/pdi_masks_demo.py --image exemplo.jpg --output ./pdi_results

# 7. Prepare dataset (interativo)
python scripts/prepare_dataset.py \
    --input /media/sd_card/fotos \
    --output ./dataset
# Classifique cada rosto: A (autorizado) ou N (não autorizado)

# ═══ DIA 3: TREINAMENTO ═══
# 8. Treine modelo
python scripts/train_model.py \
    --dataset ./dataset \
    --output ./models \
    --epochs 50
# Aguarde ~30min (GPU) ou ~3h (CPU)

# 9. Converta para ESP32
python scripts/convert_to_tflite.py \
    --model ./models/best_model_*.h5 \
    --output ./models \
    --c-array

# 10. Teste antes de enviar ao ESP32
python scripts/test_model.py \
    --model ./models/best_model_*.h5 \
    --camera

# ═══ DIA 4: DEPLOY ═══
# 11. Copie modelo
cp ./models/face_recognition_model.h ../ESP32_CAM_INFERENCE/

# 12. Configure Arduino IDE
# - Placa: AI Thinker ESP32-CAM
# - Partition: Huge APP (3MB No OTA)

# 13. Upload ESP32_CAM_INFERENCE.ino

# 14. Teste em tempo real
# - Abra Serial Monitor (115200)
# - Posicione rosto
# - Veja: ✓ APROVADO ou ✗ REPROVADO
```

## 📊 Métricas de Qualidade

### Dataset
- **Mínimo aceitável**: 200 fotos/classe
- **Recomendado**: 1000+ fotos/classe
- **Ideal**: 5000+ fotos/classe
- **Balanço**: Ratio 0.5-2.0 (autorizado/não autorizado)

### Treinamento
- **Acurácia**: >85% (mínimo), >90% (bom), >95% (excelente)
- **Precisão**: >90% (minimiza falsos positivos)
- **Recall**: >85% (minimiza falsos negativos)
- **Val Loss**: Deve estabilizar ou diminuir

### Inferência
- **Tempo**: <500ms (aceitável), <300ms (bom)
- **Confiança**: >70% para decisão
- **Taxa de erro**: <10% em condições normais

## 🐛 Problemas Conhecidos e Soluções

### 1. ESP32 Out of Memory
**Problema:** `AllocateTensors failed`
**Causa:** Modelo muito grande ou arena muito pequena
**Solução:**
- Partition Scheme: Huge APP (3MB)
- Reduza kTensorArenaSize se necessário
- Use quantização int8 mais agressiva

### 2. Baixa Acurácia
**Problema:** Modelo erra muito
**Causa:** Dataset insuficiente ou desbalanceado
**Solução:**
- Colete mais fotos da pessoa autorizada
- Adicione mais exemplos negativos variados
- Balance classes (50/50)
- Varie iluminação/ângulos

### 3. Inferência Lenta (>500ms)
**Problema:** ESP32 demora muito
**Causa:** Modelo não quantizado ou muito complexo
**Solução:**
- Use quantização int8
- Verifique PSRAM habilitado
- Considere reduzir resolução (mas piora acurácia)

### 4. Falsos Positivos
**Problema:** Aprova pessoas erradas
**Causa:** Threshold muito baixo ou modelo overtrained
**Solução:**
- Aumente CONFIDENCE_THRESHOLD (0.7 → 0.8)
- Adicione mais exemplos negativos variados
- Re-treine com mais regularização (dropout)

### 5. Falsos Negativos
**Problema:** Rejeita pessoa autorizada
**Causa:** Threshold muito alto ou dataset pouco variado
**Solução:**
- Diminua CONFIDENCE_THRESHOLD (0.7 → 0.6)
- Adicione mais fotos da pessoa com variação
- Treine por mais épocas

## 🚀 Melhorias Futuras Possíveis

### Curto Prazo
- [ ] Servidor web para visualização remota
- [ ] Salvar log de acessos no SD
- [ ] Buzzer para feedback sonoro
- [ ] Botão para re-treinar modelo
- [ ] Display LCD para mostrar resultado

### Médio Prazo
- [ ] Múltiplos usuários autorizados (classificação multi-classe)
- [ ] Detecção de vivacidade (anti-spoofing)
- [ ] Integração MQTT para IoT
- [ ] OTA (Over-The-Air) updates
- [ ] Dashboard web configurável

### Longo Prazo
- [ ] Edge Impulse integration
- [ ] Reconhecimento com máscaras faciais
- [ ] Detecção de emoções
- [ ] Tracking de múltiplos rostos
- [ ] Integração com sistema de fechadura

## 📝 Convenções de Código

### Arduino (C++)
```cpp
// Constantes: UPPER_SNAKE_CASE
#define LED_PIN 4
#define CONFIDENCE_THRESHOLD 0.7

// Variáveis globais: camelCase
unsigned long lastInferenceTime = 0;
int totalInferences = 0;

// Funções: camelCase
void setupCamera() { }
bool processFrame(camera_fb_t *fb) { }

// Comentários: Português OK, explicar o "porquê"
// Acende LED para indicar processamento (não apenas "acende LED")
digitalWrite(LED_BUILTIN, HIGH);
```

### Python
```python
# Classes: PascalCase
class FaceRecognitionTrainer:
    pass

# Funções/variáveis: snake_case
def prepare_dataset():
    pass

img_size = (160, 160)
batch_size = 32

# Constantes: UPPER_SNAKE_CASE
IMG_WIDTH = 160
CONFIDENCE_THRESHOLD = 0.7

# Docstrings: Explicar objetivo e parâmetros
def train_model(dataset_dir, output_dir):
    """
    Treina modelo de reconhecimento facial.

    Args:
        dataset_dir: Diretório com dataset preparado
        output_dir: Onde salvar modelos

    Returns:
        history: Histórico de treinamento
    """
```

## 🔐 Segurança e Privacidade

### Considerações Implementadas
- ✅ Dataset não vai para git (.gitignore)
- ✅ Modelos não vão para git (muito grandes)
- ✅ Processamento local (não envia fotos para nuvem)
- ✅ Não armazena rostos permanentemente (apenas no SD para treino)

### Considerações para Uso Real
- ⚠️ Obter consentimento das pessoas fotografadas
- ⚠️ Conformidade com LGPD/GDPR se aplicável
- ⚠️ Não usar para vigilância não autorizada
- ⚠️ Criptografar SD card se dados sensíveis
- ⚠️ Implementar logs de acesso

## 📚 Recursos de Aprendizado

### Conceitos Importantes
- **Transfer Learning**: Reutilizar conhecimento de ImageNet
- **Data Augmentation**: Aumentar dataset artificialmente
- **Quantização**: Reduzir precisão para ganho de performance
- **TFLite Micro**: TensorFlow para microcontroladores
- **MTCNN**: Multi-task Cascaded CNN para detecção facial
- **MobileNetV2**: Arquitetura eficiente com depthwise convolutions

### Links Úteis
- TensorFlow Lite: https://www.tensorflow.org/lite
- ESP32-CAM: https://github.com/espressif/esp32-camera
- MobileNetV2: https://arxiv.org/abs/1801.04381
- MTCNN: https://arxiv.org/abs/1604.02878

## 🤝 Como Contribuir

### Para Desenvolvedores
1. Clone o repositório
2. Leia CLAUDE.md (este arquivo) e README.md
3. Teste o pipeline completo localmente
4. Faça alterações em branch separada
5. Documente mudanças no código
6. Abra Pull Request com descrição detalhada

### Áreas que Precisam de Ajuda
- Otimização de performance no ESP32
- Melhoria de acurácia do modelo
- Detecção de vivacidade (anti-spoofing)
- Documentação de instalação para Windows
- Testes automatizados
- CI/CD pipeline

## 📞 Suporte

### Para Claude (IA)
Este arquivo fornece contexto suficiente para:
- Entender arquitetura completa
- Debug de problemas
- Sugerir melhorias
- Explicar decisões de design
- Ajudar com desenvolvimento

### Para Humanos
- Leia README.md de cada módulo
- Verifique BIBLIOTECAS_NECESSARIAS.md
- Abra issues no repositório
- Consulte logs do Serial Monitor
- Teste cada etapa isoladamente

## ✅ Checklist de Validação

Antes de considerar o projeto completo:

### Coleta
- [ ] ESP32-CAM captura fotos automaticamente
- [ ] Fotos salvas no SD com nomes sequenciais
- [ ] LED flash funciona
- [ ] Para quando SD enche
- [ ] 10.000+ fotos coletadas

### Treinamento
- [ ] Dataset preparado (500+ fotos/classe)
- [ ] Dataset balanceado (ratio 0.5-2.0)
- [ ] Modelo treinado (acurácia >85%)
- [ ] Gráficos de treinamento gerados
- [ ] Modelo convertido para TFLite
- [ ] Arquivo .h gerado
- [ ] Demo PDI executado e documentado

### Inferência
- [ ] Modelo copiado para ESP32_CAM_INFERENCE
- [ ] Código compila sem erros
- [ ] Upload bem-sucedido
- [ ] Serial Monitor mostra inicialização correta
- [ ] Inferência em tempo real funciona
- [ ] LEDs funcionam (builtin + flash)
- [ ] Resultados fazem sentido (aprova autorizado)

### Documentação
- [ ] Todos READMEs em Markdown
- [ ] .gitignore configurados
- [ ] CLAUDE.md completo
- [ ] Código comentado
- [ ] Screenshots/fotos de exemplo (se possível)

---

**Última atualização:** 2024
**Versão do projeto:** 1.0
**Status:** Completo e funcional
