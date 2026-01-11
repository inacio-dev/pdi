# Sistema de Reconhecimento de Caracteres Manuscritos com ESP32

Sistema de OCR para caracteres manuscritos desenhados em interface web, com inferencia rodando 100% no ESP32.

## Estrutura do Projeto

```
pdi/
├── scripts/                     # Treinamento (Python - roda no PC)
│   ├── generate_dataset.py      # Gera dataset sintetico
│   ├── train_model.py           # Treina a CNN
│   └── convert_to_tflite.py     # Converte para ESP32
│
├── fonts/                       # Fontes para geracao do dataset
├── dataset/                     # Dataset gerado (train/val)
├── models/                      # Modelos treinados
│
└── ESP32_OCR/                   # Inferencia (Arduino - roda no ESP32)
    ├── ESP32_OCR.ino            # Codigo principal + interface web
    └── ocr_model.h              # Modelo (copiar apos treinar)
```

---

## PASSO A PASSO COMPLETO

### Passo 1: Preparar Fontes

Coloque fontes TTF/OTF na pasta `fonts/`.

**IMPORTANTE:** Remova fontes com watermarks:
```bash
cd fonts
rm -f *DEMO* *PERSONAL_USE* *demo* *trial*
```

---

### Passo 2: Gerar Dataset Sintetico

```bash
python scripts/generate_dataset.py -o ./dataset -n 3000
```

Isso cria `dataset/train/` e `dataset/val/` com imagens 64x64 de cada classe (0-9, A-Z).

---

### Passo 3: Treinar o Modelo

```bash
python scripts/train_model.py -d ./dataset -e 30
```

**Saidas:**
- `models/final_model_TIMESTAMP.keras` - Modelo treinado
- `models/class_mapping.txt` - Mapeamento de classes

**Acuracia esperada:** 95-98%

---

### Passo 4: Converter para ESP32

```bash
python scripts/convert_to_tflite.py -m ./models/final_model_*.keras -o ./models -q int8
```

**IMPORTANTE:** Sempre use `-q int8` para compatibilidade com ESP32.

**Saidas:**
- `models/ocr_model.tflite` - Modelo TFLite
- `models/ocr_model.h` - Array C para ESP32

---

### Passo 5: Copiar Modelo para ESP32

```bash
cp ./models/ocr_model.h ./ESP32_OCR/
```

---

### Passo 6: Configurar Arduino IDE

1. **Instalar ESP32 Board Support**:
   - Arquivo > Preferencias > URLs Adicionais:
   ```
   https://raw.githubusercontent.com/espressif/arduino-esp32/gh-pages/package_esp32_index.json
   ```
   - Ferramentas > Placa > Gerenciador de Placas > Instalar "ESP32"

2. **Instalar Bibliotecas**:
   - Sketch > Incluir Biblioteca > Gerenciar Bibliotecas
   - Buscar e instalar:
     - `TensorFlowLite_ESP32`
     - `WebSockets` (por Markus Sattler)

3. **Configurar placa**:
   - Placa: **ESP32 Dev Module** (ou sua placa especifica)
   - Partition Scheme: **Huge APP (3MB No OTA/1MB SPIFFS)**
   - PSRAM: **Enabled** (se disponivel)

---

### Passo 7: Configurar WiFi

Edite `ESP32_OCR.ino` e altere:

```cpp
const char* WIFI_SSID = "SuaRedeWiFi";
const char* WIFI_PASS = "SuaSenha";
```

---

### Passo 8: Upload para ESP32

1. Abrir `ESP32_OCR/ESP32_OCR.ino`
2. Fazer upload
3. Abrir Serial Monitor (115200 baud)
4. Anotar o IP exibido

---

### Passo 9: Usar o Sistema

1. Acesse `http://IP_DO_ESP32` no browser
2. Desenhe um caractere no canvas
3. Aguarde 1 segundo (debounce)
4. Veja o resultado na tela

---

## Resumo dos Comandos

```bash
# 1. Preparar fontes (remover watermarks)
cd fonts && rm -f *DEMO* *PERSONAL_USE* && cd ..

# 2. Gerar dataset
python scripts/generate_dataset.py -o ./dataset -n 3000

# 3. Treinar
python scripts/train_model.py -d ./dataset -e 30

# 4. Converter (SEMPRE -q int8)
python scripts/convert_to_tflite.py -m ./models/final_model_*.keras -o ./models -q int8

# 5. Copiar para ESP32
cp ./models/ocr_model.h ./ESP32_OCR/

# 6. Upload via Arduino IDE
```

---

## Especificacoes Tecnicas

### Modelo CNN
- **Input:** 64x64x1 (grayscale)
- **Arquitetura:** Conv(16) -> Conv(32) -> Conv(64) -> Conv(64) -> Dense(128) -> Dense(36)
- **Output:** 36 classes (0-9, A-Z)
- **Tamanho:** ~100-150KB (quantizado int8)

### Interface Web
- **Canvas:** 680x680 pixels
- **Comunicacao:** WebSocket binario
- **Dados enviados:** 4096 bytes (64x64 grayscale)

### ESP32
- **Tensor Arena:** 150KB
- **Portas:** 80 (HTTP), 81 (WebSocket)
- **Tempo de inferencia:** ~50-100ms

---

## Troubleshooting

**"Baixa acuracia no treinamento"**
- Remova fontes com watermarks (DEMO, PERSONAL_USE)
- Reduza distorcoes no `generate_dataset.py`

**"Erro float16 na conversao"**
- Mixed Precision ja foi desabilitado no train_model.py
- Sempre use `-q int8` na conversao

**"OCR_CLASSES duplicado"**
- Remova a definicao de OCR_CLASSES do .ino
- Ela ja esta definida em ocr_model.h

**"Memoria insuficiente"**
- Use Partition "Huge APP (3MB)"
- Habilite PSRAM se disponivel

**"WebSocket desconectando"**
- Verifique se o resize esta correto (64x64)
- Dados devem ter exatamente 4096 bytes

---

## Hardware Testado

- ESP32 DevKit v1
- ESP32-CAM AI Thinker
- ESP32-WROOM-32

---

## Licenca

Projeto academico de PDI (Processamento Digital de Imagens).
