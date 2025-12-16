ESP32-CAM INFERENCE - RECONHECIMENTO FACIAL EM TEMPO REAL
==========================================================

PROPÓSITO:
Este código executa reconhecimento facial em TEMPO REAL no ESP32-CAM
usando o modelo TensorFlow Lite treinado na pasta FACE_RECOGNITION_TRAINING.

O sistema captura vídeo continuamente e classifica rostos como:
  ✓ APROVADO   - Pessoa autorizada reconhecida
  ✗ REPROVADO  - Pessoa não autorizada ou não reconhecida

HARDWARE NECESSÁRIO:
- ESP32-CAM AI-THINKER com câmera OV2640
- ESP32-CAM-MB (placa programadora com USB Tipo-C)
- Fonte 5V/2A (via USB ou externa)

SOFTWARE NECESSÁRIO:
- Arduino IDE 1.8.19 ou superior
- ESP32 Board Support Package
- Biblioteca TensorFlowLite_ESP32

INSTALAÇÃO DAS BIBLIOTECAS:
============================

1. INSTALAR ESP32 NO ARDUINO IDE:
   - Abra Arduino IDE
   - Arquivo > Preferências
   - Em "URLs Adicionais para Gerenciadores de Placas", adicione:
     https://raw.githubusercontent.com/espressif/arduino-esp32/gh-pages/package_esp32_index.json
   - Ferramentas > Placa > Gerenciador de Placas
   - Procure "esp32" e instale "esp32 by Espressif Systems"

2. INSTALAR TENSORFLOW LITE MICRO:
   - Sketch > Incluir Biblioteca > Gerenciar Bibliotecas
   - Procure "TensorFlowLite_ESP32"
   - Instale a biblioteca mais recente

   OU baixe manualmente:
   https://github.com/tanakamasayuki/Arduino_TensorFlowLite_ESP32

PREPARAÇÃO DO MODELO:
=====================

IMPORTANTE: O arquivo face_recognition_model.h incluído é apenas um EXEMPLO.
Você DEVE substituí-lo pelo modelo real treinado.

PASSO 1: Treinar o modelo
--------------------------
cd FACE_RECOGNITION_TRAINING

# Prepare o dataset
python scripts/prepare_dataset.py \
  --input /caminho/para/fotos/ESP32_CAM_DATABASE \
  --output ./dataset

# Treine
python scripts/train_model.py \
  --dataset ./dataset \
  --output ./models \
  --epochs 50

PASSO 2: Converter para TFLite
-------------------------------
python scripts/convert_to_tflite.py \
  --model ./models/best_model_TIMESTAMP.h5 \
  --output ./models \
  --c-array

Isso gera: models/face_recognition_model.h

PASSO 3: Copiar modelo para ESP32
----------------------------------
cp FACE_RECOGNITION_TRAINING/models/face_recognition_model.h \
   ESP32_CAM_INFERENCE/

CONFIGURAÇÃO DO ARDUINO IDE:
=============================

1. CONFIGURAR PLACA:
   - Ferramentas > Placa > ESP32 Arduino > AI Thinker ESP32-CAM

2. CONFIGURAR PARTIÇÃO:
   - Ferramentas > Partition Scheme > Huge APP (3MB No OTA/1MB SPIFFS)
   (O modelo precisa de espaço!)

3. CONFIGURAR PORTA:
   - Ferramentas > Porta > Selecione a porta COM do ESP32-CAM-MB

4. CONFIGURAR UPLOAD:
   - Ferramentas > Upload Speed > 115200

UPLOAD DO CÓDIGO:
=================

1. Conecte ESP32-CAM-MB via USB ao computador
2. Abra ESP32_CAM_INFERENCE.ino no Arduino IDE
3. Verifique se o modelo foi copiado (face_recognition_model.h)
4. Clique em "Upload" (ou Ctrl+U)
5. Aguarde compilação e upload (pode demorar 2-3 minutos)

COMO USAR:
==========

1. Após upload, abra o Monitor Serial (115200 baud)

2. Você verá a inicialização:
   ========================================
   ESP32-CAM INFERENCE
   Reconhecimento Facial em Tempo Real
   ========================================

   1. Inicializando câmera...
      ✓ Câmera inicializada

   2. Inicializando TensorFlow Lite...
      Dimensões do modelo:
        Input: [1, 160, 160, 3]
        Output: [1, 1]
      Memória alocada: 389456 bytes
      ✓ TensorFlow Lite inicializado

   ========================================
   SISTEMA PRONTO - Reconhecimento Ativo
   ========================================
   Modo: Tempo Real
   Intervalo: 500ms entre inferências
   Threshold: 70% de confiança

   Aguardando rostos...

3. Posicione um rosto na frente da câmera

4. O sistema analisará a cada 500ms e mostrará:

   ----------------------------------------
   ✓ APROVADO
     Confiança: 94.3%
     Tempo de inferência: 287 ms
     Total: 1 | Aprovados: 1 | Reprovados: 0
   ----------------------------------------

   OU

   ----------------------------------------
   ✗ REPROVADO
     Confiança: 87.6%
     Tempo de inferência: 291 ms
     Total: 2 | Aprovados: 1 | Reprovados: 1
   ----------------------------------------

INDICADORES LED:
================

LED Embutido (GPIO 33):
  - Acende durante processamento/inferência
  - Pisca 3x na inicialização (sistema pronto)

LED Flash (GPIO 4):
  - Acende por 200ms quando rosto APROVADO é detectado
  - Permanece apagado para REPROVADO

CONFIGURAÇÕES AJUSTÁVEIS:
==========================

No código ESP32_CAM_INFERENCE.ino, você pode ajustar:

1. INTERVALO DE INFERÊNCIA (linha ~71):
   unsigned long inferenceInterval = 500;  // 500ms

   - Valores menores = mais rápido, mais uso de CPU
   - Valores maiores = menos frequente, economiza energia
   - Recomendado: 300-1000ms

2. THRESHOLD DE CONFIANÇA (linha ~56):
   #define CONFIDENCE_THRESHOLD 0.7  // 70%

   - Valores maiores = mais rigoroso (menos falsos positivos)
   - Valores menores = mais permissivo (menos falsos negativos)
   - Recomendado: 0.6-0.8 (60%-80%)

3. TAMANHO DO TENSOR ARENA (linha ~64):
   constexpr int kTensorArenaSize = 400 * 1024;  // 400KB

   - Se der erro "Out of memory": reduza
   - Se der erro "Arena too small": aumente
   - Depende do tamanho do modelo

DESEMPENHO ESPERADO:
====================

Frame Rate: ~2 FPS (1 inferência a cada 500ms)
Tempo de Inferência: 250-350ms por frame
Acurácia: 85-95% (depende da qualidade do treinamento)
Memória RAM usada: ~400KB para TFLite
Memória Flash: ~3MB (código + modelo)

RESOLUÇÃO DE PROBLEMAS:
=======================

ERRO: "Falha ao inicializar câmera"
  Solução: Verifique conexões da câmera, reinicie ESP32

ERRO: "Versão do modelo incompatível"
  Solução: Reconverta modelo com mesma versão do TFLite
           Verifique versão no Python: tensorflow.__version__
           Verifique versão no ESP32: TensorFlowLite_ESP32

ERRO: "Falha ao alocar tensors" ou "Out of memory"
  Solução:
    1. Reduza kTensorArenaSize
    2. Use Partition Scheme maior (Huge APP)
    3. Reduza complexidade do modelo (re-treine com menos camadas)

ERRO: "Arena too small"
  Solução: Aumente kTensorArenaSize (mas cuidado com RAM disponível)

Inferências muito lentas (>500ms):
  Solução:
    1. Modelo muito grande - re-treine com MobileNetV2 menor
    2. Use quantização int8 na conversão
    3. Reduza resolução de entrada (mas piora acurácia)

Muitos falsos positivos (aprova quando não deveria):
  Solução:
    1. Aumente CONFIDENCE_THRESHOLD
    2. Treine com mais exemplos de pessoas NÃO autorizadas
    3. Varie condições de iluminação no dataset

Muitos falsos negativos (rejeita quando deveria aprovar):
  Solução:
    1. Diminua CONFIDENCE_THRESHOLD
    2. Treine com mais exemplos da pessoa autorizada
    3. Varie ângulos e expressões no dataset

FLUXO COMPLETO DO PROJETO:
==========================

1. ESP32_CAM_DATABASE
   └─> Coleta 10.000+ fotos do ambiente real

2. FACE_RECOGNITION_TRAINING
   ├─> Classifica fotos (autorizado/não autorizado)
   ├─> Treina rede neural MobileNetV2
   ├─> Converte para TFLite quantizado
   └─> Gera face_recognition_model.h

3. ESP32_CAM_INFERENCE (VOCÊ ESTÁ AQUI)
   ├─> Carrega modelo treinado
   ├─> Captura vídeo em tempo real
   ├─> Executa inferência (250-350ms)
   └─> Classifica: APROVADO ou REPROVADO

APLICAÇÕES PRÁTICAS:
====================

- Controle de acesso residencial
- Portaria eletrônica
- Registro de presença
- Segurança básica
- Projetos acadêmicos de IoT/IA

LIMITAÇÕES:
===========

- Reconhece apenas 1 pessoa autorizada (modelo binário)
- Performance depende de iluminação
- Não funciona bem com óculos escuros/máscaras
- Distância recomendada: 30cm-1m da câmera
- Ângulo: frontal ou até ±30° de inclinação

PRÓXIMAS MELHORIAS:
===================

- Adicionar servidor web para visualização remota
- Salvar log de acessos no cartão SD
- Integrar com sistema de fechadura eletrônica
- Adicionar buzzer para feedback sonoro
- Implementar múltiplos usuários autorizados
- Enviar notificações via WiFi/MQTT

SUPORTE:
========

Se encontrar problemas:
1. Verifique Monitor Serial para mensagens de erro
2. Confirme que modelo foi treinado e copiado corretamente
3. Teste modelo no computador antes de enviar ao ESP32
4. Verifique versões das bibliotecas

---

Desenvolvido para uso com ESP32-CAM AI-THINKER
Modelo treinado com TensorFlow/Keras + TFLite Micro
