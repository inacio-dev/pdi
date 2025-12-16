BIBLIOTECAS NECESSÁRIAS PARA ESP32-CAM INFERENCE
================================================

INSTALAÇÃO VIA ARDUINO IDE:
============================

1. ESP32 BOARD SUPPORT
   ----------------------
   Arquivo > Preferências > URLs Adicionais:
   https://raw.githubusercontent.com/espressif/arduino-esp32/gh-pages/package_esp32_index.json

   Ferramentas > Placa > Gerenciador de Placas
   Procure: "esp32"
   Instale: "esp32 by Espressif Systems" (versão 2.0.x ou superior)

2. TENSORFLOW LITE MICRO FOR ESP32
   ---------------------------------
   Sketch > Incluir Biblioteca > Gerenciar Bibliotecas
   Procure: "TensorFlowLite_ESP32"
   Instale: "TensorFlowLite_ESP32 by tanakamasayuki"

   Ou instale manualmente:
   https://github.com/tanakamasayuki/Arduino_TensorFlowLite_ESP32
   - Baixe o ZIP
   - Sketch > Incluir Biblioteca > Adicionar Biblioteca .ZIP

BIBLIOTECAS JÁ INCLUÍDAS NO ESP32 CORE:
========================================

Estas bibliotecas já vêm com o ESP32 board support:
- esp_camera.h        (controle da câmera)
- soc/soc.h           (registradores do sistema)
- soc/rtc_cntl_reg.h  (controle RTC)

VERIFICAR INSTALAÇÃO:
=====================

No Arduino IDE, após instalar as bibliotecas:

1. Ferramentas > Placa > ESP32 Arduino > AI Thinker ESP32-CAM
   (Se aparecer, ESP32 core está instalado corretamente)

2. Arquivo > Exemplos > TensorFlowLite_ESP32
   (Se aparecer exemplos, TFLite está instalado)

3. Tente compilar (Ctrl+R) o código ESP32_CAM_INFERENCE.ino
   - Se compilar sem erros: ✓ Todas bibliotecas OK
   - Se der erro "No such file": Instale biblioteca faltante

CONFIGURAÇÕES IMPORTANTES:
==========================

Ferramentas > Configurações:

- Placa: "AI Thinker ESP32-CAM"
- Upload Speed: "115200"
- CPU Frequency: "240MHz (WiFi/BT)"
- Flash Frequency: "80MHz"
- Flash Mode: "QIO"
- Flash Size: "4MB (32Mb)"
- Partition Scheme: "Huge APP (3MB No OTA/1MB SPIFFS)" ← IMPORTANTE!
- Core Debug Level: "Nenhum" (ou "Info" para debug)
- PSRAM: "Enabled"

VERSÕES TESTADAS:
=================

- Arduino IDE: 1.8.19 / 2.x
- ESP32 Core: 2.0.9 ou superior
- TensorFlowLite_ESP32: 1.0.0 ou superior

LINKS ÚTEIS:
============

ESP32 Board Support:
https://github.com/espressif/arduino-esp32

TensorFlow Lite Micro:
https://github.com/tanakamasayuki/Arduino_TensorFlowLite_ESP32

Documentação ESP32-CAM:
https://randomnerdtutorials.com/esp32-cam-ai-thinker-pinout/

TROUBLESHOOTING:
================

Erro: "esp_camera.h: No such file or directory"
  → ESP32 core não instalado ou placa errada selecionada

Erro: "TensorFlowLite_ESP32.h: No such file or directory"
  → Biblioteca TFLite não instalada

Erro: "Sketch too big"
  → Selecione Partition Scheme: "Huge APP (3MB No OTA)"

Erro ao fazer upload:
  → Verifique se USB está conectado
  → Verifique porta COM selecionada
  → Pressione botão RST no ESP32-CAM-MB
