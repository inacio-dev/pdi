ESP32-CAM DATABASE - GERADOR DE DATASET PARA TREINAMENTO
=========================================================

PROPÓSITO DO PROJETO:
Este código tem como objetivo GERAR O MÁXIMO DE FOTOS POSSÍVEL para criar
um banco de dados de imagens (dataset) que será utilizado como base de
treinamento para modelos de Machine Learning / Deep Learning.

O sistema captura imagens automaticamente até encher completamente o cartão
SD, maximizando a quantidade de dados coletados para treinamento.

HARDWARE UTILIZADO:
- ESP32-CAM-MB (placa com USB Tipo-C e conversor CH340 integrado)
- Câmera OV2640
- Cartão microSD (formatado em FAT32 - QUANTO MAIOR, MELHOR!)
  * Recomendado: 16GB, 32GB ou 64GB para máxima coleta de dados

INSTALAÇÃO DO ARDUINO IDE:
1. Abra Arduino IDE
2. Vá em Arquivo > Preferências
3. Em "URLs Adicionais para Gerenciadores de Placas", adicione:
   https://raw.githubusercontent.com/espressif/arduino-esp32/gh-pages/package_esp32_index.json
4. Vá em Ferramentas > Placa > Gerenciador de Placas
5. Procure por "esp32" e instale "esp32 by Espressif Systems"

CONFIGURAÇÃO DA PLACA:
1. Ferramentas > Placa > ESP32 Arduino > AI Thinker ESP32-CAM
2. Ferramentas > Porta > Selecione a porta COM do ESP32
3. Ferramentas > Upload Speed > 115200

COMO USAR:
1. Insira cartão microSD de alta capacidade no ESP32-CAM (formatado em FAT32)
2. Conecte o USB Tipo-C ao computador
3. Faça upload do código pelo Arduino IDE
4. Abra o Monitor Serial (115200 baud) para acompanhar o progresso
5. O sistema inicia automaticamente a coleta de imagens
6. Aguarde até o cartão encher completamente
7. As fotos serão salvas como foto_1.jpg, foto_2.jpg, foto_3.jpg, etc.
8. Quando finalizar, retire o cartão e transfira as imagens para seu dataset

FUNCIONAMENTO:
- Captura contínua: Uma foto a cada 2 segundos
- Verificação de espaço: Monitora espaço disponível antes de cada captura
- Parada automática: Para quando restar menos de 10MB no cartão
- LED flash (GPIO 4): Acende durante cada captura
- Feedback visual: Monitor Serial mostra progresso em tempo real

CONFIGURAÇÕES (podem ser alteradas no código):
- INTERVALO_FOTOS: Tempo entre fotos (padrão: 2000ms = 2s)
  * Diminua para coletar mais rápido (mínimo recomendado: 1000ms)
- ESPACO_MINIMO_MB: Espaço mínimo para continuar (padrão: 10MB)

ESPECIFICAÇÕES DAS IMAGENS:
- Formato: JPEG
- Resolução: UXGA (1600x1200) se houver PSRAM
            SVGA (800x600) sem PSRAM
- Qualidade: Alta (JPEG quality: 10-12)
- Localização: Raiz do cartão SD
- Nomenclatura: Sequencial (foto_1.jpg, foto_2.jpg, ...)

ESTIMATIVA DE CAPACIDADE:
Com resolução UXGA e qualidade alta, cada foto tem aproximadamente 200-400KB.
- Cartão 8GB: ~20.000 a 40.000 fotos
- Cartão 16GB: ~40.000 a 80.000 fotos
- Cartão 32GB: ~80.000 a 160.000 fotos
- Cartão 64GB: ~160.000 a 320.000 fotos

PRÓXIMOS PASSOS (após coleta):
1. Retire o cartão SD quando a coleta finalizar
2. Transfira todas as imagens para seu computador
3. Organize e rotule as imagens conforme necessário
4. Use o dataset para treinar seu modelo de ML/DL

OBSERVAÇÕES IMPORTANTES:
- O contador de fotos reinicia ao resetar o ESP32
- Não retire o cartão durante a captura
- Use fonte de alimentação estável (5V/1A mínimo)
- O Monitor Serial mostra:
  * Espaço livre restante
  * Número de fotos capturadas
  * Status de cada captura
  * Mensagem de finalização quando cartão encher

SOLUÇÃO DE PROBLEMAS:
- Se der erro no upload: Pressione o botão RST na placa
- Cartão não detectado: Certifique-se que está formatado em FAT32
- Driver não encontrado: Instale o driver CH340 para Windows
- Fotos com qualidade ruim: Use cartão SD de boa qualidade (Class 10)
- Captura muito lenta: Ajuste INTERVALO_FOTOS no código
- Espaço insuficiente: Use cartão SD de maior capacidade
