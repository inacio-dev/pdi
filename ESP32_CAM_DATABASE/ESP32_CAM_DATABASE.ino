/*
 * ESP32-CAM DATABASE - Gerador de Dataset para Treinamento
 *
 * PROPÓSITO: Gerar o máximo de fotos possível para criar um banco de dados
 *            de imagens que será usado como dataset de treinamento.
 *
 * Este código captura fotos automaticamente a cada 2 segundos com o ESP32-CAM
 * (OV2640) e salva no cartão SD. O sistema para automaticamente quando o
 * cartão de memória estiver cheio, maximizando a quantidade de imagens coletadas.
 *
 * Conexões:
 * - LED Flash: GPIO 4 (opcional)
 */

#include "esp_camera.h"
#include "FS.h"
#include "SD_MMC.h"
#include "soc/soc.h"
#include "soc/rtc_cntl_reg.h"

// Configurações
#define LED_FLASH 4
#define INTERVALO_FOTOS 2000  // Intervalo entre fotos em milissegundos (2 segundos)
#define ESPACO_MINIMO_MB 10   // Espaço mínimo em MB para continuar tirando fotos

// Configuração dos pinos da câmera para AI-THINKER ESP32-CAM
#define PWDN_GPIO_NUM     32
#define RESET_GPIO_NUM    -1
#define XCLK_GPIO_NUM      0
#define SIOD_GPIO_NUM     26
#define SIOC_GPIO_NUM     27
#define Y9_GPIO_NUM       35
#define Y8_GPIO_NUM       34
#define Y7_GPIO_NUM       39
#define Y6_GPIO_NUM       36
#define Y5_GPIO_NUM       21
#define Y4_GPIO_NUM       19
#define Y3_GPIO_NUM       18
#define Y2_GPIO_NUM        5
#define VSYNC_GPIO_NUM    25
#define HREF_GPIO_NUM     23
#define PCLK_GPIO_NUM     22

int contadorFotos = 0;
unsigned long ultimaFoto = 0;
bool cartaoCheio = false;

void setup() {
  Serial.begin(115200);
  Serial.println("\n========================================");
  Serial.println("ESP32-CAM DATABASE - Gerador de Dataset");
  Serial.println("========================================");
  Serial.println("\nIniciando sistema...");

  // Desabilita detector de brownout
  WRITE_PERI_REG(RTC_CNTL_BROWN_OUT_REG, 0);

  // Configura LED flash
  pinMode(LED_FLASH, OUTPUT);
  digitalWrite(LED_FLASH, LOW);

  // Inicializa câmera
  if (!inicializarCamera()) {
    Serial.println("Falha ao inicializar câmera!");
    ESP.restart();
  }

  // Inicializa cartão SD
  if (!SD_MMC.begin()) {
    Serial.println("Falha ao montar cartão SD!");
    return;
  }

  uint8_t cardType = SD_MMC.cardType();
  if (cardType == CARD_NONE) {
    Serial.println("Nenhum cartão SD encontrado!");
    return;
  }

  Serial.println("Cartão SD montado com sucesso!");
  Serial.print("Tipo do cartão: ");
  if (cardType == CARD_MMC) {
    Serial.println("MMC");
  } else if (cardType == CARD_SD) {
    Serial.println("SDSC");
  } else if (cardType == CARD_SDHC) {
    Serial.println("SDHC");
  }

  uint64_t cardSize = SD_MMC.cardSize() / (1024 * 1024);
  Serial.printf("Tamanho do cartão SD: %lluMB\n", cardSize);

  Serial.println("\n========================================");
  Serial.println("SISTEMA PRONTO - Coleta de Dataset");
  Serial.println("========================================");
  Serial.println("Modo: Captura automática contínua");
  Serial.println("Intervalo: 2 segundos entre fotos");
  Serial.println("Objetivo: Maximizar quantidade de imagens");
  Serial.println("\nIniciando coleta de imagens...\n");
}

void loop() {
  // Se o cartão está cheio, para de tirar fotos
  if (cartaoCheio) {
    delay(1000);
    return;
  }

  // Verifica se já passou o intervalo de tempo
  unsigned long agora = millis();
  if (agora - ultimaFoto >= INTERVALO_FOTOS) {
    // Verifica espaço disponível no cartão
    uint64_t espacoLivre = SD_MMC.totalBytes() - SD_MMC.usedBytes();
    uint64_t espacoLivreMB = espacoLivre / (1024 * 1024);

    Serial.printf("\nEspaço livre: %lluMB\n", espacoLivreMB);

    // Verifica se há espaço suficiente
    if (espacoLivreMB < ESPACO_MINIMO_MB) {
      Serial.println("\n========================================");
      Serial.println("COLETA DE DATASET FINALIZADA!");
      Serial.println("========================================");
      Serial.println("Motivo: Cartão SD cheio");
      Serial.printf("Total de imagens coletadas: %d\n", contadorFotos);
      Serial.println("Dataset pronto para uso em treinamento!");
      Serial.println("========================================");
      cartaoCheio = true;
      return;
    }

    Serial.printf("[Dataset #%d] Capturando imagem...", contadorFotos + 1);

    // Acende LED flash
    digitalWrite(LED_FLASH, HIGH);
    delay(100);

    // Tira a foto
    tirarFoto();

    // Apaga LED flash
    digitalWrite(LED_FLASH, LOW);

    // Atualiza tempo da última foto
    ultimaFoto = agora;
  }

  delay(100);
}

bool inicializarCamera() {
  camera_config_t config;
  config.ledc_channel = LEDC_CHANNEL_0;
  config.ledc_timer = LEDC_TIMER_0;
  config.pin_d0 = Y2_GPIO_NUM;
  config.pin_d1 = Y3_GPIO_NUM;
  config.pin_d2 = Y4_GPIO_NUM;
  config.pin_d3 = Y5_GPIO_NUM;
  config.pin_d4 = Y6_GPIO_NUM;
  config.pin_d5 = Y7_GPIO_NUM;
  config.pin_d6 = Y8_GPIO_NUM;
  config.pin_d7 = Y9_GPIO_NUM;
  config.pin_xclk = XCLK_GPIO_NUM;
  config.pin_pclk = PCLK_GPIO_NUM;
  config.pin_vsync = VSYNC_GPIO_NUM;
  config.pin_href = HREF_GPIO_NUM;
  config.pin_sscb_sda = SIOD_GPIO_NUM;
  config.pin_sscb_scl = SIOC_GPIO_NUM;
  config.pin_pwdn = PWDN_GPIO_NUM;
  config.pin_reset = RESET_GPIO_NUM;
  config.xclk_freq_hz = 20000000;
  config.pixel_format = PIXFORMAT_JPEG;

  // Configuração de qualidade
  if (psramFound()) {
    config.frame_size = FRAMESIZE_UXGA;  // 1600x1200
    config.jpeg_quality = 10;             // 0-63, menor = melhor qualidade
    config.fb_count = 2;
  } else {
    config.frame_size = FRAMESIZE_SVGA;   // 800x600
    config.jpeg_quality = 12;
    config.fb_count = 1;
  }

  // Inicializa câmera
  esp_err_t err = esp_camera_init(&config);
  if (err != ESP_OK) {
    Serial.printf("Erro ao inicializar câmera: 0x%x\n", err);
    return false;
  }

  // Ajustes do sensor
  sensor_t * s = esp_camera_sensor_get();
  s->set_brightness(s, 0);     // -2 a 2
  s->set_contrast(s, 0);       // -2 a 2
  s->set_saturation(s, 0);     // -2 a 2
  s->set_special_effect(s, 0); // 0 = Nenhum
  s->set_whitebal(s, 1);       // 0 = desabilita, 1 = habilita
  s->set_awb_gain(s, 1);       // 0 = desabilita, 1 = habilita
  s->set_wb_mode(s, 0);        // 0 a 4
  s->set_exposure_ctrl(s, 1);  // 0 = desabilita, 1 = habilita
  s->set_aec2(s, 0);           // 0 = desabilita, 1 = habilita
  s->set_ae_level(s, 0);       // -2 a 2
  s->set_aec_value(s, 300);    // 0 a 1200
  s->set_gain_ctrl(s, 1);      // 0 = desabilita, 1 = habilita
  s->set_agc_gain(s, 0);       // 0 a 30
  s->set_gainceiling(s, (gainceiling_t)0); // 0 a 6
  s->set_bpc(s, 0);            // 0 = desabilita, 1 = habilita
  s->set_wpc(s, 1);            // 0 = desabilita, 1 = habilita
  s->set_raw_gma(s, 1);        // 0 = desabilita, 1 = habilita
  s->set_lenc(s, 1);           // 0 = desabilita, 1 = habilita
  s->set_hmirror(s, 0);        // 0 = desabilita, 1 = habilita
  s->set_vflip(s, 0);          // 0 = desabilita, 1 = habilita
  s->set_dcw(s, 1);            // 0 = desabilita, 1 = habilita
  s->set_colorbar(s, 0);       // 0 = desabilita, 1 = habilita

  Serial.println("Câmera inicializada com sucesso!");
  return true;
}

void tirarFoto() {
  // Captura frame
  camera_fb_t * fb = esp_camera_fb_get();
  if (!fb) {
    Serial.println("Falha ao capturar imagem!");
    return;
  }

  // Gera nome do arquivo
  contadorFotos++;
  String nomeFoto = "/foto_" + String(contadorFotos) + ".jpg";

  // Salva no cartão SD
  fs::FS &fs = SD_MMC;
  File arquivo = fs.open(nomeFoto.c_str(), FILE_WRITE);

  if (!arquivo) {
    Serial.println("Falha ao abrir arquivo para escrita!");
    esp_camera_fb_return(fb);
    return;
  }

  arquivo.write(fb->buf, fb->len);
  arquivo.close();

  Serial.printf(" OK! (%s - %d bytes)\n", nomeFoto.c_str(), fb->len);

  // Libera memória
  esp_camera_fb_return(fb);
}
