/*
 * ESP32-CAM INFERENCE - Reconhecimento Facial em Tempo Real
 * ==========================================================
 *
 * Este código realiza reconhecimento facial em tempo real usando
 * modelo TensorFlow Lite treinado.
 *
 * Funcionalidades:
 * - Captura de vídeo em tempo real
 * - Detecção de rostos
 * - Inferência com rede neural
 * - Classificação: APROVADO ou REPROVADO
 * - Output via Serial
 *
 * Hardware:
 * - ESP32-CAM AI-THINKER
 * - Câmera OV2640
 */

#include "esp_camera.h"
#include "soc/soc.h"
#include "soc/rtc_cntl_reg.h"

// TensorFlow Lite Micro
#include <TensorFlowLite_ESP32.h>
#include "tensorflow/lite/micro/all_ops_resolver.h"
#include "tensorflow/lite/micro/micro_error_reporter.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"

// Modelo treinado (será substituído pelo modelo real)
#include "face_recognition_model.h"

// Configuração dos pinos da câmera (AI-THINKER ESP32-CAM)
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

// LED indicadores
#define LED_FLASH    4
#define LED_BUILTIN 33

// Configurações do modelo
#define IMG_WIDTH  160
#define IMG_HEIGHT 160
#define IMG_CHANNELS 3

// Threshold de confiança
#define CONFIDENCE_THRESHOLD 0.7  // 70% de confiança mínima

// TensorFlow Lite
namespace {
  tflite::ErrorReporter* error_reporter = nullptr;
  const tflite::Model* model = nullptr;
  tflite::MicroInterpreter* interpreter = nullptr;
  TfLiteTensor* input = nullptr;
  TfLiteTensor* output = nullptr;

  // Arena para alocação de memória do TFLite
  constexpr int kTensorArenaSize = 400 * 1024;  // 400KB
  uint8_t tensor_arena[kTensorArenaSize];
}

// Variáveis globais
unsigned long lastInferenceTime = 0;
unsigned long inferenceInterval = 500;  // Inferência a cada 500ms
int totalInferences = 0;
int approvedCount = 0;
int rejectedCount = 0;


void setup() {
  Serial.begin(115200);
  Serial.println("\n========================================");
  Serial.println("ESP32-CAM INFERENCE");
  Serial.println("Reconhecimento Facial em Tempo Real");
  Serial.println("========================================\n");

  // Desabilita detector de brownout
  WRITE_PERI_REG(RTC_CNTL_BROWN_OUT_REG, 0);

  // Configura LEDs
  pinMode(LED_FLASH, OUTPUT);
  pinMode(LED_BUILTIN, OUTPUT);
  digitalWrite(LED_FLASH, LOW);
  digitalWrite(LED_BUILTIN, LOW);

  // Inicializa câmera
  Serial.println("1. Inicializando câmera...");
  if (!setupCamera()) {
    Serial.println("ERRO: Falha ao inicializar câmera!");
    ESP.restart();
  }
  Serial.println("   ✓ Câmera inicializada\n");

  // Inicializa TensorFlow Lite
  Serial.println("2. Inicializando TensorFlow Lite...");
  if (!setupTFLite()) {
    Serial.println("ERRO: Falha ao inicializar TensorFlow Lite!");
    ESP.restart();
  }
  Serial.println("   ✓ TensorFlow Lite inicializado\n");

  // Sistema pronto
  Serial.println("========================================");
  Serial.println("SISTEMA PRONTO - Reconhecimento Ativo");
  Serial.println("========================================");
  Serial.println("Modo: Tempo Real");
  Serial.println("Intervalo: 500ms entre inferências");
  Serial.printf("Threshold: %.0f%% de confiança\n", CONFIDENCE_THRESHOLD * 100);
  Serial.println("\nAguardando rostos...\n");

  // Pisca LED para indicar pronto
  for (int i = 0; i < 3; i++) {
    digitalWrite(LED_BUILTIN, HIGH);
    delay(100);
    digitalWrite(LED_BUILTIN, LOW);
    delay(100);
  }
}


void loop() {
  unsigned long currentTime = millis();

  // Verifica se é hora de fazer nova inferência
  if (currentTime - lastInferenceTime >= inferenceInterval) {
    lastInferenceTime = currentTime;

    // Captura frame
    camera_fb_t *fb = esp_camera_fb_get();
    if (!fb) {
      Serial.println("⚠️  Falha ao capturar frame");
      return;
    }

    // Processa e faz inferência
    processFrame(fb);

    // Libera frame buffer
    esp_camera_fb_return(fb);
  }

  // Pequeno delay para evitar watchdog
  delay(10);
}


bool setupCamera() {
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
  config.pixel_format = PIXFORMAT_RGB565;  // RGB para TensorFlow

  // Configuração otimizada para reconhecimento
  if (psramFound()) {
    config.frame_size = FRAMESIZE_QVGA;  // 320x240 (depois reduz para 160x160)
    config.jpeg_quality = 12;
    config.fb_count = 2;
  } else {
    config.frame_size = FRAMESIZE_QQVGA;  // 160x120
    config.jpeg_quality = 12;
    config.fb_count = 1;
  }

  // Inicializa câmera
  esp_err_t err = esp_camera_init(&config);
  if (err != ESP_OK) {
    Serial.printf("   ✗ Erro ao inicializar: 0x%x\n", err);
    return false;
  }

  // Ajustes do sensor
  sensor_t *s = esp_camera_sensor_get();
  s->set_brightness(s, 0);     // -2 a 2
  s->set_contrast(s, 0);       // -2 a 2
  s->set_saturation(s, 0);     // -2 a 2
  s->set_whitebal(s, 1);       // Auto white balance
  s->set_awb_gain(s, 1);       // Auto white balance gain
  s->set_exposure_ctrl(s, 1);  // Auto exposure
  s->set_aec2(s, 0);           // AEC DSP
  s->set_gain_ctrl(s, 1);      // Auto gain
  s->set_hmirror(s, 0);        // Espelhar horizontal
  s->set_vflip(s, 0);          // Inverter vertical

  return true;
}


bool setupTFLite() {
  // Setup do error reporter
  static tflite::MicroErrorReporter micro_error_reporter;
  error_reporter = &micro_error_reporter;

  // Carrega modelo
  model = tflite::GetModel(face_recognition_model);
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    Serial.printf("   ✗ Versão do modelo incompatível!\n");
    Serial.printf("     Modelo: %d, Esperado: %d\n",
                  model->version(), TFLITE_SCHEMA_VERSION);
    return false;
  }

  // Resolver de operações
  static tflite::AllOpsResolver resolver;

  // Cria interpreter
  static tflite::MicroInterpreter static_interpreter(
      model, resolver, tensor_arena, kTensorArenaSize, error_reporter);
  interpreter = &static_interpreter;

  // Aloca tensors
  TfLiteStatus allocate_status = interpreter->AllocateTensors();
  if (allocate_status != kTfLiteOk) {
    Serial.println("   ✗ Falha ao alocar tensors!");
    return false;
  }

  // Obtém ponteiros de input e output
  input = interpreter->input(0);
  output = interpreter->output(0);

  // Verifica dimensões do input
  Serial.printf("   Dimensões do modelo:\n");
  Serial.printf("     Input: [%d, %d, %d, %d]\n",
                input->dims->data[0], input->dims->data[1],
                input->dims->data[2], input->dims->data[3]);
  Serial.printf("     Output: [%d, %d]\n",
                output->dims->data[0], output->dims->data[1]);

  // Verifica uso de memória
  Serial.printf("   Memória alocada: %d bytes\n",
                interpreter->arena_used_bytes());

  return true;
}


void processFrame(camera_fb_t *fb) {
  totalInferences++;

  // Acende LED para indicar processamento
  digitalWrite(LED_BUILTIN, HIGH);

  unsigned long startTime = millis();

  // Redimensiona e prepara imagem para o modelo
  prepareImage(fb);

  // Executa inferência
  TfLiteStatus invoke_status = interpreter->Invoke();
  if (invoke_status != kTfLiteOk) {
    Serial.println("⚠️  Erro na inferência!");
    digitalWrite(LED_BUILTIN, LOW);
    return;
  }

  // Obtém resultado
  float confidence = output->data.f[0];  // Probabilidade de ser autorizado
  bool isApproved = confidence >= CONFIDENCE_THRESHOLD;

  unsigned long inferenceTime = millis() - startTime;

  // Atualiza estatísticas
  if (isApproved) {
    approvedCount++;
  } else {
    rejectedCount++;
  }

  // Output no Serial
  Serial.println("----------------------------------------");
  if (isApproved) {
    Serial.println("✓ APROVADO");
    Serial.printf("  Confiança: %.1f%%\n", confidence * 100);

    // Acende LED flash para indicar aprovação
    digitalWrite(LED_FLASH, HIGH);
    delay(200);
    digitalWrite(LED_FLASH, LOW);
  } else {
    Serial.println("✗ REPROVADO");
    Serial.printf("  Confiança: %.1f%%\n", (1.0 - confidence) * 100);
  }

  Serial.printf("  Tempo de inferência: %lu ms\n", inferenceTime);
  Serial.printf("  Total: %d | Aprovados: %d | Reprovados: %d\n",
                totalInferences, approvedCount, rejectedCount);
  Serial.println("----------------------------------------\n");

  digitalWrite(LED_BUILTIN, LOW);
}


void prepareImage(camera_fb_t *fb) {
  /*
   * Prepara imagem para inferência:
   * 1. Converte RGB565 para RGB888
   * 2. Redimensiona para 160x160
   * 3. Normaliza valores (0-255 -> 0.0-1.0)
   * 4. Copia para tensor de input
   */

  // Obtém dimensões do frame
  int fb_width = fb->width;
  int fb_height = fb->height;

  // Calcula step para redimensionamento (simples downsampling)
  float x_step = (float)fb_width / IMG_WIDTH;
  float y_step = (float)fb_height / IMG_HEIGHT;

  // Preenche tensor de input
  for (int y = 0; y < IMG_HEIGHT; y++) {
    for (int x = 0; x < IMG_WIDTH; x++) {
      // Calcula posição no frame original
      int src_x = (int)(x * x_step);
      int src_y = (int)(y * y_step);
      int src_idx = (src_y * fb_width + src_x) * 2;  // RGB565 = 2 bytes/pixel

      // Converte RGB565 para RGB888
      uint16_t pixel = (fb->buf[src_idx + 1] << 8) | fb->buf[src_idx];
      uint8_t r = ((pixel >> 11) & 0x1F) << 3;
      uint8_t g = ((pixel >> 5) & 0x3F) << 2;
      uint8_t b = (pixel & 0x1F) << 3;

      // Índice no tensor (formato: [batch, height, width, channels])
      int tensor_idx = (y * IMG_WIDTH + x) * IMG_CHANNELS;

      // Normaliza e copia para tensor
      // Modelo espera valores float entre 0.0 e 1.0
      input->data.f[tensor_idx + 0] = r / 255.0f;  // R
      input->data.f[tensor_idx + 1] = g / 255.0f;  // G
      input->data.f[tensor_idx + 2] = b / 255.0f;  // B
    }
  }
}
