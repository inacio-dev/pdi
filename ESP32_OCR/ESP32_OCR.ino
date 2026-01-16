/**
 * ============================================================================
 * ESP32 OCR - Reconhecimento e Contagem de Múltiplos Caracteres Manuscritos
 * ============================================================================
 *
 * DESCRIÇÃO:
 * ----------
 * Sistema de OCR que reconhece e conta múltiplos caracteres desenhados em
 * uma interface web. O usuário desenha em um canvas 680x680, a imagem é
 * enviada para o ESP32 que realiza TODO o pré-processamento e inferência
 * usando TensorFlow Lite.
 *
 * ARQUITETURA (v4.0 - Multi-Char Counting):
 * -----------------------------------------
 * 1. Interface Web (HTML/JS) - Canvas 680x680 para desenho
 * 2. WebSocket - Comunicação binária entre browser e ESP32
 * 3. Pré-processamento (ESP32) - Resize, grayscale, normalização
 * 4. Inferência (TFLite) - CNN regressão multi-output (36 valores)
 * 5. Resposta JSON - Contagem de cada caractere + tempo
 *
 * FLUXO DE DADOS:
 * ---------------
 * Browser (680x680 RGBA) --WebSocket--> ESP32 (preprocessing) --> TFLite --> JSON
 *
 * SAÍDA DO MODELO:
 * ----------------
 * - 36 valores sigmóide [0, 1] representando contagem normalizada
 * - Cada valor: count_normalizado = count_real / MAX_COUNT
 * - Para obter contagem: round(valor * MAX_COUNT)
 *
 * TÉCNICAS DE PDI UTILIZADAS:
 * ---------------------------
 * 1. Conversão RGB para Grayscale (luminosidade)
 * 2. Redimensionamento bilinear (680x680 → 64x64)
 * 3. Normalização de intensidade (0-255 → 0-1)
 * 4. Quantização (para int8 se modelo quantizado)
 *
 * HARDWARE:
 * ---------
 * - ESP32 (qualquer modelo com WiFi)
 * - Recomendado: ESP32 com PSRAM para buffer de imagem
 *
 * AUTOR: Projeto PDI
 * DATA: 2024
 * VERSÃO: 4.0 (Multi-Char Counting)
 */

#include <WiFi.h>
#include <WebServer.h>
#include <WebSocketsServer.h>

// ============================================================================
// TENSORFLOW LITE MICRO
// ============================================================================
#include <TensorFlowLite_ESP32.h>
#include <tensorflow/lite/micro/all_ops_resolver.h>
#include <tensorflow/lite/micro/micro_error_reporter.h>
#include <tensorflow/lite/micro/micro_interpreter.h>
#include <tensorflow/lite/schema/schema_generated.h>

// Modelo treinado (gerado pelo script Python)
#include "ocr_model.h"

// OCR_CLASSES, OCR_NUM_CLASSES, OCR_MAX_COUNT definidos em ocr_model.h

// ============================================================================
// CONFIGURAÇÕES
// ============================================================================

// --- WiFi ---
const char* WIFI_SSID = "CARLOS ADP_2.4G";
const char* WIFI_PASS = "12991308";

// --- Imagem ---
#define INPUT_WIDTH   680   // Largura do canvas web
#define INPUT_HEIGHT  680   // Altura do canvas web
#define MODEL_SIZE    64    // Tamanho esperado pelo modelo (64x64)

// --- TensorFlow Lite ---
#define TENSOR_ARENA_SIZE (150 * 1024)  // 150KB para o modelo 64x64

// --- Timing ---
#define MIN_INFERENCE_INTERVAL 1000  // Mínimo 1 segundo entre inferências

// ============================================================================
// VARIÁVEIS GLOBAIS
// ============================================================================

WebServer server(80);
WebSocketsServer webSocket(81);

// TFLite
uint8_t* tensorArena = nullptr;
tflite::MicroInterpreter* interpreter = nullptr;
TfLiteTensor* inputTensor = nullptr;
TfLiteTensor* outputTensor = nullptr;
bool modelLoaded = false;

// Buffers de imagem
uint8_t* inputImageBuffer = nullptr;   // Imagem recebida (680x680 grayscale)
uint8_t* processedImage = nullptr;     // Imagem processada (64x64)

// Controle de tempo
unsigned long lastInferenceTime = 0;
bool processingImage = false;

// Estatísticas
unsigned long totalInferences = 0;
unsigned long totalInferenceTime = 0;

// ============================================================================
// PÁGINA WEB (HTML + CSS + JavaScript) - Interface Multi-Char Counting (Minified)
// ============================================================================

const char HTML_PAGE[] PROGMEM = R"rawliteral(
<!DOCTYPE html><html><head><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ESP32 OCR</title><style>
*{box-sizing:border-box;margin:0;padding:0}body{font-family:sans-serif;background:#1e3c72;min-height:100vh;padding:10px;display:flex;justify-content:center}
.c{display:flex;gap:20px;flex-wrap:wrap;justify-content:center}.p{background:#fff;border-radius:15px;padding:20px;box-shadow:0 5px 20px rgba(0,0,0,.3)}
.dp{width:720px}.rp{width:320px}h1{color:#1e3c72;font-size:1.5em;text-align:center;margin-bottom:10px}
h2{color:#1e3c72;font-size:1.1em;margin:15px 0 10px;border-bottom:2px solid #e0e0e0;padding-bottom:5px}
.cw{position:relative;margin:0 auto;width:680px;height:680px}
#cv{border:3px solid #1e3c72;border-radius:10px;background:#fff;cursor:crosshair;touch-action:none;display:block}
.lo{position:absolute;top:0;left:0;width:100%;height:100%;background:rgba(255,255,255,.8);display:none;justify-content:center;align-items:center;border-radius:10px;flex-direction:column}
.lo.a{display:flex}.sp{width:40px;height:40px;border:4px solid #e0e0e0;border-top-color:#1e3c72;border-radius:50%;animation:spin 1s linear infinite}
@keyframes spin{to{transform:rotate(360deg)}}
btn{padding:12px 30px;font-size:1em;border:none;border-radius:20px;cursor:pointer;background:linear-gradient(135deg,#e74c3c,#c0392b);color:#fff;font-weight:600;margin-top:15px}
.mr{background:linear-gradient(135deg,#667eea,#764ba2);border-radius:15px;padding:20px;text-align:center;color:#fff;margin-bottom:15px}
.rt{font-size:3em;font-weight:700}.rl{font-size:.85em;opacity:.9;margin-top:5px}
.mt{display:grid;gap:10px;margin-bottom:15px}.mc{background:#f8f9fa;border-radius:10px;padding:10px 12px;display:flex;justify-content:space-between;align-items:center}
.ml{color:#666;font-size:.85em}.mv{font-size:1.1em;font-weight:700;color:#1e3c72}
.cl{display:flex;flex-wrap:wrap;gap:8px;min-height:50px}
.ci{display:flex;align-items:center;background:linear-gradient(135deg,#667eea,#764ba2);border-radius:10px;padding:6px 12px;color:#fff;font-weight:700}
.ci .ch{font-size:1.5em;margin-right:6px}.ci .ct{background:rgba(255,255,255,.3);border-radius:50%;width:24px;height:24px;display:flex;align-items:center;justify-content:center;font-size:.8em}
.nc{color:#999;font-style:italic;padding:15px;text-align:center;width:100%}
.sb{display:flex;align-items:center;justify-content:center;gap:8px;margin-top:12px;padding:8px;background:#f0f0f0;border-radius:8px;font-size:.85em}
.sd{width:10px;height:10px;border-radius:50%;background:#e74c3c}.sd.cn{background:#27ae60}
</style></head><body><div class="c">
<div class="p dp"><h1>ESP32 OCR v4.0</h1>
<div class="cw"><canvas id="cv" width="680" height="680"></canvas><div class="lo" id="lo"><div class="sp"></div></div></div>
<center><btn id="clr">Limpar</btn></center>
<div class="sb"><div class="sd" id="sd"></div><span id="st">Conectando...</span></div></div>
<div class="p rp"><h2>Resultado</h2>
<div class="mr"><div class="rt" id="tot">0</div><div class="rl">Caracteres</div></div>
<div class="mt"><div class="mc"><span class="ml">Inferencia</span><span class="mv" id="ti">--</span></div>
<div class="mc"><span class="ml">Total</span><span class="mv" id="tt">--</span></div></div>
<h2>Encontrados</h2><div class="cl" id="cl"><div class="nc">Desenhe para detectar</div></div>
</div></div>
<script>
const cv=document.getElementById('cv'),cx=cv.getContext('2d'),lo=document.getElementById('lo');
let dr=false,ws=null,ok=true,to=null,lt=0;
cx.fillStyle='#fff';cx.fillRect(0,0,680,680);cx.lineCap='round';cx.lineJoin='round';cx.strokeStyle='#000';cx.lineWidth=20;
function con(){ws=new WebSocket('ws://'+location.hostname+':81');
ws.onopen=()=>{document.getElementById('sd').classList.add('cn');document.getElementById('st').textContent='Conectado';ok=true};
ws.onclose=()=>{document.getElementById('sd').classList.remove('cn');document.getElementById('st').textContent='Reconectando...';ok=false;setTimeout(con,2000)};
ws.onmessage=(e)=>{ok=true;lo.classList.remove('a');try{upd(JSON.parse(e.data))}catch(x){}};
ws.onerror=()=>{}}con();
function gp(e){const r=cv.getBoundingClientRect(),sx=cv.width/r.width,sy=cv.height/r.height,
cx=e.clientX||(e.touches&&e.touches[0].clientX),cy=e.clientY||(e.touches&&e.touches[0].clientY);
return{x:(cx-r.left)*sx,y:(cy-r.top)*sy}}
function sd(e){dr=true;const p=gp(e);cx.beginPath();cx.moveTo(p.x,p.y);e.preventDefault()}
function mv(e){if(!dr)return;const p=gp(e);cx.lineTo(p.x,p.y);cx.stroke();e.preventDefault();clearTimeout(to);to=setTimeout(snd,1000)}
function su(){if(dr){dr=false;cx.closePath()}}
cv.onmousedown=sd;cv.onmousemove=mv;cv.onmouseup=su;cv.onmouseout=su;
cv.ontouchstart=sd;cv.ontouchmove=mv;cv.ontouchend=su;
function snd(){if(!ok||!ws||ws.readyState!==1)return;const n=Date.now();if(n-lt<1000)return;ok=false;lt=n;lo.classList.add('a');
const tc=document.createElement('canvas');tc.width=64;tc.height=64;const tx=tc.getContext('2d');tx.drawImage(cv,0,0,64,64);
const id=tx.getImageData(0,0,64,64).data,gs=new Uint8Array(4096);
for(let i=0;i<4096;i++)gs[i]=Math.round(.299*id[i*4]+.587*id[i*4+1]+.114*id[i*4+2]);ws.send(gs.buffer)}
function upd(d){document.getElementById('tot').textContent=d.total||0;
document.getElementById('ti').textContent=(d.inference_ms||0)+' ms';
document.getElementById('tt').textContent=(d.total_ms||0)+' ms';
const cl=document.getElementById('cl');cl.innerHTML='';
if(d.counts&&Object.keys(d.counts).length>0){
Object.entries(d.counts).sort((a,b)=>b[1]-a[1]).forEach(([c,n])=>{
const i=document.createElement('div');i.className='ci';i.innerHTML='<span class="ch">'+c+'</span><span class="ct">'+n+'</span>';cl.appendChild(i)})}
else{cl.innerHTML='<div class="nc">Nenhum detectado</div>'}}
document.getElementById('clr').onclick=()=>{cx.fillStyle='#fff';cx.fillRect(0,0,680,680);
document.getElementById('tot').textContent='0';document.getElementById('ti').textContent='--';
document.getElementById('tt').textContent='--';document.getElementById('cl').innerHTML='<div class="nc">Desenhe para detectar</div>'};
</script></body></html>
)rawliteral";


// ============================================================================
// TÉCNICA 1: CONVERSÃO RGB PARA GRAYSCALE
// ============================================================================
/**
 * A imagem já chega em grayscale do JavaScript, mas se precisássemos
 * converter, usaríamos a fórmula de luminosidade:
 *
 * Gray = 0.299*R + 0.587*G + 0.114*B
 *
 * Esta fórmula considera a sensibilidade do olho humano às diferentes
 * cores (verde > vermelho > azul).
 */


// ============================================================================
// TÉCNICA 2: REDIMENSIONAMENTO BILINEAR
// ============================================================================
/**
 * Redimensiona imagem de 680x680 para 64x64 usando interpolação bilinear.
 *
 * A interpolação bilinear considera os 4 pixels vizinhos e calcula
 * uma média ponderada baseada na distância:
 *
 *   P1 ---- P2
 *   |   x   |
 *   |       |
 *   P3 ---- P4
 *
 * valor = P1*(1-dx)*(1-dy) + P2*dx*(1-dy) + P3*(1-dx)*dy + P4*dx*dy
 *
 * @param src Imagem de origem (680x680)
 * @param dst Imagem de destino (64x64)
 * @param srcW Largura da origem
 * @param srcH Altura da origem
 * @param dstW Largura do destino
 * @param dstH Altura do destino
 */
void resizeBilinear(uint8_t* src, uint8_t* dst,
                    int srcW, int srcH, int dstW, int dstH) {

    float scaleX = (float)srcW / dstW;
    float scaleY = (float)srcH / dstH;

    for (int y = 0; y < dstH; y++) {
        for (int x = 0; x < dstW; x++) {
            // Calcula posição correspondente na imagem original
            float srcX = x * scaleX;
            float srcY = y * scaleY;

            // Coordenadas dos 4 pixels vizinhos
            int x0 = (int)srcX;
            int y0 = (int)srcY;
            int x1 = min(x0 + 1, srcW - 1);
            int y1 = min(y0 + 1, srcH - 1);

            // Distâncias fracionárias
            float dx = srcX - x0;
            float dy = srcY - y0;

            // Obtém valores dos 4 pixels
            float p1 = src[y0 * srcW + x0];  // Superior esquerdo
            float p2 = src[y0 * srcW + x1];  // Superior direito
            float p3 = src[y1 * srcW + x0];  // Inferior esquerdo
            float p4 = src[y1 * srcW + x1];  // Inferior direito

            // Interpolação bilinear
            float value = p1 * (1 - dx) * (1 - dy) +
                          p2 * dx * (1 - dy) +
                          p3 * (1 - dx) * dy +
                          p4 * dx * dy;

            dst[y * dstW + x] = (uint8_t)value;
        }
    }
}


// ============================================================================
// TÉCNICA 3: NORMALIZAÇÃO PARA O MODELO
// ============================================================================
/**
 * Prepara a imagem para o modelo TFLite.
 *
 * Para modelos float32:
 *   - Normaliza pixels de [0, 255] para [0, 1]
 *
 * Para modelos int8 quantizados:
 *   - Aplica: valor_int8 = (valor_float / scale) + zero_point
 *   - Onde scale e zero_point são parâmetros de quantização do modelo
 */
void prepareInput(uint8_t* image) {
    if (inputTensor->type == kTfLiteFloat32) {
        // Modelo float32: normaliza para [0, 1]
        float* input = inputTensor->data.f;
        for (int i = 0; i < MODEL_SIZE * MODEL_SIZE; i++) {
            input[i] = image[i] / 255.0f;
        }
        Serial.println("  Input preparado (float32)");

    } else if (inputTensor->type == kTfLiteInt8) {
        // Modelo int8: aplica quantização
        int8_t* input = inputTensor->data.int8;
        float scale = inputTensor->params.scale;
        int32_t zeroPoint = inputTensor->params.zero_point;

        for (int i = 0; i < MODEL_SIZE * MODEL_SIZE; i++) {
            float normalized = image[i] / 255.0f;
            int32_t quantized = (int32_t)(normalized / scale + zeroPoint);
            // Clamp para range int8
            quantized = max(-128, min(127, quantized));
            input[i] = (int8_t)quantized;
        }
        Serial.printf("  Input preparado (int8, scale=%.6f, zp=%d)\n", scale, zeroPoint);
    }
}


// ============================================================================
// TÉCNICA 4: PROCESSAMENTO DE SAÍDA - CONTAGEM MULTI-CARACTERE
// ============================================================================
/**
 * Processa a saída do modelo de regressão multi-output.
 *
 * O modelo retorna 36 valores sigmóide [0, 1] representando
 * a contagem normalizada de cada caractere (0-9, A-Z).
 *
 * Para obter a contagem real:
 *   count = round(valor_sigmoid * OCR_MAX_COUNT)
 *
 * Para modelos quantizados int8, primeiro dequantiza:
 *   valor_float = (valor_int8 - zero_point) * scale
 *
 * @param counts Array de saída com contagem de cada caractere (tamanho OCR_NUM_CLASSES)
 * @return Total de caracteres detectados
 */
int processOutputCounting(int* counts) {
    // Array temporário para valores dequantizados
    float outputs[OCR_NUM_CLASSES];

    if (outputTensor->type == kTfLiteFloat32) {
        float* output = outputTensor->data.f;
        for (int i = 0; i < OCR_NUM_CLASSES; i++) {
            outputs[i] = output[i];
        }
    } else if (outputTensor->type == kTfLiteInt8) {
        int8_t* output = outputTensor->data.int8;
        float scale = outputTensor->params.scale;
        int32_t zeroPoint = outputTensor->params.zero_point;

        for (int i = 0; i < OCR_NUM_CLASSES; i++) {
            outputs[i] = (output[i] - zeroPoint) * scale;
        }
        Serial.printf("  Output dequantizado (scale=%.6f, zp=%d)\n", scale, zeroPoint);
    }

    // Converte valores normalizados para contagens
    int total = 0;
    for (int i = 0; i < OCR_NUM_CLASSES; i++) {
        // Clamp para [0, 1] e multiplica por MAX_COUNT
        float val = outputs[i];
        if (val < 0) val = 0;
        if (val > 1) val = 1;

        // Round para inteiro
        counts[i] = (int)(val * OCR_MAX_COUNT + 0.5f);
        total += counts[i];
    }

    return total;
}


// ============================================================================
// PIPELINE COMPLETO - MULTI-CHAR COUNTING
// ============================================================================
/**
 * Pipeline completo de processamento de imagem para contagem multi-caractere:
 *
 * 1. Recebe imagem 64x64 grayscale via WebSocket
 * 2. Normaliza para o formato esperado pelo modelo
 * 3. Executa inferência TFLite
 * 4. Converte saída sigmoid em contagens
 * 5. Retorna JSON com contagem de cada caractere
 */
void processImageCounting(uint8_t* image, String& jsonResponse) {
    unsigned long startTime = millis();

    Serial.println("\n========================================");
    Serial.println("PROCESSAMENTO - CONTAGEM MULTI-CHAR");
    Serial.println("========================================");

    // --- ETAPA 1: Preparação do Input ---
    Serial.println("1. Preparando input para o modelo...");
    unsigned long t0 = millis();
    prepareInput(image);
    Serial.printf("   Tempo: %lu ms\n", millis() - t0);

    // --- ETAPA 2: Inferência ---
    Serial.println("2. Executando inferencia...");
    t0 = millis();
    TfLiteStatus status = interpreter->Invoke();
    unsigned long inferenceTime = millis() - t0;

    if (status != kTfLiteOk) {
        Serial.println("   ERRO na inferencia!");
        jsonResponse = "{\"error\":\"inference_failed\"}";
        return;
    }
    Serial.printf("   Tempo: %lu ms\n", inferenceTime);

    // --- ETAPA 3: Processamento do Output ---
    Serial.println("3. Processando contagens...");
    int counts[OCR_NUM_CLASSES];
    int totalChars = processOutputCounting(counts);

    unsigned long totalTime = millis() - startTime;

    // --- ETAPA 4: Monta resposta JSON ---
    Serial.println("4. Montando resposta...");

    // Inicia JSON
    String json = "{\"counts\":{";
    bool first = true;
    int uniqueTypes = 0;

    // Adiciona apenas caracteres com contagem > 0
    for (int i = 0; i < OCR_NUM_CLASSES; i++) {
        if (counts[i] > 0) {
            if (!first) json += ",";
            json += "\"";
            json += OCR_CLASSES[i];
            json += "\":";
            json += String(counts[i]);
            first = false;
            uniqueTypes++;
        }
    }

    // Fecha JSON com metadados
    json += "},\"total\":";
    json += String(totalChars);
    json += ",\"unique_types\":";
    json += String(uniqueTypes);
    json += ",\"inference_ms\":";
    json += String(inferenceTime);
    json += ",\"total_ms\":";
    json += String(totalTime);
    json += "}";

    jsonResponse = json;

    // Log do resultado
    Serial.println("----------------------------------------");
    Serial.printf("RESULTADO: %d caracteres detectados\n", totalChars);
    Serial.print("Contagens: ");
    for (int i = 0; i < OCR_NUM_CLASSES; i++) {
        if (counts[i] > 0) {
            Serial.printf("%c=%d ", OCR_CLASSES[i], counts[i]);
        }
    }
    Serial.println();
    Serial.printf("Tempo total: %lu ms\n", totalTime);
    Serial.println("========================================\n");

    // Estatísticas
    totalInferences++;
    totalInferenceTime += inferenceTime;
}


// ============================================================================
// VISUALIZAÇÃO ASCII DA IMAGEM 64x64 (amostragem 2x2 -> 32x32)
// ============================================================================
void printImageASCII_64x64(uint8_t* img) {
    Serial.println("\nImagem 64x64 recebida (amostragem 32x32):");
    Serial.println("+--------------------------------+");
    for (int y = 0; y < 64; y += 2) {  // Amostra 1 a cada 2 linhas
        Serial.print("|");
        for (int x = 0; x < 64; x += 2) {  // Amostra 1 a cada 2 colunas
            // Média dos 4 pixels do bloco 2x2
            int sum = img[y * 64 + x] + img[y * 64 + x + 1] +
                      img[(y + 1) * 64 + x] + img[(y + 1) * 64 + x + 1];
            uint8_t pixel = sum / 4;

            // Mapeia intensidade para caracteres (branco=espaço, preto=@)
            if (pixel < 32) {
                Serial.print("@");
            } else if (pixel < 96) {
                Serial.print("#");
            } else if (pixel < 160) {
                Serial.print("+");
            } else if (pixel < 224) {
                Serial.print(".");
            } else {
                Serial.print(" ");
            }
        }
        Serial.println("|");
    }
    Serial.println("+--------------------------------+");
}


// ============================================================================
// PIPELINE DIRETO (imagem já em 64x64) - MULTI-CHAR COUNTING
// ============================================================================
void processImageDirect(uint8_t* image, String& jsonResponse) {
    Serial.println("\n========================================");
    Serial.println("PROCESSAMENTO DIRETO (64x64)");
    Serial.println("========================================");

    // --- Mostra ASCII da imagem ---
    printImageASCII_64x64(image);

    // Usa o pipeline de contagem
    processImageCounting(image, jsonResponse);
}


// ============================================================================
// WEBSOCKET HANDLER
// ============================================================================
void webSocketEvent(uint8_t num, WStype_t type, uint8_t* payload, size_t length) {
    switch (type) {
        case WStype_DISCONNECTED:
            Serial.printf("[WS] Cliente %u desconectado\n", num);
            break;

        case WStype_CONNECTED:
            Serial.printf("[WS] Cliente %u conectado\n", num);
            break;

        case WStype_BIN:
            // Recebeu imagem binária (64x64 = 4096 bytes)
            if (length == MODEL_SIZE * MODEL_SIZE) {
                Serial.printf("[WS] Recebida imagem: %d bytes\n", length);

                // Copia diretamente para buffer processado (já vem 64x64)
                memcpy(processedImage, payload, length);

                // Processa
                String response;
                processImageDirect(processedImage, response);

                // Envia resposta
                webSocket.sendTXT(num, response);
            } else {
                Serial.printf("[WS] Tamanho inesperado: %d (esperado: %d)\n",
                              length, MODEL_SIZE * MODEL_SIZE);
            }
            break;
    }
}


// ============================================================================
// INICIALIZAÇÃO DO TENSORFLOW LITE
// ============================================================================
void setupTFLite() {
    Serial.println("\n========================================");
    Serial.println("INICIALIZANDO TENSORFLOW LITE");
    Serial.println("========================================");

    // Aloca arena (prefere PSRAM se disponível)
    if (psramFound()) {
        tensorArena = (uint8_t*)ps_malloc(TENSOR_ARENA_SIZE);
        Serial.printf("Tensor Arena: %d KB (PSRAM)\n", TENSOR_ARENA_SIZE / 1024);
    } else {
        tensorArena = (uint8_t*)malloc(TENSOR_ARENA_SIZE);
        Serial.printf("Tensor Arena: %d KB (RAM interna)\n", TENSOR_ARENA_SIZE / 1024);
    }

    if (!tensorArena) {
        Serial.println("ERRO: Falha ao alocar tensor arena!");
        return;
    }

    // Carrega modelo
    const tflite::Model* model = tflite::GetModel(ocr_model);
    if (model->version() != TFLITE_SCHEMA_VERSION) {
        Serial.printf("ERRO: Versao do modelo incompativel (%d vs %d)\n",
                      model->version(), TFLITE_SCHEMA_VERSION);
        return;
    }
    Serial.printf("Modelo carregado: %d bytes\n", ocr_model_len);

    // Resolver de operações
    static tflite::AllOpsResolver resolver;

    // Error reporter
    static tflite::MicroErrorReporter micro_error_reporter;

    // Cria interpreter
    static tflite::MicroInterpreter static_interpreter(
        model, resolver, tensorArena, TENSOR_ARENA_SIZE, &micro_error_reporter);
    interpreter = &static_interpreter;

    // Aloca tensores
    if (interpreter->AllocateTensors() != kTfLiteOk) {
        Serial.println("ERRO: Falha ao alocar tensores!");
        return;
    }

    // Obtém ponteiros para tensores
    inputTensor = interpreter->input(0);
    outputTensor = interpreter->output(0);

    // Info dos tensores
    Serial.println("Tensores alocados:");
    Serial.printf("  Input:  [%d, %d, %d, %d] tipo=%d\n",
                  inputTensor->dims->data[0],
                  inputTensor->dims->data[1],
                  inputTensor->dims->data[2],
                  inputTensor->dims->data[3],
                  inputTensor->type);
    Serial.printf("  Output: [%d, %d] tipo=%d\n",
                  outputTensor->dims->data[0],
                  outputTensor->dims->data[1],
                  outputTensor->type);
    Serial.printf("  Classes: %d\n", OCR_NUM_CLASSES);
    Serial.printf("  Max Count: %d\n", OCR_MAX_COUNT);
    Serial.println("  Tipo: Multi-Char Counting (regressao)");

    modelLoaded = true;
    Serial.println("TensorFlow Lite inicializado com sucesso!");
    Serial.println("========================================\n");
}


// ============================================================================
// SETUP
// ============================================================================
void setup() {
    Serial.begin(115200);
    delay(1000);

    Serial.println("\n");
    Serial.println("+========================================+");
    Serial.println("|  ESP32 OCR v4.0 - Multi-Char Counting  |");
    Serial.println("+========================================+");
    Serial.println();

    // --- Aloca buffers de imagem ---
    Serial.println("Alocando buffers de imagem...");

    if (psramFound()) {
        Serial.printf("PSRAM disponivel: %d KB\n", ESP.getPsramSize() / 1024);
        inputImageBuffer = (uint8_t*)ps_malloc(INPUT_WIDTH * INPUT_HEIGHT);
        processedImage = (uint8_t*)ps_malloc(MODEL_SIZE * MODEL_SIZE);
    } else {
        Serial.println("PSRAM nao disponivel, usando RAM interna");
        inputImageBuffer = (uint8_t*)malloc(INPUT_WIDTH * INPUT_HEIGHT);
        processedImage = (uint8_t*)malloc(MODEL_SIZE * MODEL_SIZE);
    }

    if (!inputImageBuffer || !processedImage) {
        Serial.println("ERRO: Falha ao alocar buffers!");
        while(1) delay(1000);
    }

    Serial.printf("Buffer entrada: %d KB (680x680)\n", INPUT_WIDTH * INPUT_HEIGHT / 1024);
    Serial.printf("Buffer processado: %d bytes (64x64)\n", MODEL_SIZE * MODEL_SIZE);

    // --- Scan de Redes WiFi ---
    Serial.println("\n========================================");
    Serial.println("ESCANEANDO REDES WiFi...");
    Serial.println("========================================");

    WiFi.mode(WIFI_STA);
    WiFi.disconnect();
    delay(100);

    int numNetworks = WiFi.scanNetworks();

    if (numNetworks == 0) {
        Serial.println("Nenhuma rede encontrada!");
    } else {
        Serial.printf("Encontradas %d redes:\n\n", numNetworks);
        Serial.println("  #  | RSSI | CH | SSID");
        Serial.println("-----|------|----|---------------------------------");

        bool targetFound = false;
        for (int i = 0; i < numNetworks; i++) {
            String ssid = WiFi.SSID(i);
            int rssi = WiFi.RSSI(i);
            int channel = WiFi.channel(i);

            // Marca se é a rede alvo
            char marker = ' ';
            if (ssid == WIFI_SSID) {
                marker = '*';
                targetFound = true;
            }

            Serial.printf(" %c%2d | %4d | %2d | %s\n", marker, i + 1, rssi, channel, ssid.c_str());
        }

        Serial.println("-----|------|----|---------------------------------");
        if (targetFound) {
            Serial.printf("(*) Rede alvo '%s' ENCONTRADA!\n", WIFI_SSID);
        } else {
            Serial.printf("(!) Rede alvo '%s' NAO ENCONTRADA!\n", WIFI_SSID);
            Serial.println("    Verifique o nome da rede (SSID) no codigo.");
        }
    }
    Serial.println();

    // --- Conectar WiFi ---
    Serial.printf("Conectando WiFi: %s", WIFI_SSID);
    WiFi.begin(WIFI_SSID, WIFI_PASS);

    int attempts = 0;
    while (WiFi.status() != WL_CONNECTED && attempts < 30) {
        delay(500);
        Serial.print(".");
        attempts++;
    }

    if (WiFi.status() == WL_CONNECTED) {
        Serial.println(" OK!");
        Serial.print("IP: ");
        Serial.println(WiFi.localIP());
    } else {
        Serial.println(" FALHOU!");
        Serial.printf("Status: %d\n", WiFi.status());
        Serial.println("Codigos de status:");
        Serial.println("  0 = WL_IDLE_STATUS");
        Serial.println("  1 = WL_NO_SSID_AVAIL");
        Serial.println("  2 = WL_SCAN_COMPLETED");
        Serial.println("  3 = WL_CONNECTED");
        Serial.println("  4 = WL_CONNECT_FAILED");
        Serial.println("  5 = WL_CONNECTION_LOST");
        Serial.println("  6 = WL_DISCONNECTED");
        Serial.println("\nReiniciando em 5 segundos...");
        delay(5000);
        ESP.restart();
    }

    // --- TensorFlow Lite ---
    setupTFLite();

    // --- WebServer ---
    server.on("/", []() {
        server.send_P(200, "text/html", HTML_PAGE);
    });
    server.begin();
    Serial.println("WebServer iniciado na porta 80");

    // --- WebSocket ---
    webSocket.begin();
    webSocket.onEvent(webSocketEvent);
    Serial.println("WebSocket iniciado na porta 81");

    // --- Pronto ---
    Serial.println("\n+========================================+");
    Serial.println("|           SISTEMA PRONTO!              |");
    Serial.println("+========================================+");
    Serial.printf("\nAcesse: http://%s\n\n", WiFi.localIP().toString().c_str());
}


// ============================================================================
// LOOP
// ============================================================================
void loop() {
    server.handleClient();
    webSocket.loop();
}
