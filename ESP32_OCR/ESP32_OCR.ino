/**
 * ============================================================================
 * ESP32 OCR - Reconhecimento de Caracteres Manuscritos
 * ============================================================================
 *
 * DESCRIÇÃO:
 * ----------
 * Sistema de OCR que reconhece caracteres desenhados em uma interface web.
 * O usuário desenha em um canvas 680x680, a imagem é enviada para o ESP32
 * que realiza TODO o pré-processamento e classificação usando TensorFlow Lite.
 *
 * ARQUITETURA:
 * ------------
 * 1. Interface Web (HTML/JS) - Canvas 680x680 para desenho
 * 2. WebSocket - Comunicação binária entre browser e ESP32
 * 3. Pré-processamento (ESP32) - Resize, grayscale, normalização
 * 4. Inferência (TFLite) - CNN para classificação
 * 5. Resposta JSON - Caractere + confiança + tempo
 *
 * FLUXO DE DADOS:
 * ---------------
 * Browser (680x680 RGBA) --WebSocket--> ESP32 (preprocessing) --> TFLite --> JSON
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

// OCR_CLASSES definido em ocr_model.h

// ============================================================================
// CONFIGURAÇÕES
// ============================================================================

// --- WiFi ---
const char* WIFI_SSID = "ORBE-IPHONE DE LUCAS ";
const char* WIFI_PASS = "Valentina.2025";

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
// PÁGINA WEB (HTML + CSS + JavaScript)
// ============================================================================

const char HTML_PAGE[] PROGMEM = R"rawliteral(
<!DOCTYPE html>
<html lang="pt-BR">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>ESP32 OCR - Reconhecimento de Caracteres</title>
    <style>
        * { box-sizing: border-box; margin: 0; padding: 0; }

        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%);
            min-height: 100vh;
            padding: 20px;
            display: flex;
            justify-content: center;
            align-items: flex-start;
        }

        .container {
            display: flex;
            gap: 30px;
            max-width: 1200px;
            flex-wrap: wrap;
            justify-content: center;
        }

        .panel {
            background: white;
            border-radius: 20px;
            padding: 25px;
            box-shadow: 0 10px 40px rgba(0,0,0,0.3);
        }

        .draw-panel {
            width: 730px;
        }

        .result-panel {
            width: 350px;
        }

        h1 {
            color: #1e3c72;
            font-size: 1.8em;
            margin-bottom: 5px;
            text-align: center;
        }

        h2 {
            color: #1e3c72;
            font-size: 1.3em;
            margin-bottom: 15px;
            padding-bottom: 10px;
            border-bottom: 2px solid #e0e0e0;
        }

        .subtitle {
            color: #666;
            text-align: center;
            margin-bottom: 20px;
            font-size: 0.95em;
        }

        /* Canvas de desenho */
        .canvas-wrapper {
            position: relative;
            margin: 0 auto;
            width: 680px;
            height: 680px;
        }

        #drawCanvas {
            border: 3px solid #1e3c72;
            border-radius: 15px;
            background: white;
            cursor: crosshair;
            touch-action: none;
            display: block;
        }

        .loading-overlay {
            position: absolute;
            top: 0;
            left: 0;
            width: 100%;
            height: 100%;
            background: rgba(255,255,255,0.8);
            display: none;
            justify-content: center;
            align-items: center;
            border-radius: 15px;
            flex-direction: column;
        }

        .loading-overlay.active {
            display: flex;
        }

        .spinner {
            width: 60px;
            height: 60px;
            border: 5px solid #e0e0e0;
            border-top-color: #1e3c72;
            border-radius: 50%;
            animation: spin 1s linear infinite;
        }

        @keyframes spin {
            to { transform: rotate(360deg); }
        }

        .loading-text {
            margin-top: 15px;
            color: #1e3c72;
            font-weight: bold;
        }

        /* Botões */
        .buttons {
            display: flex;
            gap: 15px;
            margin-top: 20px;
            justify-content: center;
        }

        button {
            padding: 15px 35px;
            font-size: 1.1em;
            border: none;
            border-radius: 30px;
            cursor: pointer;
            transition: all 0.3s ease;
            font-weight: 600;
        }

        button:hover {
            transform: translateY(-3px);
            box-shadow: 0 8px 25px rgba(0,0,0,0.2);
        }

        button:disabled {
            opacity: 0.5;
            cursor: not-allowed;
            transform: none;
        }

        #clearBtn {
            background: linear-gradient(135deg, #e74c3c 0%, #c0392b 100%);
            color: white;
        }

        /* Resultado principal */
        .main-result {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            border-radius: 20px;
            padding: 30px;
            text-align: center;
            color: white;
            margin-bottom: 20px;
        }

        .result-char {
            font-size: 6em;
            font-weight: bold;
            text-shadow: 3px 3px 6px rgba(0,0,0,0.3);
            line-height: 1;
        }

        .result-label {
            font-size: 0.9em;
            opacity: 0.9;
            margin-top: 5px;
        }

        /* Métricas */
        .metrics {
            display: grid;
            gap: 15px;
        }

        .metric-card {
            background: #f8f9fa;
            border-radius: 12px;
            padding: 15px;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }

        .metric-label {
            color: #666;
            font-size: 0.9em;
        }

        .metric-value {
            font-size: 1.4em;
            font-weight: bold;
            color: #1e3c72;
        }

        /* Barra de confiança */
        .confidence-section {
            margin-top: 20px;
        }

        .confidence-bar-bg {
            background: #e0e0e0;
            border-radius: 10px;
            height: 25px;
            overflow: hidden;
            margin-top: 10px;
        }

        .confidence-bar-fill {
            height: 100%;
            border-radius: 10px;
            transition: width 0.5s ease, background 0.5s ease;
            display: flex;
            align-items: center;
            justify-content: flex-end;
            padding-right: 10px;
            color: white;
            font-weight: bold;
            font-size: 0.85em;
        }

        /* Top 3 predições */
        .top-predictions {
            margin-top: 20px;
        }

        .prediction-item {
            display: flex;
            align-items: center;
            padding: 10px;
            background: #f8f9fa;
            border-radius: 8px;
            margin-bottom: 8px;
        }

        .prediction-rank {
            width: 30px;
            height: 30px;
            background: #1e3c72;
            color: white;
            border-radius: 50%;
            display: flex;
            align-items: center;
            justify-content: center;
            font-weight: bold;
            margin-right: 12px;
        }

        .prediction-char {
            font-size: 1.5em;
            font-weight: bold;
            width: 40px;
        }

        .prediction-bar {
            flex: 1;
            height: 20px;
            background: #e0e0e0;
            border-radius: 10px;
            overflow: hidden;
            margin: 0 10px;
        }

        .prediction-bar-fill {
            height: 100%;
            background: linear-gradient(90deg, #667eea, #764ba2);
            border-radius: 10px;
            transition: width 0.3s ease;
        }

        .prediction-percent {
            width: 50px;
            text-align: right;
            font-weight: bold;
            color: #1e3c72;
        }

        /* Status */
        .status-bar {
            display: flex;
            align-items: center;
            justify-content: center;
            gap: 10px;
            margin-top: 15px;
            padding: 10px;
            background: #f0f0f0;
            border-radius: 10px;
            font-size: 0.9em;
        }

        .status-dot {
            width: 12px;
            height: 12px;
            border-radius: 50%;
            background: #e74c3c;
        }

        .status-dot.connected {
            background: #27ae60;
        }
    </style>
</head>
<body>
    <div class="container">
        <!-- Painel de Desenho -->
        <div class="panel draw-panel">
            <h1>✏️ ESP32 OCR</h1>
            <p class="subtitle">Desenhe um caractere (0-9 ou A-Z) no canvas abaixo</p>

            <div class="canvas-wrapper">
                <canvas id="drawCanvas" width="680" height="680"></canvas>
                <div class="loading-overlay" id="loadingOverlay">
                    <div class="spinner"></div>
                    <div class="loading-text">Processando...</div>
                </div>
            </div>

            <div class="buttons">
                <button id="clearBtn">🗑️ Limpar Canvas</button>
            </div>

            <div class="status-bar">
                <div class="status-dot" id="statusDot"></div>
                <span id="statusText">Conectando ao ESP32...</span>
            </div>
        </div>

        <!-- Painel de Resultados -->
        <div class="panel result-panel">
            <h2>📊 Resultado</h2>

            <div class="main-result">
                <div class="result-char" id="resultChar">?</div>
                <div class="result-label">Caractere Reconhecido</div>
            </div>

            <div class="metrics">
                <div class="metric-card">
                    <span class="metric-label">Confiança</span>
                    <span class="metric-value" id="confidenceValue">--%</span>
                </div>
                <div class="metric-card">
                    <span class="metric-label">Tempo de Inferência</span>
                    <span class="metric-value" id="inferenceTime">-- ms</span>
                </div>
                <div class="metric-card">
                    <span class="metric-label">Tempo Total</span>
                    <span class="metric-value" id="totalTime">-- ms</span>
                </div>
            </div>

            <div class="confidence-section">
                <h2>📈 Nível de Confiança</h2>
                <div class="confidence-bar-bg">
                    <div class="confidence-bar-fill" id="confidenceBar" style="width: 0%"></div>
                </div>
            </div>

            <div class="top-predictions">
                <h2>🏆 Top 3 Predições</h2>
                <div id="topPredictions">
                    <div class="prediction-item">
                        <div class="prediction-rank">1</div>
                        <div class="prediction-char">-</div>
                        <div class="prediction-bar"><div class="prediction-bar-fill" style="width:0%"></div></div>
                        <div class="prediction-percent">--%</div>
                    </div>
                    <div class="prediction-item">
                        <div class="prediction-rank">2</div>
                        <div class="prediction-char">-</div>
                        <div class="prediction-bar"><div class="prediction-bar-fill" style="width:0%"></div></div>
                        <div class="prediction-percent">--%</div>
                    </div>
                    <div class="prediction-item">
                        <div class="prediction-rank">3</div>
                        <div class="prediction-char">-</div>
                        <div class="prediction-bar"><div class="prediction-bar-fill" style="width:0%"></div></div>
                        <div class="prediction-percent">--%</div>
                    </div>
                </div>
            </div>
        </div>
    </div>

    <script>
        // ====================================================================
        // VARIÁVEIS GLOBAIS
        // ====================================================================
        const canvas = document.getElementById('drawCanvas');
        const ctx = canvas.getContext('2d');
        const loadingOverlay = document.getElementById('loadingOverlay');

        let isDrawing = false;
        let ws = null;
        let canSend = true;  // Controle para enviar apenas quando receber resposta
        let sendTimeout = null;
        let lastSendTime = 0;

        // ====================================================================
        // INICIALIZAÇÃO DO CANVAS
        // ====================================================================
        ctx.fillStyle = 'white';
        ctx.fillRect(0, 0, 680, 680);
        ctx.lineCap = 'round';
        ctx.lineJoin = 'round';
        ctx.strokeStyle = 'black';
        ctx.lineWidth = 25;  // Traço grosso para melhor reconhecimento

        // ====================================================================
        // WEBSOCKET - Comunicação com ESP32
        // ====================================================================
        function connectWebSocket() {
            ws = new WebSocket('ws://' + window.location.hostname + ':81');

            ws.onopen = () => {
                document.getElementById('statusDot').classList.add('connected');
                document.getElementById('statusText').textContent = 'Conectado ao ESP32';
                canSend = true;
            };

            ws.onclose = () => {
                document.getElementById('statusDot').classList.remove('connected');
                document.getElementById('statusText').textContent = 'Desconectado - Reconectando...';
                canSend = false;
                setTimeout(connectWebSocket, 2000);
            };

            ws.onmessage = (event) => {
                // Recebeu resposta - pode enviar novamente
                canSend = true;
                loadingOverlay.classList.remove('active');

                try {
                    const data = JSON.parse(event.data);
                    updateResults(data);
                } catch(e) {
                    console.error('Erro ao processar resposta:', e);
                }
            };

            ws.onerror = (error) => {
                console.error('WebSocket error:', error);
            };
        }

        connectWebSocket();

        // ====================================================================
        // FUNÇÕES DE DESENHO
        // ====================================================================
        function getPosition(e) {
            const rect = canvas.getBoundingClientRect();
            const scaleX = canvas.width / rect.width;
            const scaleY = canvas.height / rect.height;
            const clientX = e.clientX || (e.touches && e.touches[0].clientX);
            const clientY = e.clientY || (e.touches && e.touches[0].clientY);
            return {
                x: (clientX - rect.left) * scaleX,
                y: (clientY - rect.top) * scaleY
            };
        }

        function startDrawing(e) {
            isDrawing = true;
            const pos = getPosition(e);
            ctx.beginPath();
            ctx.moveTo(pos.x, pos.y);
            e.preventDefault();
        }

        function draw(e) {
            if (!isDrawing) return;
            const pos = getPosition(e);
            ctx.lineTo(pos.x, pos.y);
            ctx.stroke();
            e.preventDefault();

            // Agenda envio após parar de desenhar (debounce de 1s)
            clearTimeout(sendTimeout);
            sendTimeout = setTimeout(sendImage, 1000);
        }

        function stopDrawing() {
            if (isDrawing) {
                isDrawing = false;
                ctx.closePath();
            }
        }

        // Event listeners - Mouse
        canvas.addEventListener('mousedown', startDrawing);
        canvas.addEventListener('mousemove', draw);
        canvas.addEventListener('mouseup', stopDrawing);
        canvas.addEventListener('mouseout', stopDrawing);

        // Event listeners - Touch
        canvas.addEventListener('touchstart', startDrawing);
        canvas.addEventListener('touchmove', draw);
        canvas.addEventListener('touchend', stopDrawing);

        // ====================================================================
        // ENVIO DA IMAGEM PARA ESP32
        // ====================================================================
        function sendImage() {
            // Verifica se pode enviar (já recebeu resposta anterior)
            if (!canSend || !ws || ws.readyState !== WebSocket.OPEN) {
                return;
            }

            // Verifica intervalo mínimo de 1 segundo
            const now = Date.now();
            if (now - lastSendTime < 1000) {
                return;
            }

            // Marca como enviando
            canSend = false;
            lastSendTime = now;
            loadingOverlay.classList.add('active');

            // Cria canvas temporário para resize 680x680 -> 64x64
            const tempCanvas = document.createElement('canvas');
            tempCanvas.width = 64;
            tempCanvas.height = 64;
            const tempCtx = tempCanvas.getContext('2d');

            // Desenha a imagem redimensionada
            tempCtx.drawImage(canvas, 0, 0, 64, 64);

            // Obtém dados da imagem 64x64
            const imageData = tempCtx.getImageData(0, 0, 64, 64);
            const rgba = imageData.data;

            // Converte para Grayscale (64x64 = 4096 bytes)
            const grayscale = new Uint8Array(64 * 64);
            for (let i = 0; i < 64 * 64; i++) {
                const r = rgba[i * 4];
                const g = rgba[i * 4 + 1];
                const b = rgba[i * 4 + 2];
                grayscale[i] = Math.round(0.299 * r + 0.587 * g + 0.114 * b);
            }

            // Envia via WebSocket (4096 bytes)
            ws.send(grayscale.buffer);
        }

        // ====================================================================
        // ATUALIZAÇÃO DOS RESULTADOS
        // ====================================================================
        function updateResults(data) {
            // Resultado principal
            document.getElementById('resultChar').textContent = data.char || '?';

            // Métricas
            const conf = data.confidence || 0;
            document.getElementById('confidenceValue').textContent = conf.toFixed(1) + '%';
            document.getElementById('inferenceTime').textContent = (data.inference_ms || 0) + ' ms';
            document.getElementById('totalTime').textContent = (data.total_ms || 0) + ' ms';

            // Barra de confiança com cor baseada no valor
            const confBar = document.getElementById('confidenceBar');
            confBar.style.width = conf + '%';
            confBar.textContent = conf.toFixed(1) + '%';

            if (conf >= 80) {
                confBar.style.background = 'linear-gradient(90deg, #27ae60, #2ecc71)';
            } else if (conf >= 50) {
                confBar.style.background = 'linear-gradient(90deg, #f39c12, #f1c40f)';
            } else {
                confBar.style.background = 'linear-gradient(90deg, #e74c3c, #c0392b)';
            }

            // Top 3 predições
            if (data.top3) {
                const items = document.querySelectorAll('.prediction-item');
                data.top3.forEach((pred, idx) => {
                    if (items[idx]) {
                        items[idx].querySelector('.prediction-char').textContent = pred.char;
                        items[idx].querySelector('.prediction-bar-fill').style.width = pred.conf + '%';
                        items[idx].querySelector('.prediction-percent').textContent = pred.conf.toFixed(1) + '%';
                    }
                });
            }
        }

        // ====================================================================
        // BOTÃO LIMPAR
        // ====================================================================
        document.getElementById('clearBtn').addEventListener('click', () => {
            ctx.fillStyle = 'white';
            ctx.fillRect(0, 0, 680, 680);

            // Reset resultados
            document.getElementById('resultChar').textContent = '?';
            document.getElementById('confidenceValue').textContent = '--%';
            document.getElementById('inferenceTime').textContent = '-- ms';
            document.getElementById('totalTime').textContent = '-- ms';
            document.getElementById('confidenceBar').style.width = '0%';
            document.getElementById('confidenceBar').textContent = '';

            const items = document.querySelectorAll('.prediction-item');
            items.forEach(item => {
                item.querySelector('.prediction-char').textContent = '-';
                item.querySelector('.prediction-bar-fill').style.width = '0%';
                item.querySelector('.prediction-percent').textContent = '--%';
            });
        });
    </script>
</body>
</html>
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
// TÉCNICA 4: INFERÊNCIA E PÓS-PROCESSAMENTO
// ============================================================================
/**
 * Executa a inferência e processa os resultados.
 *
 * O modelo retorna probabilidades (softmax) para cada classe.
 * Encontramos a classe com maior probabilidade e calculamos
 * a confiança como percentual.
 *
 * Para modelos quantizados, precisamos dequantizar:
 *   valor_float = (valor_int8 - zero_point) * scale
 */
void processOutput(char* topChars, float* topConfs, int topN) {
    // Array temporário para armazenar todas as probabilidades
    float probs[OCR_NUM_CLASSES];

    if (outputTensor->type == kTfLiteFloat32) {
        float* output = outputTensor->data.f;
        for (int i = 0; i < OCR_NUM_CLASSES; i++) {
            probs[i] = output[i];
        }
    } else if (outputTensor->type == kTfLiteInt8) {
        int8_t* output = outputTensor->data.int8;
        float scale = outputTensor->params.scale;
        int32_t zeroPoint = outputTensor->params.zero_point;

        for (int i = 0; i < OCR_NUM_CLASSES; i++) {
            probs[i] = (output[i] - zeroPoint) * scale;
        }
    }

    // Encontra top N classes
    for (int n = 0; n < topN; n++) {
        int bestIdx = 0;
        float bestProb = -1000;

        for (int i = 0; i < OCR_NUM_CLASSES; i++) {
            // Verifica se já foi selecionado
            bool alreadySelected = false;
            for (int j = 0; j < n; j++) {
                if (OCR_CLASSES[i] == topChars[j]) {
                    alreadySelected = true;
                    break;
                }
            }

            if (!alreadySelected && probs[i] > bestProb) {
                bestProb = probs[i];
                bestIdx = i;
            }
        }

        topChars[n] = OCR_CLASSES[bestIdx];
        topConfs[n] = bestProb * 100;  // Converte para percentual
    }
}


// ============================================================================
// PIPELINE COMPLETO DE PROCESSAMENTO
// ============================================================================
/**
 * Pipeline completo de processamento de imagem:
 *
 * 1. Recebe imagem 680x680 grayscale via WebSocket
 * 2. Redimensiona para 64x64 usando interpolação bilinear
 * 3. Normaliza para o formato esperado pelo modelo
 * 4. Executa inferência TFLite
 * 5. Processa resultados e retorna top 3 predições
 */
void processImage(uint8_t* image, String& jsonResponse) {
    unsigned long startTime = millis();

    Serial.println("\n========================================");
    Serial.println("PROCESSAMENTO DE IMAGEM");
    Serial.println("========================================");

    // --- ETAPA 1: Redimensionamento ---
    Serial.println("1. Redimensionando 680x680 -> 64x64...");
    unsigned long t0 = millis();
    resizeBilinear(image, processedImage, INPUT_WIDTH, INPUT_HEIGHT, MODEL_SIZE, MODEL_SIZE);
    Serial.printf("   Tempo: %lu ms\n", millis() - t0);

    // --- ETAPA 2: Preparação do Input ---
    Serial.println("2. Preparando input para o modelo...");
    t0 = millis();
    prepareInput(processedImage);
    Serial.printf("   Tempo: %lu ms\n", millis() - t0);

    // --- ETAPA 3: Inferência ---
    Serial.println("3. Executando inferência...");
    t0 = millis();
    TfLiteStatus status = interpreter->Invoke();
    unsigned long inferenceTime = millis() - t0;

    if (status != kTfLiteOk) {
        Serial.println("   ERRO na inferência!");
        jsonResponse = "{\"error\":\"inference_failed\"}";
        return;
    }
    Serial.printf("   Tempo: %lu ms\n", inferenceTime);

    // --- ETAPA 4: Processamento do Output ---
    Serial.println("4. Processando resultados...");
    char topChars[3];
    float topConfs[3];
    processOutput(topChars, topConfs, 3);

    unsigned long totalTime = millis() - startTime;

    // --- ETAPA 5: Monta resposta JSON ---
    Serial.println("5. Montando resposta...");

    // Formata JSON com resultado
    char json[256];
    snprintf(json, sizeof(json),
        "{\"char\":\"%c\",\"confidence\":%.1f,\"inference_ms\":%lu,\"total_ms\":%lu,"
        "\"top3\":["
        "{\"char\":\"%c\",\"conf\":%.1f},"
        "{\"char\":\"%c\",\"conf\":%.1f},"
        "{\"char\":\"%c\",\"conf\":%.1f}"
        "]}",
        topChars[0], topConfs[0], inferenceTime, totalTime,
        topChars[0], topConfs[0],
        topChars[1], topConfs[1],
        topChars[2], topConfs[2]
    );

    jsonResponse = String(json);

    // Log do resultado
    Serial.println("----------------------------------------");
    Serial.printf("RESULTADO: '%c' (%.1f%%)\n", topChars[0], topConfs[0]);
    Serial.printf("Top 3: %c(%.1f%%), %c(%.1f%%), %c(%.1f%%)\n",
                  topChars[0], topConfs[0],
                  topChars[1], topConfs[1],
                  topChars[2], topConfs[2]);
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
    Serial.println("┌────────────────────────────────┐");
    for (int y = 0; y < 64; y += 2) {  // Amostra 1 a cada 2 linhas
        Serial.print("│");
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
        Serial.println("│");
    }
    Serial.println("└────────────────────────────────┘");
}


// ============================================================================
// PIPELINE DIRETO (imagem já em 64x64)
// ============================================================================
void processImageDirect(uint8_t* image, String& jsonResponse) {
    unsigned long startTime = millis();

    Serial.println("\n========================================");
    Serial.println("PROCESSAMENTO DIRETO (64x64)");
    Serial.println("========================================");

    // --- Mostra ASCII da imagem ---
    printImageASCII_64x64(image);

    // --- Preparação do Input ---
    Serial.println("\n1. Preparando input...");
    unsigned long t0 = millis();
    prepareInput(image);
    Serial.printf("   Tempo: %lu ms\n", millis() - t0);

    // --- Inferência ---
    Serial.println("2. Executando inferência...");
    t0 = millis();
    TfLiteStatus status = interpreter->Invoke();
    unsigned long inferenceTime = millis() - t0;

    if (status != kTfLiteOk) {
        Serial.println("   ERRO na inferência!");
        jsonResponse = "{\"error\":\"inference_failed\"}";
        return;
    }
    Serial.printf("   Tempo: %lu ms\n", inferenceTime);

    // --- Processamento do Output ---
    Serial.println("3. Processando resultados...");
    char topChars[3];
    float topConfs[3];
    processOutput(topChars, topConfs, 3);

    unsigned long totalTime = millis() - startTime;

    // --- Monta resposta JSON ---
    char json[256];
    snprintf(json, sizeof(json),
        "{\"char\":\"%c\",\"confidence\":%.1f,\"inference_ms\":%lu,\"total_ms\":%lu,"
        "\"top3\":["
        "{\"char\":\"%c\",\"conf\":%.1f},"
        "{\"char\":\"%c\",\"conf\":%.1f},"
        "{\"char\":\"%c\",\"conf\":%.1f}"
        "]}",
        topChars[0], topConfs[0], inferenceTime, totalTime,
        topChars[0], topConfs[0],
        topChars[1], topConfs[1],
        topChars[2], topConfs[2]
    );

    jsonResponse = String(json);

    // Log do resultado
    Serial.println("----------------------------------------");
    Serial.printf("RESULTADO: '%c' (%.1f%%)\n", topChars[0], topConfs[0]);
    Serial.printf("Top 3: %c(%.1f%%), %c(%.1f%%), %c(%.1f%%)\n",
                  topChars[0], topConfs[0],
                  topChars[1], topConfs[1],
                  topChars[2], topConfs[2]);
    Serial.printf("Tempo total: %lu ms\n", totalTime);
    Serial.println("========================================\n");

    totalInferences++;
    totalInferenceTime += inferenceTime;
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
        Serial.printf("ERRO: Versão do modelo incompatível (%d vs %d)\n",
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
    Serial.println("╔════════════════════════════════════════╗");
    Serial.println("║     ESP32 OCR - Caracteres Manuscritos  ║");
    Serial.println("╚════════════════════════════════════════╝");
    Serial.println();

    // --- Aloca buffers de imagem ---
    Serial.println("Alocando buffers de imagem...");

    if (psramFound()) {
        Serial.printf("PSRAM disponível: %d KB\n", ESP.getPsramSize() / 1024);
        inputImageBuffer = (uint8_t*)ps_malloc(INPUT_WIDTH * INPUT_HEIGHT);
        processedImage = (uint8_t*)ps_malloc(MODEL_SIZE * MODEL_SIZE);
    } else {
        Serial.println("PSRAM não disponível, usando RAM interna");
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
    Serial.println("\n╔════════════════════════════════════════╗");
    Serial.println("║            SISTEMA PRONTO!              ║");
    Serial.println("╚════════════════════════════════════════╝");
    Serial.printf("\nAcesse: http://%s\n\n", WiFi.localIP().toString().c_str());
}


// ============================================================================
// LOOP
// ============================================================================
void loop() {
    server.handleClient();
    webSocket.loop();
}
