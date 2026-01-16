#!/usr/bin/env python3
"""
============================================================================
Converte modelo de Contagem de Caracteres para TFLite (ESP32) v4.0
============================================================================

Gera arquivos otimizados para ESP32:
    - ocr_model.tflite (modelo quantizado)
    - ocr_model.h (array C para incluir no código)

Quantização int8:
    - Reduz tamanho ~4x
    - Acelera inferência no ESP32
    - Usa dataset para calibração

Uso:
    python convert_to_tflite.py --model ./models/best_model.keras --output ./models -q int8
    python convert_to_tflite.py --model ./models/best_model.keras -q dynamic
"""

import os
import argparse
import glob
import json
import random
from pathlib import Path
from datetime import datetime

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow import keras

# Matplotlib para gráficos
try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False


# ============================================================================
# CONFIGURAÇÕES
# ============================================================================

IMG_SIZE = 64
NUM_CLASSES = 36
MAX_COUNT = 5
CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"


# ============================================================================
# CONVERSOR TFLITE
# ============================================================================


class OCRConverter:
    """Converte modelo de contagem de caracteres para TFLite."""

    def __init__(self, model_path: str, output_dir: str, dataset_dir: str = None):
        self.model_path = Path(model_path)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.dataset_dir = Path(dataset_dir) if dataset_dir else None

        self.model = None
        self.tflite_model = None
        self.num_classes = NUM_CLASSES
        self.img_size = IMG_SIZE
        self.max_count = MAX_COUNT
        self.quantize_mode = "dynamic"

    def load_model(self):
        """Carrega modelo Keras e detecta configurações."""
        print("=" * 60)
        print("CARREGANDO MODELO")
        print("=" * 60)

        print(f"Arquivo: {self.model_path}")

        # Registra métricas customizadas
        custom_objects = {
            'count_mae': self._count_mae,
            'count_accuracy': self._count_accuracy
        }

        self.model = keras.models.load_model(self.model_path, custom_objects=custom_objects)

        # Detecta tamanho da imagem do input shape
        input_shape = self.model.input_shape
        if len(input_shape) >= 3:
            self.img_size = input_shape[1]

        # Detecta número de classes (outputs)
        self.num_classes = self.model.output_shape[-1]

        print(f"\nConfiguração detectada:")
        print(f"  Input: {self.img_size}x{self.img_size}x1")
        print(f"  Output: {self.num_classes} valores (contagens)")
        print(f"  Tipo: Regressão multi-output")
        print(f"  Parâmetros: {self.model.count_params():,}")

        # Resumo do modelo
        print("\nArquitetura:")
        self.model.summary()

    @staticmethod
    def _count_mae(y_true, y_pred):
        """Métrica MAE para restaurar modelo."""
        return tf.reduce_mean(tf.abs(y_true * MAX_COUNT - y_pred * MAX_COUNT))

    @staticmethod
    def _count_accuracy(y_true, y_pred):
        """Métrica de acurácia para restaurar modelo."""
        y_true_counts = tf.round(y_true * MAX_COUNT)
        y_pred_counts = tf.round(y_pred * MAX_COUNT)
        correct = tf.cast(tf.equal(y_true_counts, y_pred_counts), tf.float32)
        return tf.reduce_mean(correct)

    def _find_calibration_images(self):
        """Encontra imagens para calibração da quantização."""
        image_files = []

        # Tenta usar dataset especificado
        if self.dataset_dir and self.dataset_dir.exists():
            search_paths = [
                self.dataset_dir / "train" / "images",
                self.dataset_dir / "val" / "images"
            ]
        else:
            # Tenta encontrar dataset automaticamente
            search_paths = [
                Path("./dataset/train/images"),
                Path("./dataset/val/images"),
            ]

        for path in search_paths:
            if path.exists():
                for ext in ["*.png", "*.jpg", "*.jpeg"]:
                    image_files.extend(glob.glob(str(path / ext)))

        return image_files

    def _representative_dataset(self):
        """Gera dados representativos para quantização int8."""
        image_files = self._find_calibration_images()
        num_samples = min(500, len(image_files))

        if image_files:
            print(f"  Calibração com {num_samples} imagens do dataset")
            random.shuffle(image_files)

            for img_path in image_files[:num_samples]:
                try:
                    img = Image.open(img_path).convert('L')
                    img = img.resize((self.img_size, self.img_size))
                    img_array = np.array(img, dtype=np.float32) / 255.0
                    img_array = img_array.reshape(1, self.img_size, self.img_size, 1)
                    yield [img_array]
                except Exception:
                    continue
        else:
            print("  AVISO: Dataset não encontrado!")
            print("  Usando dados sintéticos para calibração")
            for _ in range(200):
                img = np.random.rand(1, self.img_size, self.img_size, 1).astype(np.float32)
                img = img * 0.3 + 0.7
                yield [img]

    def convert(self, quantize_mode="int8"):
        """Converte modelo para TFLite."""
        print("\n" + "=" * 60)
        print("CONVERSÃO PARA TFLITE")
        print("=" * 60)

        self.quantize_mode = quantize_mode
        print(f"Modo de quantização: {quantize_mode}")

        converter = tf.lite.TFLiteConverter.from_keras_model(self.model)

        # Operações suportadas
        converter.target_spec.supported_ops = [
            tf.lite.OpsSet.TFLITE_BUILTINS
        ]

        if quantize_mode == "none":
            print("  → Sem quantização (float32)")

        elif quantize_mode == "dynamic":
            print("  → Quantização dinâmica")
            converter.optimizations = [tf.lite.Optimize.DEFAULT]

        elif quantize_mode == "int8":
            print("  → Quantização int8 completa")
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
            converter.representative_dataset = self._representative_dataset
            converter.target_spec.supported_ops.append(
                tf.lite.OpsSet.TFLITE_BUILTINS_INT8
            )
            converter.inference_input_type = tf.int8
            converter.inference_output_type = tf.int8

        print("\nConvertendo...")
        self.tflite_model = converter.convert()

        # Salva arquivo .tflite
        tflite_path = self.output_dir / "ocr_model.tflite"
        with open(tflite_path, "wb") as f:
            f.write(self.tflite_model)

        # Estatísticas de tamanho
        keras_size = os.path.getsize(self.model_path) / 1024
        tflite_size = len(self.tflite_model) / 1024
        reduction = (1 - tflite_size / keras_size) * 100 if keras_size > 0 else 0

        print(f"\n✓ Modelo salvo: {tflite_path}")
        print(f"  Keras original: {keras_size:.1f} KB")
        print(f"  TFLite: {tflite_size:.1f} KB")
        print(f"  Redução: {reduction:.1f}%")

        return tflite_size

    def verify(self):
        """Verifica modelo convertido."""
        print("\n" + "=" * 60)
        print("VERIFICAÇÃO")
        print("=" * 60)

        interpreter = tf.lite.Interpreter(model_content=self.tflite_model)
        interpreter.allocate_tensors()

        input_details = interpreter.get_input_details()[0]
        output_details = interpreter.get_output_details()[0]

        print("Tensores:")
        print(f"  Input:  shape={input_details['shape']} dtype={input_details['dtype']}")
        print(f"  Output: shape={output_details['shape']} dtype={output_details['dtype']}")

        # Parâmetros de quantização
        if input_details['dtype'] == np.int8:
            input_scale = input_details['quantization'][0]
            input_zp = input_details['quantization'][1]
            print(f"\nQuantização Input:")
            print(f"  Scale: {input_scale}")
            print(f"  Zero Point: {input_zp}")

            output_scale = output_details['quantization'][0]
            output_zp = output_details['quantization'][1]
            print(f"Quantização Output:")
            print(f"  Scale: {output_scale}")
            print(f"  Zero Point: {output_zp}")

        # Teste de inferência
        print("\nTeste de inferência...")
        input_shape = input_details['shape']
        input_dtype = input_details['dtype']

        if input_dtype == np.int8:
            test_input = np.random.randint(-128, 127, input_shape, dtype=np.int8)
        else:
            test_input = np.random.rand(*input_shape).astype(np.float32)

        interpreter.set_tensor(input_details['index'], test_input)
        interpreter.invoke()

        output = interpreter.get_tensor(output_details['index'])
        print(f"  ✓ Inferência OK!")
        print(f"  Output shape: {output.shape}")
        print(f"  Output range: [{output.min():.2f}, {output.max():.2f}]")

        return input_details, output_details

    def generate_header(self, classes_file=None):
        """Gera arquivo .h para inclusão no ESP32."""
        print("\n" + "=" * 60)
        print("GERANDO HEADER C")
        print("=" * 60)

        # Obtém info de quantização
        interpreter = tf.lite.Interpreter(model_content=self.tflite_model)
        interpreter.allocate_tensors()
        input_details = interpreter.get_input_details()[0]
        output_details = interpreter.get_output_details()[0]

        input_scale = input_details.get('quantization', (1.0, 0))[0]
        input_zp = input_details.get('quantization', (1.0, 0))[1]
        output_scale = output_details.get('quantization', (1.0, 0))[0]
        output_zp = output_details.get('quantization', (1.0, 0))[1]

        h_path = self.output_dir / "ocr_model.h"

        with open(h_path, "w") as f:
            # Header
            f.write("// " + "=" * 70 + "\n")
            f.write("// Modelo TFLite para Contagem de Caracteres Manuscritos v4.0\n")
            f.write("// Gerado automaticamente - NAO EDITAR\n")
            f.write("// " + "=" * 70 + "\n")
            f.write(f"// Data: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"// Tamanho: {len(self.tflite_model)} bytes ({len(self.tflite_model)/1024:.1f} KB)\n")
            f.write(f"// Quantizacao: {self.quantize_mode}\n")
            f.write(f"// Input: {self.img_size}x{self.img_size}x1 ({input_details['dtype']})\n")
            f.write(f"// Output: {self.num_classes} contagens ({output_details['dtype']})\n")
            f.write(f"// Tipo: Multi-char counting (regressao)\n")
            f.write("// " + "=" * 70 + "\n\n")

            f.write("#ifndef OCR_MODEL_H\n")
            f.write("#define OCR_MODEL_H\n\n")

            # Atributo de alinhamento
            f.write("// Alinhamento de memoria para ESP32\n")
            f.write("#ifdef __has_attribute\n")
            f.write("#define HAVE_ATTRIBUTE(x) __has_attribute(x)\n")
            f.write("#else\n")
            f.write("#define HAVE_ATTRIBUTE(x) 0\n")
            f.write("#endif\n")
            f.write("#if HAVE_ATTRIBUTE(aligned) || (defined(__GNUC__) && !defined(__clang__))\n")
            f.write("#define DATA_ALIGN_ATTRIBUTE __attribute__((aligned(4)))\n")
            f.write("#else\n")
            f.write("#define DATA_ALIGN_ATTRIBUTE\n")
            f.write("#endif\n\n")

            # Array do modelo
            f.write("// Modelo TFLite (array de bytes)\n")
            f.write("const unsigned char ocr_model[] DATA_ALIGN_ATTRIBUTE = {\n")

            for i in range(0, len(self.tflite_model), 12):
                chunk = self.tflite_model[i:i+12]
                hex_values = ", ".join(f"0x{b:02x}" for b in chunk)
                f.write(f"    {hex_values},\n")

            f.write("};\n\n")

            # Tamanho do modelo
            f.write(f"const unsigned int ocr_model_len = {len(self.tflite_model)};\n\n")

            # Configurações
            f.write("// " + "-" * 50 + "\n")
            f.write("// Configuracoes\n")
            f.write("// " + "-" * 50 + "\n")
            f.write(f"#define OCR_IMG_SIZE    {self.img_size}\n")
            f.write(f"#define OCR_NUM_CLASSES {self.num_classes}\n")
            f.write(f"#define OCR_MAX_COUNT   {self.max_count}\n")
            f.write(f"#define OCR_MODEL_TYPE  1  // 1 = multi-char counting\n\n")

            # Parâmetros de quantização
            if input_details['dtype'] == np.int8:
                f.write("// Parametros de quantizacao (int8)\n")
                f.write(f"#define OCR_INPUT_SCALE  {input_scale}f\n")
                f.write(f"#define OCR_INPUT_ZERO_POINT {int(input_zp)}\n")
                f.write(f"#define OCR_OUTPUT_SCALE {output_scale}f\n")
                f.write(f"#define OCR_OUTPUT_ZERO_POINT {int(output_zp)}\n\n")

            # Mapeamento de classes
            f.write("// " + "-" * 50 + "\n")
            f.write("// Mapeamento de classes\n")
            f.write("// " + "-" * 50 + "\n")
            f.write(f"const char OCR_CLASSES[OCR_NUM_CLASSES + 1] = \"{CHARS}\";\n\n")

            f.write("#endif // OCR_MODEL_H\n")

        print(f"✓ Header gerado: {h_path}")
        print(f"  Tamanho do array: {len(self.tflite_model)} bytes")

    def generate_charts(self, keras_size, tflite_size):
        """Gera gráficos de relatório da conversão."""
        if not MATPLOTLIB_AVAILABLE:
            print("AVISO: matplotlib não disponível. Pulando gráficos.")
            return

        charts_path = self.output_dir / "charts"
        charts_path.mkdir(parents=True, exist_ok=True)

        print("\nGerando gráficos de conversão...")

        # =====================================================================
        # GRÁFICO 1: Comparação de tamanho
        # =====================================================================
        print("  - Comparação de tamanho...")

        fig, ax = plt.subplots(figsize=(10, 6))

        sizes = [keras_size, tflite_size]
        labels = ['Keras (.keras)', 'TFLite (.tflite)']
        colors = ['#3498db', '#2ecc71']

        bars = ax.bar(labels, sizes, color=colors, edgecolor='black', linewidth=2)

        # Valores nas barras
        for bar, size in zip(bars, sizes):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
                   f'{size:.1f} KB', ha='center', va='bottom', fontsize=12, fontweight='bold')

        ax.set_ylabel('Tamanho (KB)', fontsize=12)
        ax.set_title('Comparação de Tamanho: Keras vs TFLite', fontsize=14, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)

        # Mostra redução
        reduction = (1 - tflite_size / keras_size) * 100
        ax.text(0.98, 0.95, f'Redução: {reduction:.1f}%', transform=ax.transAxes,
               fontsize=12, ha='right', va='top',
               bbox=dict(boxstyle='round', facecolor='#f0f0f0'))

        plt.tight_layout()
        plt.savefig(charts_path / 'size_comparison.png', dpi=150)
        plt.close()

        # =====================================================================
        # GRÁFICO 2: Info do modelo
        # =====================================================================
        print("  - Resumo da conversão...")

        fig, ax = plt.subplots(figsize=(10, 8))
        ax.axis('off')

        summary_text = f"""
    RELATÓRIO DE CONVERSÃO TFLITE v4.0
    {'='*55}

    MODELO ORIGINAL:
    • Formato: Keras (.keras)
    • Tamanho: {keras_size:.1f} KB
    • Input: {self.img_size}x{self.img_size}x1
    • Output: {self.num_classes} valores (contagens)

    MODELO CONVERTIDO:
    • Formato: TFLite (.tflite)
    • Tamanho: {tflite_size:.1f} KB
    • Quantização: {self.quantize_mode}
    • Redução: {reduction:.1f}%

    CARACTERÍSTICAS:
    • Tipo: Multi-char counting (regressão)
    • Classes: 0-9, A-Z ({self.num_classes} total)
    • Max contagem: {self.max_count} por caractere
    • Compatível: ESP32, TFLite Micro

    ARQUIVOS GERADOS:
    • ocr_model.tflite
    • ocr_model.h (para incluir no ESP32)

    PRÓXIMO PASSO:
    • Copiar ocr_model.h para ESP32_OCR/
        """

        ax.text(0.05, 0.95, summary_text, transform=ax.transAxes, fontsize=11,
               verticalalignment='top', fontfamily='monospace',
               bbox=dict(boxstyle='round', facecolor='#f0f0f0', alpha=0.8))

        plt.tight_layout()
        plt.savefig(charts_path / 'conversion_report.png', dpi=150)
        plt.close()

        # =====================================================================
        # GRÁFICO 3: Comparação visual
        # =====================================================================
        print("  - Diagrama de pipeline...")

        fig, ax = plt.subplots(figsize=(14, 6))
        ax.axis('off')

        # Desenha pipeline
        ax.text(0.5, 0.9, 'Pipeline de Inferência no ESP32', fontsize=16, fontweight='bold',
               ha='center', transform=ax.transAxes)

        # Caixas do pipeline
        boxes = [
            (0.05, 'Canvas\n680x680', '#3498db'),
            (0.25, 'Resize\n64x64', '#9b59b6'),
            (0.45, 'TFLite\nInference', '#2ecc71'),
            (0.65, 'Dequantize\n& Round', '#e74c3c'),
            (0.85, 'JSON\nResponse', '#f39c12'),
        ]

        for x, text, color in boxes:
            rect = plt.Rectangle((x, 0.35), 0.15, 0.25, facecolor=color, edgecolor='black', linewidth=2)
            ax.add_patch(rect)
            ax.text(x + 0.075, 0.475, text, ha='center', va='center', fontsize=10, fontweight='bold', color='white')

        # Setas
        for i in range(len(boxes) - 1):
            ax.annotate('', xy=(boxes[i+1][0], 0.475), xytext=(boxes[i][0] + 0.15, 0.475),
                       arrowprops=dict(arrowstyle='->', color='black', lw=2))

        # Output exemplo
        ax.text(0.5, 0.15, 'Exemplo de Output: {"counts": {"A": 2, "W": 1}, "total": 3, "inference_ms": 45}',
               ha='center', fontsize=11, fontfamily='monospace',
               bbox=dict(boxstyle='round', facecolor='#f0f0f0'))

        plt.tight_layout()
        plt.savefig(charts_path / 'pipeline_diagram.png', dpi=150)
        plt.close()

        print(f"\n  Gráficos salvos em: {charts_path}/")
        print(f"    - size_comparison.png")
        print(f"    - conversion_report.png")
        print(f"    - pipeline_diagram.png")

    def run(self, quantize_mode="int8", classes_file=None):
        """Executa pipeline completo de conversão."""
        self.load_model()

        keras_size = os.path.getsize(self.model_path) / 1024
        tflite_size = self.convert(quantize_mode)

        self.verify()
        self.generate_header(classes_file)
        self.generate_charts(keras_size, tflite_size)

        print("\n" + "=" * 60)
        print("CONVERSÃO CONCLUÍDA!")
        print("=" * 60)
        print(f"Arquivos gerados em: {self.output_dir}")
        print("  - ocr_model.tflite")
        print("  - ocr_model.h")
        print("  - charts/ (gráficos)")
        print("\nPróximo passo:")
        print(f"  cp {self.output_dir}/ocr_model.h ./ESP32_OCR/")


# ============================================================================
# MAIN
# ============================================================================


def main():
    parser = argparse.ArgumentParser(
        description="Converte modelo de contagem v4.0 para TFLite (ESP32)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Exemplos:
  # Quantização int8 (recomendado para ESP32)
  python convert_to_tflite.py -m ./models/best_model.keras -o ./models -q int8

  # Quantização dinâmica
  python convert_to_tflite.py -m ./models/best_model.keras -q dynamic

  # Especificar dataset para calibração
  python convert_to_tflite.py -m ./models/best_model.keras -q int8 -d ./dataset

O modelo convertido conta caracteres (0-9, A-Z) em imagens.
Output: 36 valores representando a contagem de cada caractere.
        """
    )

    parser.add_argument("--model", "-m", required=True, help="Modelo Keras (.keras)")
    parser.add_argument("--output", "-o", default="./models", help="Diretório de saída")
    parser.add_argument("--quantize", "-q", choices=["none", "dynamic", "int8"],
                        default="int8", help="Modo de quantização (default: int8)")
    parser.add_argument("--dataset", "-d", help="Diretório do dataset para calibração")
    parser.add_argument("--classes", "-c", help="Arquivo de mapeamento de classes")

    args = parser.parse_args()

    converter = OCRConverter(args.model, args.output, args.dataset)
    converter.run(args.quantize, args.classes)


if __name__ == "__main__":
    main()
