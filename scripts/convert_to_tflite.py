#!/usr/bin/env python3
"""
============================================================================
Converte modelo OCR para TFLite (ESP32) v2.0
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
import random
from pathlib import Path
from datetime import datetime

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow import keras


# ============================================================================
# CONVERSOR TFLITE
# ============================================================================


class OCRConverter:
    """Converte modelo OCR para TFLite otimizado para ESP32."""

    def __init__(self, model_path: str, output_dir: str, dataset_dir: str = None):
        self.model_path = Path(model_path)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.dataset_dir = Path(dataset_dir) if dataset_dir else None

        self.model = None
        self.tflite_model = None
        self.num_classes = 0
        self.img_size = 64  # Default, será detectado do modelo
        self.quantize_mode = "dynamic"

    def load_model(self):
        """Carrega modelo Keras e detecta configurações."""
        print("=" * 60)
        print("CARREGANDO MODELO")
        print("=" * 60)

        print(f"Arquivo: {self.model_path}")
        self.model = keras.models.load_model(self.model_path)

        # Detecta tamanho da imagem do input shape
        input_shape = self.model.input_shape
        if len(input_shape) >= 3:
            self.img_size = input_shape[1]  # (batch, height, width, channels)

        # Detecta número de classes
        self.num_classes = self.model.output_shape[-1]

        print(f"\nConfiguração detectada:")
        print(f"  Input: {self.img_size}x{self.img_size}x1")
        print(f"  Output: {self.num_classes} classes")
        print(f"  Parâmetros: {self.model.count_params():,}")

        # Resumo do modelo
        print("\nArquitetura:")
        self.model.summary()

    def _find_calibration_images(self):
        """Encontra imagens para calibração da quantização."""
        image_files = []

        # Tenta usar dataset especificado
        if self.dataset_dir and self.dataset_dir.exists():
            search_paths = [self.dataset_dir / "train", self.dataset_dir / "val"]
        else:
            # Tenta encontrar dataset automaticamente
            search_paths = [
                Path("./dataset/train"),
                Path("./dataset/val"),
                Path("./dataset_64/train"),
                Path("./dataset_64/val"),
            ]

        for path in search_paths:
            if path.exists():
                for ext in ["*.png", "*.jpg", "*.jpeg"]:
                    image_files.extend(glob.glob(str(path / "**" / ext), recursive=True))

        return image_files

    def _representative_dataset(self):
        """Gera dados representativos para quantização int8."""
        image_files = self._find_calibration_images()
        num_samples = min(500, len(image_files))  # Mais amostras para melhor calibração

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
                except Exception as e:
                    continue
        else:
            print("  AVISO: Dataset não encontrado!")
            print("  Usando dados sintéticos para calibração (menos preciso)")
            for _ in range(200):
                # Gera imagens sintéticas com padrão similar ao esperado
                img = np.random.rand(1, self.img_size, self.img_size, 1).astype(np.float32)
                # Simula fundo branco com traços escuros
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
            print("  → Maior tamanho, máxima precisão")

        elif quantize_mode == "dynamic":
            print("  → Quantização dinâmica")
            print("  → Pesos int8, ativações float32")
            converter.optimizations = [tf.lite.Optimize.DEFAULT]

        elif quantize_mode == "int8":
            print("  → Quantização int8 completa")
            print("  → Menor tamanho, mais rápido no ESP32")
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

        # Parâmetros de quantização (se int8)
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
            # Para int8, gera valores no range correto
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

        # Carrega mapeamento de classes
        classes = []
        classes_paths = [
            classes_file,
            self.output_dir / "class_mapping.txt",
            Path("./models/class_mapping.txt"),
            Path("./dataset/classes.txt"),
        ]

        for path in classes_paths:
            if path and Path(path).exists():
                with open(path) as f:
                    for line in f:
                        line = line.strip()
                        if line and not line.startswith('#'):
                            parts = line.split(',')
                            if len(parts) >= 2:
                                classes.append(parts[1])
                if classes:
                    print(f"Classes carregadas de: {path}")
                    break

        # Obtém info de quantização
        interpreter = tf.lite.Interpreter(model_content=self.tflite_model)
        interpreter.allocate_tensors()
        input_details = interpreter.get_input_details()[0]
        output_details = interpreter.get_output_details()[0]

        input_scale = input_details.get('quantization', (1.0, 0))[0]
        input_zp = input_details.get('quantization', (1.0, 0))[1]

        h_path = self.output_dir / "ocr_model.h"

        with open(h_path, "w") as f:
            # Header
            f.write("// " + "=" * 70 + "\n")
            f.write("// Modelo TFLite para OCR de caracteres manuscritos\n")
            f.write("// Gerado automaticamente - NAO EDITAR\n")
            f.write("// " + "=" * 70 + "\n")
            f.write(f"// Data: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"// Tamanho: {len(self.tflite_model)} bytes ({len(self.tflite_model)/1024:.1f} KB)\n")
            f.write(f"// Quantizacao: {self.quantize_mode}\n")
            f.write(f"// Input: {self.img_size}x{self.img_size}x1 ({input_details['dtype']})\n")
            f.write(f"// Output: {self.num_classes} classes ({output_details['dtype']})\n")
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

            # Escreve bytes em linhas de 12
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
            f.write(f"#define OCR_NUM_CLASSES {self.num_classes}\n\n")

            # Parâmetros de quantização (para int8)
            if input_details['dtype'] == np.int8:
                f.write("// Parametros de quantizacao (int8)\n")
                f.write(f"#define OCR_INPUT_SCALE  {input_scale}f\n")
                f.write(f"#define OCR_INPUT_ZERO_POINT {int(input_zp)}\n\n")

            # Mapeamento de classes
            if classes:
                f.write("// " + "-" * 50 + "\n")
                f.write("// Mapeamento de classes\n")
                f.write("// " + "-" * 50 + "\n")
                classes_str = ''.join(classes[:self.num_classes])
                f.write(f"const char OCR_CLASSES[OCR_NUM_CLASSES + 1] = \"{classes_str}\";\n\n")

            f.write("#endif // OCR_MODEL_H\n")

        print(f"✓ Header gerado: {h_path}")
        print(f"  Tamanho do array: {len(self.tflite_model)} bytes")

    def run(self, quantize_mode="int8", classes_file=None):
        """Executa pipeline completo de conversão."""
        self.load_model()
        self.convert(quantize_mode)
        self.verify()
        self.generate_header(classes_file)

        print("\n" + "=" * 60)
        print("CONVERSÃO CONCLUÍDA!")
        print("=" * 60)
        print(f"Arquivos gerados em: {self.output_dir}")
        print("  - ocr_model.tflite")
        print("  - ocr_model.h")
        print("\nPróximo passo:")
        print(f"  cp {self.output_dir}/ocr_model.h ./ESP32_OCR/")


# ============================================================================
# MAIN
# ============================================================================


def main():
    parser = argparse.ArgumentParser(
        description="Converte modelo OCR para TFLite (ESP32)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Exemplos:
  # Quantização int8 (recomendado para ESP32)
  python convert_to_tflite.py -m ./models/best_model.keras -o ./models -q int8

  # Quantização dinâmica (maior precisão)
  python convert_to_tflite.py -m ./models/best_model.keras -q dynamic

  # Especificar dataset para calibração
  python convert_to_tflite.py -m ./models/best_model.keras -q int8 -d ./dataset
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
