#!/usr/bin/env python3
"""
FACE RECOGNITION TRAINING - Conversão para TensorFlow Lite
===========================================================

Converte modelo Keras (.h5) para TensorFlow Lite (.tflite) otimizado
para ESP32-CAM com quantização para reduzir tamanho.

Uso:
    python convert_to_tflite.py --model ./models/best_model.h5 --output ./models
"""

import os
import sys
import argparse
import numpy as np
from pathlib import Path

import tensorflow as tf
from tensorflow import keras


class ModelConverter:
    def __init__(self, model_path, output_dir):
        self.model_path = Path(model_path)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.model = None

    def load_model(self):
        """Carrega modelo Keras"""
        print("\n" + "="*60)
        print("CARREGANDO MODELO")
        print("="*60)
        print(f"Modelo: {self.model_path}")

        if not self.model_path.exists():
            print(f"ERRO: Modelo não encontrado: {self.model_path}")
            sys.exit(1)

        self.model = keras.models.load_model(str(self.model_path))
        print("✓ Modelo carregado com sucesso!")

        # Mostra informações
        self.model.summary()

        return self.model

    def convert_to_tflite(self, quantize=True):
        """Converte modelo para TensorFlow Lite"""
        print("\n" + "="*60)
        print("CONVERTENDO PARA TENSORFLOW LITE")
        print("="*60)
        print(f"Quantização: {'Habilitada' if quantize else 'Desabilitada'}")

        # Converter
        converter = tf.lite.TFLiteConverter.from_keras_model(self.model)

        if quantize:
            # Quantização para reduzir tamanho
            converter.optimizations = [tf.lite.Optimize.DEFAULT]

            # Quantização int8 para ESP32
            converter.target_spec.supported_ops = [
                tf.lite.OpsSet.TFLITE_BUILTINS_INT8
            ]
            converter.inference_input_type = tf.uint8
            converter.inference_output_type = tf.uint8

            # Dataset representativo para calibração
            def representative_dataset():
                for _ in range(100):
                    # Gera imagens aleatórias para calibração
                    data = np.random.rand(1, 160, 160, 3).astype(np.float32)
                    yield [data]

            converter.representative_dataset = representative_dataset

        # Converte
        tflite_model = converter.convert()

        # Salva
        suffix = "_quantized" if quantize else ""
        output_path = self.output_dir / f"face_recognition_model{suffix}.tflite"

        with open(output_path, 'wb') as f:
            f.write(tflite_model)

        # Estatísticas
        original_size = self.model_path.stat().st_size
        tflite_size = len(tflite_model)
        reduction = ((original_size - tflite_size) / original_size) * 100

        print(f"\n✓ Conversão concluída!")
        print(f"  Tamanho original (.h5): {original_size / 1024:.2f} KB")
        print(f"  Tamanho TFLite: {tflite_size / 1024:.2f} KB")
        print(f"  Redução: {reduction:.1f}%")
        print(f"  Salvo em: {output_path}")

        return output_path, tflite_model

    def convert_to_c_array(self, tflite_model_path):
        """Converte modelo TFLite para array C (para uso direto no ESP32)"""
        print("\n" + "="*60)
        print("CONVERTENDO PARA ARRAY C")
        print("="*60)

        # Lê modelo TFLite
        with open(tflite_model_path, 'rb') as f:
            tflite_data = f.read()

        # Gera código C
        hex_array = ', '.join([f'0x{b:02x}' for b in tflite_data])

        c_code = f"""// Modelo de Reconhecimento Facial - TensorFlow Lite
// Gerado automaticamente - NÃO EDITAR MANUALMENTE
// Tamanho: {len(tflite_data)} bytes

#ifndef FACE_RECOGNITION_MODEL_H
#define FACE_RECOGNITION_MODEL_H

const unsigned char face_recognition_model[] = {{
{hex_array}
}};

const unsigned int face_recognition_model_len = {len(tflite_data)};

#endif  // FACE_RECOGNITION_MODEL_H
"""

        # Salva arquivo .h
        output_path = self.output_dir / "face_recognition_model.h"
        with open(output_path, 'w') as f:
            f.write(c_code)

        print(f"✓ Array C gerado com sucesso!")
        print(f"  Tamanho: {len(tflite_data)} bytes")
        print(f"  Salvo em: {output_path}")
        print(f"\n  Este arquivo pode ser incluído diretamente no código do ESP32-CAM")

        return output_path

    def test_tflite_model(self, tflite_model_path):
        """Testa modelo TFLite para garantir que funciona"""
        print("\n" + "="*60)
        print("TESTANDO MODELO TFLITE")
        print("="*60)

        # Carrega modelo TFLite
        interpreter = tf.lite.Interpreter(model_path=str(tflite_model_path))
        interpreter.allocate_tensors()

        # Detalhes de entrada/saída
        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()

        print("\nDetalhes do modelo:")
        print(f"  Formato de entrada: {input_details[0]['shape']}")
        print(f"  Tipo de entrada: {input_details[0]['dtype']}")
        print(f"  Formato de saída: {output_details[0]['shape']}")
        print(f"  Tipo de saída: {output_details[0]['dtype']}")

        # Teste com imagem aleatória
        print("\nTestando inferência com imagem aleatória...")

        input_shape = input_details[0]['shape']
        input_data = np.random.randint(0, 256, size=input_shape, dtype=np.uint8)

        interpreter.set_tensor(input_details[0]['index'], input_data)
        interpreter.invoke()

        output_data = interpreter.get_tensor(output_details[0]['index'])

        print(f"✓ Teste de inferência concluído!")
        print(f"  Resultado: {output_data}")

        # Informações de memória
        print("\nRequesitos de memória:")
        tensors = interpreter.get_tensor_details()
        total_memory = sum([np.prod(t['shape']) * np.dtype(t['dtype']).itemsize
                          for t in tensors])
        print(f"  Memória total estimada: {total_memory / 1024:.2f} KB")

        if total_memory > 512 * 1024:  # 512KB
            print("  ⚠️  AVISO: Modelo pode ser muito grande para ESP32-CAM")
            print("     ESP32-CAM tem ~512KB de RAM disponível")
        else:
            print("  ✓ Modelo deve caber na memória do ESP32-CAM")

        return True


def main():
    parser = argparse.ArgumentParser(
        description='Converte modelo Keras para TensorFlow Lite'
    )
    parser.add_argument(
        '--model',
        type=str,
        required=True,
        help='Caminho para o modelo .h5'
    )
    parser.add_argument(
        '--output',
        type=str,
        default='./models',
        help='Diretório de saída'
    )
    parser.add_argument(
        '--no-quantize',
        action='store_true',
        help='Desabilita quantização (modelo maior)'
    )
    parser.add_argument(
        '--c-array',
        action='store_true',
        help='Gera também array C (.h) para uso direto no ESP32'
    )

    args = parser.parse_args()

    # Cria conversor
    converter = ModelConverter(args.model, args.output)

    # Carrega modelo
    converter.load_model()

    # Converte para TFLite
    tflite_path, _ = converter.convert_to_tflite(quantize=not args.no_quantize)

    # Testa modelo TFLite
    converter.test_tflite_model(tflite_path)

    # Converte para array C se solicitado
    if args.c_array:
        converter.convert_to_c_array(tflite_path)

    print("\n" + "="*60)
    print("CONVERSÃO FINALIZADA COM SUCESSO!")
    print("="*60)
    print(f"\nPróximos passos:")
    print("1. Copie o arquivo .tflite para o projeto do ESP32-CAM")
    if args.c_array:
        print("2. Ou inclua o arquivo .h diretamente no código do ESP32")
    print("3. Use TensorFlow Lite Micro para executar o modelo no ESP32")


if __name__ == '__main__':
    main()
