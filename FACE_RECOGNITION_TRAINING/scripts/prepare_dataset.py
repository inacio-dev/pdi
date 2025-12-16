#!/usr/bin/env python3
"""
FACE RECOGNITION TRAINING - Preparação de Dataset
==================================================

Este script prepara as imagens do ESP32_CAM_DATABASE para treinamento.

Funcionalidades:
1. Detecta rostos nas imagens
2. Extrai e redimensiona rostos
3. Organiza em pastas: autorizado / nao_autorizado
4. Gera estatísticas do dataset

Uso:
    python prepare_dataset.py --input /caminho/para/fotos --output ./dataset
"""

import cv2
import os
import sys
import argparse
import numpy as np
from mtcnn import MTCNN
from tqdm import tqdm
from pathlib import Path
import shutil

# Configurações
IMG_SIZE = (160, 160)  # Tamanho padrão para FaceNet/MobileNet
MIN_FACE_SIZE = 50     # Tamanho mínimo do rosto detectado


class DatasetPreparer:
    def __init__(self, input_dir, output_dir):
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)
        self.detector = MTCNN()

        # Cria pastas de saída
        self.autorizado_dir = self.output_dir / "autorizado"
        self.nao_autorizado_dir = self.output_dir / "nao_autorizado"
        self.rejeitadas_dir = self.output_dir / "sem_rosto_detectado"

        self.autorizado_dir.mkdir(parents=True, exist_ok=True)
        self.nao_autorizado_dir.mkdir(parents=True, exist_ok=True)
        self.rejeitadas_dir.mkdir(parents=True, exist_ok=True)

        self.stats = {
            'total': 0,
            'autorizado': 0,
            'nao_autorizado': 0,
            'sem_rosto': 0,
            'multiplos_rostos': 0,
            'erro': 0
        }

    def detect_and_extract_face(self, image_path):
        """Detecta e extrai rosto da imagem"""
        try:
            # Lê imagem
            img = cv2.imread(str(image_path))
            if img is None:
                return None, "Erro ao ler imagem"

            # Converte BGR para RGB
            rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            # Detecta rostos
            detections = self.detector.detect_faces(rgb_img)

            if len(detections) == 0:
                return None, "Nenhum rosto detectado"

            if len(detections) > 1:
                # Se múltiplos rostos, pega o maior
                detections = sorted(detections,
                                  key=lambda x: x['box'][2] * x['box'][3],
                                  reverse=True)
                status = "multiplos_rostos"
            else:
                status = "ok"

            # Pega o primeiro (ou maior) rosto
            x, y, w, h = detections[0]['box']

            # Verifica tamanho mínimo
            if w < MIN_FACE_SIZE or h < MIN_FACE_SIZE:
                return None, "Rosto muito pequeno"

            # Adiciona margem
            margin = 20
            x = max(0, x - margin)
            y = max(0, y - margin)
            w = w + 2 * margin
            h = h + 2 * margin

            # Extrai rosto
            face = rgb_img[y:y+h, x:x+w]

            # Redimensiona
            face_resized = cv2.resize(face, IMG_SIZE)

            # Converte de volta para BGR para salvar
            face_bgr = cv2.cvtColor(face_resized, cv2.COLOR_RGB2BGR)

            return face_bgr, status

        except Exception as e:
            return None, f"Erro: {str(e)}"

    def process_images(self):
        """Processa todas as imagens do diretório de entrada"""
        print("\n" + "="*60)
        print("PREPARAÇÃO DE DATASET PARA RECONHECIMENTO FACIAL")
        print("="*60)
        print(f"\nDiretório de entrada: {self.input_dir}")
        print(f"Diretório de saída: {self.output_dir}")
        print(f"Tamanho das imagens: {IMG_SIZE}")

        # Lista todas as imagens
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
        image_files = []
        for ext in image_extensions:
            image_files.extend(self.input_dir.glob(f'*{ext}'))
            image_files.extend(self.input_dir.glob(f'*{ext.upper()}'))

        print(f"\nTotal de imagens encontradas: {len(image_files)}")

        if len(image_files) == 0:
            print("ERRO: Nenhuma imagem encontrada!")
            return

        print("\nProcessando imagens...")
        print("INSTRUÇÕES:")
        print("- Para cada rosto detectado, você classificará como:")
        print("  [A] Autorizado (pessoa que deve ser reconhecida)")
        print("  [N] Não Autorizado (outras pessoas)")
        print("  [S] Pular esta imagem")
        print("  [Q] Sair\n")

        for idx, img_path in enumerate(tqdm(image_files, desc="Processando")):
            self.stats['total'] += 1

            # Detecta e extrai rosto
            face, status = self.detect_and_extract_face(img_path)

            if face is None:
                # Sem rosto ou erro
                if "rosto" in status.lower():
                    self.stats['sem_rosto'] += 1
                else:
                    self.stats['erro'] += 1

                # Copia imagem para pasta de rejeitadas
                shutil.copy(img_path, self.rejeitadas_dir / img_path.name)
                continue

            # Contabiliza múltiplos rostos
            if status == "multiplos_rostos":
                self.stats['multiplos_rostos'] += 1

            # Mostra rosto para classificação manual
            cv2.imshow('Rosto Detectado - Classificar', face)
            cv2.setWindowTitle('Rosto Detectado - Classificar',
                             f'Imagem {idx+1}/{len(image_files)} - [A]utorizado [N]ão-Autorizado [S]pular [Q]uit')

            while True:
                key = cv2.waitKey(0) & 0xFF

                if key == ord('a') or key == ord('A'):
                    # Autorizado
                    output_path = self.autorizado_dir / f"face_{self.stats['autorizado']:05d}.jpg"
                    cv2.imwrite(str(output_path), face)
                    self.stats['autorizado'] += 1
                    break

                elif key == ord('n') or key == ord('N'):
                    # Não Autorizado
                    output_path = self.nao_autorizado_dir / f"face_{self.stats['nao_autorizado']:05d}.jpg"
                    cv2.imwrite(str(output_path), face)
                    self.stats['nao_autorizado'] += 1
                    break

                elif key == ord('s') or key == ord('S'):
                    # Pular
                    break

                elif key == ord('q') or key == ord('Q'):
                    # Sair
                    cv2.destroyAllWindows()
                    self.print_stats()
                    return

        cv2.destroyAllWindows()
        self.print_stats()

    def print_stats(self):
        """Imprime estatísticas do processamento"""
        print("\n" + "="*60)
        print("ESTATÍSTICAS DO DATASET")
        print("="*60)
        print(f"Total de imagens processadas: {self.stats['total']}")
        print(f"Rostos autorizados: {self.stats['autorizado']}")
        print(f"Rostos não autorizados: {self.stats['nao_autorizado']}")
        print(f"Imagens sem rosto: {self.stats['sem_rosto']}")
        print(f"Imagens com múltiplos rostos: {self.stats['multiplos_rostos']}")
        print(f"Erros: {self.stats['erro']}")
        print("="*60)

        # Calcula percentual
        total_valido = self.stats['autorizado'] + self.stats['nao_autorizado']
        if total_valido > 0:
            taxa_sucesso = (total_valido / self.stats['total']) * 100
            print(f"\nTaxa de aproveitamento: {taxa_sucesso:.1f}%")

            # Verifica balanceamento
            if self.stats['autorizado'] > 0 and self.stats['nao_autorizado'] > 0:
                ratio = self.stats['autorizado'] / self.stats['nao_autorizado']
                print(f"Proporção Autorizado/Não-Autorizado: {ratio:.2f}")

                if ratio < 0.5 or ratio > 2.0:
                    print("\n⚠️  AVISO: Dataset desbalanceado!")
                    print("   Recomendado: proporção entre 0.5 e 2.0")
                    print("   Considere balancear as classes para melhor desempenho.")

        print("\n✓ Dataset preparado com sucesso!")
        print(f"  Localização: {self.output_dir}")


def main():
    parser = argparse.ArgumentParser(
        description='Prepara dataset de imagens para reconhecimento facial'
    )
    parser.add_argument(
        '--input',
        type=str,
        required=True,
        help='Diretório com as imagens do ESP32_CAM_DATABASE'
    )
    parser.add_argument(
        '--output',
        type=str,
        default='./dataset',
        help='Diretório de saída para o dataset organizado'
    )

    args = parser.parse_args()

    # Verifica se diretório de entrada existe
    if not os.path.exists(args.input):
        print(f"ERRO: Diretório de entrada não encontrado: {args.input}")
        sys.exit(1)

    # Prepara dataset
    preparer = DatasetPreparer(args.input, args.output)
    preparer.process_images()


if __name__ == '__main__':
    main()
