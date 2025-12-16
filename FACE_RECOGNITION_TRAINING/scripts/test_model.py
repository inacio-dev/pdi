#!/usr/bin/env python3
"""
FACE RECOGNITION TRAINING - Teste do Modelo
============================================

Testa o modelo treinado com novas imagens.

Uso:
    python test_model.py --model ./models/best_model.h5 --image foto.jpg
    python test_model.py --model ./models/best_model.h5 --camera
"""

import cv2
import numpy as np
import argparse
from pathlib import Path
from tensorflow import keras
from mtcnn import MTCNN


IMG_SIZE = (160, 160)


class FaceRecognitionTester:
    def __init__(self, model_path):
        self.model_path = Path(model_path)
        self.model = None
        self.detector = MTCNN()

        self.load_model()

    def load_model(self):
        """Carrega modelo treinado"""
        print(f"Carregando modelo: {self.model_path}")
        self.model = keras.models.load_model(str(self.model_path))
        print("✓ Modelo carregado!")

    def detect_and_extract_face(self, image):
        """Detecta e extrai rosto da imagem"""
        # Detecta rostos
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        detections = self.detector.detect_faces(rgb_image)

        if len(detections) == 0:
            return None, None

        # Pega primeiro rosto
        x, y, w, h = detections[0]['box']

        # Adiciona margem
        margin = 20
        x = max(0, x - margin)
        y = max(0, y - margin)
        w = w + 2 * margin
        h = h + 2 * margin

        # Extrai rosto
        face = rgb_image[y:y+h, x:x+w]
        face_resized = cv2.resize(face, IMG_SIZE)

        return face_resized, (x, y, w, h)

    def predict(self, face):
        """Faz predição no rosto extraído"""
        # Prepara imagem
        face_array = np.expand_dims(face, axis=0)
        face_array = face_array.astype('float32') / 255.0

        # Predição
        prediction = self.model.predict(face_array, verbose=0)[0][0]

        # Classifica (threshold 0.5)
        is_authorized = prediction >= 0.5
        confidence = prediction if is_authorized else (1 - prediction)

        return is_authorized, confidence

    def test_image(self, image_path):
        """Testa uma imagem"""
        print(f"\nTestando imagem: {image_path}")

        # Carrega imagem
        image = cv2.imread(str(image_path))
        if image is None:
            print("ERRO: Não foi possível carregar a imagem!")
            return

        # Detecta rosto
        face, bbox = self.detect_and_extract_face(image)

        if face is None:
            print("Nenhum rosto detectado!")
            return

        # Predição
        is_authorized, confidence = self.predict(face)

        # Resultado
        result = "AUTORIZADO" if is_authorized else "NÃO AUTORIZADO"
        color = (0, 255, 0) if is_authorized else (0, 0, 255)

        print(f"Resultado: {result}")
        print(f"Confiança: {confidence*100:.2f}%")

        # Desenha na imagem
        x, y, w, h = bbox
        cv2.rectangle(image, (x, y), (x+w, y+h), color, 2)

        # Texto
        text = f"{result} ({confidence*100:.1f}%)"
        cv2.putText(image, text, (x, y-10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

        # Mostra
        cv2.imshow('Resultado', image)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    def test_camera(self):
        """Testa com câmera em tempo real"""
        print("\nIniciando teste com câmera...")
        print("Pressione 'q' para sair")

        cap = cv2.VideoCapture(0)

        if not cap.isOpened():
            print("ERRO: Não foi possível abrir a câmera!")
            return

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Detecta rosto
            face, bbox = self.detect_and_extract_face(frame)

            if face is not None:
                # Predição
                is_authorized, confidence = self.predict(face)

                # Resultado
                result = "AUTORIZADO" if is_authorized else "NAO AUTORIZADO"
                color = (0, 255, 0) if is_authorized else (0, 0, 255)

                # Desenha
                x, y, w, h = bbox
                cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)

                # Texto
                text = f"{result} ({confidence*100:.1f}%)"
                cv2.putText(frame, text, (x, y-10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

            # Mostra
            cv2.imshow('Face Recognition - Press Q to quit', frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(
        description='Testa modelo de reconhecimento facial'
    )
    parser.add_argument(
        '--model',
        type=str,
        required=True,
        help='Caminho para o modelo .h5'
    )
    parser.add_argument(
        '--image',
        type=str,
        help='Caminho para imagem de teste'
    )
    parser.add_argument(
        '--camera',
        action='store_true',
        help='Teste com câmera em tempo real'
    )

    args = parser.parse_args()

    # Verifica argumentos
    if not args.image and not args.camera:
        parser.error("Especifique --image ou --camera")

    # Cria tester
    tester = FaceRecognitionTester(args.model)

    # Testa
    if args.camera:
        tester.test_camera()
    else:
        tester.test_image(args.image)


if __name__ == '__main__':
    main()
