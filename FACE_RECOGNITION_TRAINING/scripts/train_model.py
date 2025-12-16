#!/usr/bin/env python3
"""
FACE RECOGNITION TRAINING - Treinamento da Rede Neural
=======================================================

Este script treina uma rede neural para reconhecimento facial binário
(Autorizado vs Não Autorizado) usando MobileNetV2 otimizado para ESP32.

Uso:
    python train_model.py --dataset ./dataset --output ./models
"""

import os
import sys
import argparse
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from datetime import datetime

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns


# Configurações
IMG_SIZE = (160, 160)
BATCH_SIZE = 32
EPOCHS = 50
LEARNING_RATE = 0.001


class FaceRecognitionTrainer:
    def __init__(self, dataset_dir, output_dir):
        self.dataset_dir = Path(dataset_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.model = None
        self.history = None

        # Timestamps para versionamento
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    def create_model(self):
        """Cria modelo baseado em MobileNetV2 (otimizado para dispositivos embarcados)"""
        print("\n" + "="*60)
        print("CRIANDO MODELO DE REDE NEURAL")
        print("="*60)
        print("Arquitetura: MobileNetV2 (Transfer Learning)")
        print("Otimizado para: ESP32-CAM")
        print(f"Tamanho de entrada: {IMG_SIZE}")
        print("Classes: 2 (Autorizado / Não Autorizado)")

        # Base model - MobileNetV2 pré-treinado
        base_model = MobileNetV2(
            input_shape=IMG_SIZE + (3,),
            include_top=False,
            weights='imagenet'
        )

        # Congela camadas base inicialmente
        base_model.trainable = False

        # Cria modelo
        inputs = keras.Input(shape=IMG_SIZE + (3,))

        # Preprocessamento
        x = keras.applications.mobilenet_v2.preprocess_input(inputs)

        # Base model
        x = base_model(x, training=False)

        # Camadas customizadas
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dropout(0.3)(x)
        x = layers.Dense(128, activation='relu')(x)
        x = layers.Dropout(0.2)(x)

        # Saída binária
        outputs = layers.Dense(1, activation='sigmoid')(x)

        # Modelo final
        model = keras.Model(inputs, outputs)

        # Compila
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
            loss='binary_crossentropy',
            metrics=['accuracy',
                    keras.metrics.Precision(),
                    keras.metrics.Recall()]
        )

        self.model = model

        print("\n✓ Modelo criado com sucesso!")
        model.summary()

        return model

    def prepare_data(self):
        """Prepara geradores de dados para treinamento e validação"""
        print("\n" + "="*60)
        print("PREPARANDO DADOS")
        print("="*60)

        # Data augmentation para treinamento
        train_datagen = ImageDataGenerator(
            rescale=1./255,
            rotation_range=20,
            width_shift_range=0.2,
            height_shift_range=0.2,
            shear_range=0.2,
            zoom_range=0.2,
            horizontal_flip=True,
            fill_mode='nearest',
            validation_split=0.2  # 80% treino, 20% validação
        )

        # Apenas rescaling para validação
        val_datagen = ImageDataGenerator(
            rescale=1./255,
            validation_split=0.2
        )

        # Gerador de treino
        train_generator = train_datagen.flow_from_directory(
            self.dataset_dir,
            target_size=IMG_SIZE,
            batch_size=BATCH_SIZE,
            class_mode='binary',
            subset='training',
            shuffle=True
        )

        # Gerador de validação
        val_generator = val_datagen.flow_from_directory(
            self.dataset_dir,
            target_size=IMG_SIZE,
            batch_size=BATCH_SIZE,
            class_mode='binary',
            subset='validation',
            shuffle=False
        )

        print(f"\nTotal de imagens de treino: {train_generator.samples}")
        print(f"Total de imagens de validação: {val_generator.samples}")
        print(f"Classes: {train_generator.class_indices}")

        return train_generator, val_generator

    def train(self):
        """Treina o modelo"""
        print("\n" + "="*60)
        print("INICIANDO TREINAMENTO")
        print("="*60)

        # Prepara dados
        train_gen, val_gen = self.prepare_data()

        # Callbacks
        callbacks = [
            # Salva melhor modelo
            ModelCheckpoint(
                filepath=str(self.output_dir / f'best_model_{self.timestamp}.h5'),
                monitor='val_accuracy',
                save_best_only=True,
                verbose=1
            ),

            # Early stopping
            EarlyStopping(
                monitor='val_loss',
                patience=10,
                restore_best_weights=True,
                verbose=1
            ),

            # Reduz learning rate
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-7,
                verbose=1
            )
        ]

        # Treina
        print(f"\nÉpocas: {EPOCHS}")
        print(f"Batch size: {BATCH_SIZE}")
        print(f"Learning rate inicial: {LEARNING_RATE}\n")

        self.history = self.model.fit(
            train_gen,
            validation_data=val_gen,
            epochs=EPOCHS,
            callbacks=callbacks,
            verbose=1
        )

        print("\n✓ Treinamento concluído!")

        # Salva modelo final
        final_model_path = self.output_dir / f'final_model_{self.timestamp}.h5'
        self.model.save(str(final_model_path))
        print(f"\n✓ Modelo salvo em: {final_model_path}")

        return self.history

    def plot_training_history(self):
        """Plota gráficos do histórico de treinamento"""
        if self.history is None:
            print("ERRO: Modelo ainda não foi treinado!")
            return

        print("\nGerando gráficos de treinamento...")

        fig, axes = plt.subplots(2, 2, figsize=(15, 10))

        # Accuracy
        axes[0, 0].plot(self.history.history['accuracy'], label='Treino')
        axes[0, 0].plot(self.history.history['val_accuracy'], label='Validação')
        axes[0, 0].set_title('Acurácia do Modelo')
        axes[0, 0].set_xlabel('Época')
        axes[0, 0].set_ylabel('Acurácia')
        axes[0, 0].legend()
        axes[0, 0].grid(True)

        # Loss
        axes[0, 1].plot(self.history.history['loss'], label='Treino')
        axes[0, 1].plot(self.history.history['val_loss'], label='Validação')
        axes[0, 1].set_title('Perda do Modelo')
        axes[0, 1].set_xlabel('Época')
        axes[0, 1].set_ylabel('Perda')
        axes[0, 1].legend()
        axes[0, 1].grid(True)

        # Precision
        axes[1, 0].plot(self.history.history['precision'], label='Treino')
        axes[1, 0].plot(self.history.history['val_precision'], label='Validação')
        axes[1, 0].set_title('Precisão do Modelo')
        axes[1, 0].set_xlabel('Época')
        axes[1, 0].set_ylabel('Precisão')
        axes[1, 0].legend()
        axes[1, 0].grid(True)

        # Recall
        axes[1, 1].plot(self.history.history['recall'], label='Treino')
        axes[1, 1].plot(self.history.history['val_recall'], label='Validação')
        axes[1, 1].set_title('Recall do Modelo')
        axes[1, 1].set_xlabel('Época')
        axes[1, 1].set_ylabel('Recall')
        axes[1, 1].legend()
        axes[1, 1].grid(True)

        plt.tight_layout()

        # Salva gráfico
        plot_path = self.output_dir / f'training_history_{self.timestamp}.png'
        plt.savefig(str(plot_path), dpi=300, bbox_inches='tight')
        print(f"✓ Gráficos salvos em: {plot_path}")

        plt.show()

    def evaluate(self):
        """Avalia o modelo no conjunto de validação"""
        print("\n" + "="*60)
        print("AVALIAÇÃO DO MODELO")
        print("="*60)

        # Prepara dados de validação
        val_datagen = ImageDataGenerator(rescale=1./255)
        val_generator = val_datagen.flow_from_directory(
            self.dataset_dir,
            target_size=IMG_SIZE,
            batch_size=BATCH_SIZE,
            class_mode='binary',
            shuffle=False
        )

        # Avalia
        results = self.model.evaluate(val_generator, verbose=1)

        print("\nResultados:")
        print(f"  Perda: {results[0]:.4f}")
        print(f"  Acurácia: {results[1]:.4f}")
        print(f"  Precisão: {results[2]:.4f}")
        print(f"  Recall: {results[3]:.4f}")

        # Salva relatório
        report_path = self.output_dir / f'evaluation_report_{self.timestamp}.txt'
        with open(report_path, 'w') as f:
            f.write("RELATÓRIO DE AVALIAÇÃO\n")
            f.write("="*60 + "\n\n")
            f.write(f"Perda: {results[0]:.4f}\n")
            f.write(f"Acurácia: {results[1]:.4f}\n")
            f.write(f"Precisão: {results[2]:.4f}\n")
            f.write(f"Recall: {results[3]:.4f}\n")

        print(f"\n✓ Relatório salvo em: {report_path}")

        return results


def main():
    parser = argparse.ArgumentParser(
        description='Treina rede neural para reconhecimento facial'
    )
    parser.add_argument(
        '--dataset',
        type=str,
        default='./dataset',
        help='Diretório do dataset preparado'
    )
    parser.add_argument(
        '--output',
        type=str,
        default='./models',
        help='Diretório para salvar modelos treinados'
    )
    parser.add_argument(
        '--epochs',
        type=int,
        default=EPOCHS,
        help=f'Número de épocas (padrão: {EPOCHS})'
    )
    parser.add_argument(
        '--batch-size',
        type=int,
        default=BATCH_SIZE,
        help=f'Tamanho do batch (padrão: {BATCH_SIZE})'
    )

    args = parser.parse_args()

    # Verifica dataset
    if not os.path.exists(args.dataset):
        print(f"ERRO: Dataset não encontrado: {args.dataset}")
        sys.exit(1)

    # Atualiza configurações
    global EPOCHS, BATCH_SIZE
    EPOCHS = args.epochs
    BATCH_SIZE = args.batch_size

    # Verifica GPU
    print("\n" + "="*60)
    print("CONFIGURAÇÃO DO SISTEMA")
    print("="*60)
    print(f"TensorFlow version: {tf.__version__}")
    print(f"GPUs disponíveis: {len(tf.config.list_physical_devices('GPU'))}")
    if len(tf.config.list_physical_devices('GPU')) > 0:
        print("✓ Treinamento será executado na GPU")
    else:
        print("⚠️  Treinamento será executado na CPU (mais lento)")

    # Cria trainer
    trainer = FaceRecognitionTrainer(args.dataset, args.output)

    # Cria modelo
    trainer.create_model()

    # Treina
    trainer.train()

    # Plota histórico
    trainer.plot_training_history()

    # Avalia
    trainer.evaluate()

    print("\n" + "="*60)
    print("TREINAMENTO FINALIZADO COM SUCESSO!")
    print("="*60)
    print(f"\nPróximos passos:")
    print("1. Revise os gráficos de treinamento")
    print("2. Execute o script de conversão para TFLite:")
    print(f"   python convert_to_tflite.py --model {args.output}/best_model_*.h5")
    print("3. Use o modelo convertido no ESP32-CAM")


if __name__ == '__main__':
    main()
