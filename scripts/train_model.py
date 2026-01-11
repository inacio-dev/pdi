#!/usr/bin/env python3
"""
============================================================================
Treina CNN para Reconhecimento de Caracteres Manuscritos v2.0
============================================================================

Modelo otimizado para ESP32 com GPU acceleration:
- Input: 64x64x1 (grayscale)
- Output: 36 classes (0-9 + A-Z)
- Mixed Precision (float16) para GPUs modernas
- tf.data.Dataset com prefetch para 100% GPU

Uso:
    python train_model.py --dataset ./dataset --output ./models --epochs 30
    python train_model.py --dataset ./dataset --batch-size 256 --epochs 50
"""

import os
import argparse
from pathlib import Path
from datetime import datetime

# Configura TensorFlow antes de importar
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model
from tensorflow.keras.callbacks import (
    ModelCheckpoint, EarlyStopping, ReduceLROnPlateau, TensorBoard
)


# ============================================================================
# CONFIGURAÇÕES
# ============================================================================

IMG_SIZE = 64           # Tamanho da imagem (igual ao dataset v3.0)
DEFAULT_BATCH_SIZE = 128  # Batch size padrão (aumentar se tiver VRAM)
DEFAULT_EPOCHS = 30


# ============================================================================
# CONFIGURAÇÃO DE GPU
# ============================================================================


def setup_gpu():
    """Configura GPU para máxima performance."""

    print("=" * 60)
    print("CONFIGURAÇÃO DE GPU")
    print("=" * 60)

    gpus = tf.config.list_physical_devices('GPU')

    if gpus:
        try:
            for gpu in gpus:
                # Permite crescimento de memória (não aloca tudo de uma vez)
                tf.config.experimental.set_memory_growth(gpu, True)

            print(f"GPU(s) detectada(s): {len(gpus)}")
            for i, gpu in enumerate(gpus):
                print(f"  [{i}] {gpu.name}")

            # Mixed Precision desabilitado para compatibilidade com TFLite
            # (TFLite não suporta operações float16)
            print("Mixed Precision: Desabilitado (compatibilidade TFLite)")

        except RuntimeError as e:
            print(f"Erro ao configurar GPU: {e}")
    else:
        print("Nenhuma GPU detectada. Usando CPU.")
        print("AVISO: Treinamento será MUITO mais lento!")

    print("=" * 60 + "\n")

    return len(gpus) > 0


# ============================================================================
# MODELO CNN PARA 64x64
# ============================================================================


def create_model(num_classes, img_size=IMG_SIZE):
    """
    Cria CNN otimizada para ESP32.

    Arquitetura para 64x64:
    - Conv(16) -> Pool -> 32x32
    - Conv(32) -> Pool -> 16x16
    - Conv(64) -> Pool -> 8x8
    - Conv(64) -> Pool -> 4x4
    - Flatten -> Dense(128) -> Dense(num_classes)

    Tamanho estimado: ~80-120KB quantizado int8
    """

    inputs = layers.Input(shape=(img_size, img_size, 1), name='input')

    # Bloco 1: 64x64 -> 32x32
    x = layers.Conv2D(16, (3, 3), padding='same')(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling2D((2, 2))(x)

    # Bloco 2: 32x32 -> 16x16
    x = layers.Conv2D(32, (3, 3), padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling2D((2, 2))(x)

    # Bloco 3: 16x16 -> 8x8
    x = layers.Conv2D(64, (3, 3), padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling2D((2, 2))(x)

    # Bloco 4: 8x8 -> 4x4
    x = layers.Conv2D(64, (3, 3), padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling2D((2, 2))(x)

    # Classificador
    x = layers.Flatten()(x)
    x = layers.Dense(128)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.Dropout(0.4)(x)

    # Output
    x = layers.Dense(num_classes)(x)
    outputs = layers.Activation('softmax', name='output')(x)

    model = Model(inputs=inputs, outputs=outputs, name='ocr_cnn_64x64')

    return model


# ============================================================================
# DATASET COM TF.DATA (OTIMIZADO PARA GPU)
# ============================================================================


def load_dataset_tf(data_dir, batch_size, img_size=IMG_SIZE, augment=False):
    """
    Carrega dataset usando tf.data para máxima performance GPU.

    Usa prefetch e parallel loading para manter GPU 100% ocupada.
    """

    data_path = Path(data_dir)

    # Lista classes
    classes = sorted([d.name for d in data_path.iterdir() if d.is_dir()])
    class_to_idx = {c: i for i, c in enumerate(classes)}
    num_classes = len(classes)

    # Lista todos os arquivos
    file_paths = []
    labels = []

    for class_name in classes:
        class_dir = data_path / class_name
        for img_file in class_dir.glob("*.png"):
            file_paths.append(str(img_file))
            labels.append(class_to_idx[class_name])

    print(f"  Arquivos encontrados: {len(file_paths)}")

    # Cria dataset
    dataset = tf.data.Dataset.from_tensor_slices((file_paths, labels))

    # Função de carregamento
    def load_image(file_path, label):
        # Lê arquivo
        img = tf.io.read_file(file_path)
        img = tf.image.decode_png(img, channels=1)
        img = tf.image.resize(img, [img_size, img_size])
        img = tf.cast(img, tf.float32) / 255.0
        return img, label

    # Função de augmentation
    def augment_image(img, label):
        # Rotação aleatória leve
        if tf.random.uniform([]) > 0.7:
            angle = tf.random.uniform([], -0.15, 0.15)  # ~8 graus
            img = rotate_image(img, angle)

        # Flip horizontal (alguns caracteres são simétricos)
        # Não aplicar para letras! Apenas se fizer sentido
        # img = tf.image.random_flip_left_right(img)

        # Brilho/Contraste
        if tf.random.uniform([]) > 0.7:
            img = tf.image.random_brightness(img, 0.1)
            img = tf.image.random_contrast(img, 0.9, 1.1)

        # Shift aleatório
        if tf.random.uniform([]) > 0.7:
            img = random_shift(img, 0.05)

        img = tf.clip_by_value(img, 0.0, 1.0)
        return img, label

    # Aplica transformações
    AUTOTUNE = tf.data.AUTOTUNE

    dataset = dataset.map(load_image, num_parallel_calls=AUTOTUNE)

    if augment:
        dataset = dataset.shuffle(buffer_size=10000)
        dataset = dataset.map(augment_image, num_parallel_calls=AUTOTUNE)

    dataset = dataset.batch(batch_size)
    dataset = dataset.prefetch(AUTOTUNE)

    return dataset, num_classes, classes


def rotate_image(img, angle):
    """Rotaciona imagem por ângulo em radianos."""
    # Usa transformação afim simplificada
    cos_a = tf.cos(angle)
    sin_a = tf.sin(angle)

    # Centro da imagem
    h = tf.cast(tf.shape(img)[0], tf.float32)
    w = tf.cast(tf.shape(img)[1], tf.float32)
    cx, cy = w / 2, h / 2

    # Matriz de transformação
    transform = [cos_a, -sin_a, cx - cx * cos_a + cy * sin_a,
                 sin_a, cos_a, cy - cx * sin_a - cy * cos_a,
                 0.0, 0.0]

    img = tf.raw_ops.ImageProjectiveTransformV3(
        images=tf.expand_dims(img, 0),
        transforms=tf.expand_dims(transform, 0),
        output_shape=tf.shape(img)[:2],
        fill_value=1.0,  # Branco
        interpolation='BILINEAR'
    )
    return img[0]


def random_shift(img, max_shift):
    """Aplica shift aleatório na imagem."""
    h = tf.cast(tf.shape(img)[0], tf.float32)
    w = tf.cast(tf.shape(img)[1], tf.float32)

    dx = tf.random.uniform([], -max_shift * w, max_shift * w)
    dy = tf.random.uniform([], -max_shift * h, max_shift * h)

    transform = [1.0, 0.0, -dx, 0.0, 1.0, -dy, 0.0, 0.0]

    img = tf.raw_ops.ImageProjectiveTransformV3(
        images=tf.expand_dims(img, 0),
        transforms=tf.expand_dims(transform, 0),
        output_shape=tf.shape(img)[:2],
        fill_value=1.0,
        interpolation='BILINEAR'
    )
    return img[0]


# ============================================================================
# TREINAMENTO
# ============================================================================


def train(dataset_dir, output_dir, epochs=DEFAULT_EPOCHS, batch_size=DEFAULT_BATCH_SIZE):
    """Treina o modelo com otimizações de GPU."""

    # Configura GPU
    has_gpu = setup_gpu()

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    dataset_path = Path(dataset_dir)

    # Carrega dados
    print("=" * 60)
    print("CARREGANDO DATASET")
    print("=" * 60)

    print("Treino:")
    train_ds, num_classes, classes = load_dataset_tf(
        dataset_path / "train", batch_size, augment=True
    )

    print("Validação:")
    val_ds, _, _ = load_dataset_tf(
        dataset_path / "val", batch_size, augment=False
    )

    print(f"\nClasses: {num_classes}")
    print(f"Exemplos: {classes[:5]}...")
    print(f"Batch size: {batch_size}")
    print(f"IMG_SIZE: {IMG_SIZE}x{IMG_SIZE}")

    # Salva mapeamento de classes
    with open(output_path / "class_mapping.txt", "w") as f:
        f.write(f"# Classes: {num_classes}\n")
        f.write(f"# IMG_SIZE: {IMG_SIZE}\n")
        for i, c in enumerate(classes):
            f.write(f"{i},{c}\n")

    # Cria modelo
    print("\n" + "=" * 60)
    print("CRIANDO MODELO")
    print("=" * 60)

    model = create_model(num_classes)
    model.summary()

    # Compila
    optimizer = keras.optimizers.Adam(learning_rate=0.001)

    model.compile(
        optimizer=optimizer,
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    # Callbacks
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    callbacks = [
        ModelCheckpoint(
            output_path / f"best_model_{timestamp}.keras",
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1
        ),
        EarlyStopping(
            monitor='val_accuracy',
            patience=10,
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-6,
            verbose=1
        ),
    ]

    # TensorBoard (opcional)
    log_dir = output_path / "logs" / timestamp
    callbacks.append(TensorBoard(log_dir=log_dir, histogram_freq=1))

    # Treina
    print("\n" + "=" * 60)
    print("TREINAMENTO")
    print("=" * 60)
    print(f"Épocas: {epochs}")
    print(f"GPU: {'Sim' if has_gpu else 'Não (CPU)'}")
    print("Mixed Precision: Não (compatibilidade TFLite)")
    print("=" * 60 + "\n")

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=callbacks,
        verbose=1
    )

    # Salva modelo final
    final_path = output_path / f"final_model_{timestamp}.keras"
    model.save(final_path)
    print(f"\nModelo salvo: {final_path}")

    # Avaliação final
    print("\n" + "=" * 60)
    print("AVALIAÇÃO FINAL")
    print("=" * 60)

    loss, acc = model.evaluate(val_ds, verbose=0)
    print(f"Val Loss: {loss:.4f}")
    print(f"Val Accuracy: {acc*100:.2f}%")

    # Salva histórico
    history_path = output_path / f"history_{timestamp}.npy"
    np.save(history_path, history.history)
    print(f"Histórico salvo: {history_path}")

    print("\n" + "=" * 60)
    print("TREINAMENTO CONCLUÍDO!")
    print("=" * 60)
    print(f"Modelo: {final_path}")
    print(f"Classes: {output_path / 'class_mapping.txt'}")
    print(f"TensorBoard: tensorboard --logdir {log_dir}")

    return model, history


# ============================================================================
# MAIN
# ============================================================================


def main():
    parser = argparse.ArgumentParser(
        description="Treina modelo OCR v2.0 (otimizado para GPU)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Exemplos:
  python train_model.py --dataset ./dataset --epochs 30
  python train_model.py --dataset ./dataset --batch-size 256 --epochs 50

TensorBoard:
  tensorboard --logdir ./models/logs
        """
    )

    parser.add_argument("--dataset", "-d", required=True, help="Diretório do dataset")
    parser.add_argument("--output", "-o", default="./models", help="Diretório de saída")
    parser.add_argument("--epochs", "-e", type=int, default=DEFAULT_EPOCHS, help=f"Épocas (default: {DEFAULT_EPOCHS})")
    parser.add_argument("--batch-size", "-b", type=int, default=DEFAULT_BATCH_SIZE, help=f"Batch size (default: {DEFAULT_BATCH_SIZE})")

    args = parser.parse_args()

    train(args.dataset, args.output, args.epochs, args.batch_size)


if __name__ == "__main__":
    main()
