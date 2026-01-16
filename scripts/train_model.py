#!/usr/bin/env python3
"""
============================================================================
Treina CNN para Contagem de Múltiplos Caracteres v4.0
============================================================================

Modelo para contar caracteres em imagens com múltiplos caracteres:
- Input: 64x64x1 (grayscale)
- Output: 36 valores (contagem de cada caractere 0-9, A-Z)

O modelo prevê quantos de cada caractere aparecem na imagem.
Exemplo de saída: [0,0,1,0,...,2,0,...] = 1x "2", 2x "A"

Uso:
    python train_model.py --dataset ./dataset --output ./models --epochs 30
    python train_model.py --dataset ./dataset --batch-size 64 --epochs 50
"""

import os
import json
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
    ModelCheckpoint, EarlyStopping, ReduceLROnPlateau, TensorBoard, Callback
)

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

IMG_SIZE = 64           # Tamanho da imagem (igual ao dataset v4.0)
NUM_CLASSES = 36        # 0-9 + A-Z
MAX_COUNT = 5           # Máximo de cada caractere por imagem
DEFAULT_BATCH_SIZE = 64
DEFAULT_EPOCHS = 30

# Mapeamento de caracteres
CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"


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
                tf.config.experimental.set_memory_growth(gpu, True)

            print(f"GPU(s) detectada(s): {len(gpus)}")
            for i, gpu in enumerate(gpus):
                print(f"  [{i}] {gpu.name}")

            print("Mixed Precision: Desabilitado (compatibilidade TFLite)")

        except RuntimeError as e:
            print(f"Erro ao configurar GPU: {e}")
    else:
        print("Nenhuma GPU detectada. Usando CPU.")
        print("AVISO: Treinamento será MUITO mais lento!")

    print("=" * 60 + "\n")

    return len(gpus) > 0


# ============================================================================
# MODELO CNN PARA CONTAGEM DE CARACTERES
# ============================================================================


def create_model(num_classes=NUM_CLASSES, max_count=MAX_COUNT, img_size=IMG_SIZE):
    """
    Cria CNN LEVE para contagem de múltiplos caracteres (otimizada para ESP32).

    Arquitetura compacta (~100KB quantizado):
    - 4 camadas convolucionais (16->32->64->64 filtros)
    - 1 camada densa (128 neurônios)
    - Output: 36 valores (contagem de cada caractere)

    Abordagem: Regressão multi-output
    Cada saída representa a contagem (0 a max_count) de um caractere.
    """

    inputs = layers.Input(shape=(img_size, img_size, 1), name='input')

    # Bloco 1: 64x64 -> 32x32
    x = layers.Conv2D(16, (3, 3), padding='same', activation='relu')(inputs)
    x = layers.MaxPooling2D((2, 2))(x)

    # Bloco 2: 32x32 -> 16x16
    x = layers.Conv2D(32, (3, 3), padding='same', activation='relu')(x)
    x = layers.MaxPooling2D((2, 2))(x)

    # Bloco 3: 16x16 -> 8x8
    x = layers.Conv2D(64, (3, 3), padding='same', activation='relu')(x)
    x = layers.MaxPooling2D((2, 2))(x)

    # Bloco 4: 8x8 -> 4x4
    x = layers.Conv2D(64, (3, 3), padding='same', activation='relu')(x)
    x = layers.MaxPooling2D((2, 2))(x)

    # Classificador compacto
    x = layers.Flatten()(x)  # 4*4*64 = 1024
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.3)(x)

    # Output: 36 contagens (uma para cada caractere)
    x = layers.Dense(num_classes)(x)
    outputs = layers.Activation('sigmoid', name='output')(x)

    model = Model(inputs=inputs, outputs=outputs, name='char_counter_lite')

    return model


# ============================================================================
# DATASET LOADER
# ============================================================================


def load_dataset(data_dir, batch_size, img_size=IMG_SIZE):
    """
    Carrega dataset no formato v4.0 (múltiplos caracteres).

    Estrutura esperada:
    data_dir/
    ├── images/
    │   ├── img_000001.png
    │   └── ...
    └── labels.json  # {"img_000001.png": {"A": 1, "W": 2}, ...}
    """

    data_path = Path(data_dir)
    images_path = data_path / "images"
    labels_path = data_path / "labels.json"

    # Carrega labels
    with open(labels_path) as f:
        labels_dict = json.load(f)

    print(f"  Imagens encontradas: {len(labels_dict)}")

    # Lista arquivos e labels
    file_paths = []
    labels = []

    for filename, char_counts in labels_dict.items():
        img_path = images_path / filename
        if img_path.exists():
            file_paths.append(str(img_path))

            # Converte dict de contagem para vetor [0-9, A-Z]
            label_vector = np.zeros(NUM_CLASSES, dtype=np.float32)
            for char, count in char_counts.items():
                if char in CHARS:
                    idx = CHARS.index(char)
                    label_vector[idx] = min(count, MAX_COUNT) / MAX_COUNT  # Normaliza para [0,1]
            labels.append(label_vector)

    labels = np.array(labels)

    # Cria dataset
    dataset = tf.data.Dataset.from_tensor_slices((file_paths, labels))

    def load_image(file_path, label):
        img = tf.io.read_file(file_path)
        img = tf.image.decode_png(img, channels=1)
        img = tf.image.resize(img, [img_size, img_size])
        img = tf.cast(img, tf.float32) / 255.0
        return img, label

    AUTOTUNE = tf.data.AUTOTUNE
    dataset = dataset.map(load_image, num_parallel_calls=AUTOTUNE)
    dataset = dataset.shuffle(buffer_size=min(10000, len(file_paths)))
    dataset = dataset.batch(batch_size)
    dataset = dataset.prefetch(AUTOTUNE)

    return dataset, len(file_paths), labels


# ============================================================================
# MÉTRICAS CUSTOMIZADAS
# ============================================================================


def count_mae(y_true, y_pred):
    """Mean Absolute Error em termos de contagem (desnormalizado)."""
    return tf.reduce_mean(tf.abs(y_true * MAX_COUNT - y_pred * MAX_COUNT))


def count_accuracy(y_true, y_pred):
    """Acurácia: considera correto se a contagem arredondada está correta."""
    y_true_counts = tf.round(y_true * MAX_COUNT)
    y_pred_counts = tf.round(y_pred * MAX_COUNT)
    correct = tf.cast(tf.equal(y_true_counts, y_pred_counts), tf.float32)
    return tf.reduce_mean(correct)


# ============================================================================
# CALLBACK PARA LOGGING
# ============================================================================


class DetailedLogger(Callback):
    """Callback para logging detalhado."""

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        mae = logs.get('count_mae', 0)
        val_mae = logs.get('val_count_mae', 0)
        acc = logs.get('count_accuracy', 0) * 100
        val_acc = logs.get('val_count_accuracy', 0) * 100

        print(f"  → MAE: {mae:.3f} (val: {val_mae:.3f}) | "
              f"Acc: {acc:.1f}% (val: {val_acc:.1f}%)")


# ============================================================================
# GERAÇÃO DE GRÁFICOS
# ============================================================================


def generate_training_charts(history, output_dir, train_labels, val_labels):
    """Gera gráficos do treinamento para documentação."""

    if not MATPLOTLIB_AVAILABLE:
        print("AVISO: matplotlib não disponível. Pulando gráficos.")
        return

    charts_path = Path(output_dir) / "charts"
    charts_path.mkdir(parents=True, exist_ok=True)

    print("\nGerando gráficos de treinamento...")

    # =========================================================================
    # GRÁFICO 1: Loss ao longo das épocas
    # =========================================================================
    print("  - Curva de Loss...")

    fig, ax = plt.subplots(figsize=(10, 6))
    epochs = range(1, len(history.history['loss']) + 1)

    ax.plot(epochs, history.history['loss'], 'b-', label='Treino', linewidth=2)
    ax.plot(epochs, history.history['val_loss'], 'r-', label='Validação', linewidth=2)

    ax.set_xlabel('Época', fontsize=12)
    ax.set_ylabel('Loss (MSE)', fontsize=12)
    ax.set_title('Curva de Loss durante Treinamento', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    # Marca melhor época
    best_epoch = np.argmin(history.history['val_loss']) + 1
    best_loss = min(history.history['val_loss'])
    ax.axvline(x=best_epoch, color='g', linestyle='--', alpha=0.7)
    ax.annotate(f'Melhor: {best_loss:.4f}\n(época {best_epoch})',
                xy=(best_epoch, best_loss), xytext=(best_epoch + 1, best_loss + 0.01),
                fontsize=9, arrowprops=dict(arrowstyle='->', color='green'))

    plt.tight_layout()
    plt.savefig(charts_path / 'loss_curve.png', dpi=150)
    plt.close()

    # =========================================================================
    # GRÁFICO 2: MAE ao longo das épocas
    # =========================================================================
    print("  - Curva de MAE...")

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(epochs, history.history['count_mae'], 'b-', label='Treino', linewidth=2)
    ax.plot(epochs, history.history['val_count_mae'], 'r-', label='Validação', linewidth=2)

    ax.set_xlabel('Época', fontsize=12)
    ax.set_ylabel('MAE (Erro Médio Absoluto)', fontsize=12)
    ax.set_title('Mean Absolute Error - Contagem de Caracteres', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(charts_path / 'mae_curve.png', dpi=150)
    plt.close()

    # =========================================================================
    # GRÁFICO 3: Acurácia ao longo das épocas
    # =========================================================================
    print("  - Curva de Acurácia...")

    fig, ax = plt.subplots(figsize=(10, 6))

    train_acc = [x * 100 for x in history.history['count_accuracy']]
    val_acc = [x * 100 for x in history.history['val_count_accuracy']]

    ax.plot(epochs, train_acc, 'b-', label='Treino', linewidth=2)
    ax.plot(epochs, val_acc, 'r-', label='Validação', linewidth=2)

    ax.set_xlabel('Época', fontsize=12)
    ax.set_ylabel('Acurácia (%)', fontsize=12)
    ax.set_title('Acurácia de Contagem por Caractere', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0, 100])

    # Melhor acurácia
    best_acc = max(val_acc)
    best_epoch_acc = val_acc.index(best_acc) + 1
    ax.axhline(y=best_acc, color='g', linestyle='--', alpha=0.7)
    ax.text(len(epochs) * 0.7, best_acc + 2, f'Melhor: {best_acc:.1f}%', fontsize=10, color='green')

    plt.tight_layout()
    plt.savefig(charts_path / 'accuracy_curve.png', dpi=150)
    plt.close()

    # =========================================================================
    # GRÁFICO 4: Distribuição de labels no dataset
    # =========================================================================
    print("  - Distribuição de contagens...")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Total de caracteres por classe
    total_per_class = (train_labels.sum(axis=0) * MAX_COUNT).astype(int)

    # Dígitos
    ax1.bar(list(CHARS[:10]), total_per_class[:10], color='#3498db', edgecolor='black')
    ax1.set_xlabel('Dígito', fontsize=12)
    ax1.set_ylabel('Contagem Total', fontsize=12)
    ax1.set_title('Distribuição de Dígitos (Treino)', fontsize=12, fontweight='bold')
    ax1.grid(axis='y', alpha=0.3)

    # Letras
    ax2.bar(list(CHARS[10:]), total_per_class[10:], color='#e74c3c', edgecolor='black')
    ax2.set_xlabel('Letra', fontsize=12)
    ax2.set_ylabel('Contagem Total', fontsize=12)
    ax2.set_title('Distribuição de Letras (Treino)', fontsize=12, fontweight='bold')
    ax2.grid(axis='y', alpha=0.3)
    plt.xticks(fontsize=8)

    plt.tight_layout()
    plt.savefig(charts_path / 'label_distribution.png', dpi=150)
    plt.close()

    # =========================================================================
    # GRÁFICO 5: Resumo do treinamento
    # =========================================================================
    print("  - Resumo do treinamento...")

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.axis('off')

    final_loss = history.history['val_loss'][-1]
    final_mae = history.history['val_count_mae'][-1]
    final_acc = history.history['val_count_accuracy'][-1] * 100
    best_acc = max(history.history['val_count_accuracy']) * 100

    summary_text = f"""
    RESUMO DO TREINAMENTO v4.0
    {'='*50}

    MODELO:
    • Tipo: CNN Multi-Output Regression
    • Input: {IMG_SIZE}x{IMG_SIZE}x1
    • Output: {NUM_CLASSES} valores (contagem por caractere)
    • Max contagem: {MAX_COUNT}

    DATASET:
    • Treino: {len(train_labels):,} imagens
    • Validação: {len(val_labels):,} imagens

    TREINAMENTO:
    • Épocas: {len(history.history['loss'])}
    • Batch Size: {DEFAULT_BATCH_SIZE}

    RESULTADOS FINAIS:
    • Loss (val): {final_loss:.4f}
    • MAE (val): {final_mae:.3f} caracteres
    • Acurácia (val): {final_acc:.1f}%
    • Melhor Acurácia: {best_acc:.1f}%

    INTERPRETAÇÃO DO MAE:
    • MAE < 0.5: Excelente
    • MAE < 1.0: Bom
    • MAE > 1.0: Precisa melhorar
    """

    ax.text(0.05, 0.95, summary_text, transform=ax.transAxes, fontsize=11,
            verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='#f0f0f0', alpha=0.8))

    plt.tight_layout()
    plt.savefig(charts_path / 'training_summary.png', dpi=150)
    plt.close()

    print(f"\n  Gráficos salvos em: {charts_path}/")
    print(f"    - loss_curve.png")
    print(f"    - mae_curve.png")
    print(f"    - accuracy_curve.png")
    print(f"    - label_distribution.png")
    print(f"    - training_summary.png")


# ============================================================================
# TREINAMENTO
# ============================================================================


def train(dataset_dir, output_dir, epochs=DEFAULT_EPOCHS, batch_size=DEFAULT_BATCH_SIZE):
    """Treina o modelo de contagem de caracteres."""

    # Configura GPU
    has_gpu = setup_gpu()

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    dataset_path = Path(dataset_dir)

    # Carrega dados
    print("=" * 60)
    print("CARREGANDO DATASET v4.0 (Múltiplos Caracteres)")
    print("=" * 60)

    print("Treino:")
    train_ds, num_train, train_labels = load_dataset(
        dataset_path / "train", batch_size
    )

    print("Validação:")
    val_ds, num_val, val_labels = load_dataset(
        dataset_path / "val", batch_size
    )

    print(f"\nTotal: {num_train + num_val} imagens")
    print(f"Classes: {NUM_CLASSES} (0-9, A-Z)")
    print(f"Max contagem por classe: {MAX_COUNT}")
    print(f"Batch size: {batch_size}")

    # Salva mapeamento de classes
    with open(output_path / "class_mapping.txt", "w") as f:
        f.write(f"# Classes: {NUM_CLASSES}\n")
        f.write(f"# IMG_SIZE: {IMG_SIZE}\n")
        f.write(f"# MAX_COUNT: {MAX_COUNT}\n")
        f.write(f"# Type: multi_char_counting\n")
        for i, c in enumerate(CHARS):
            f.write(f"{i},{c}\n")

    # Cria modelo
    print("\n" + "=" * 60)
    print("CRIANDO MODELO")
    print("=" * 60)

    model = create_model()
    model.summary()

    # Compila
    optimizer = keras.optimizers.Adam(learning_rate=0.0005)

    model.compile(
        optimizer=optimizer,
        loss='binary_crossentropy',  # Melhor para dados esparsos multi-label
        metrics=[count_mae, count_accuracy]
    )

    # Callbacks
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    callbacks = [
        ModelCheckpoint(
            output_path / f"best_model_{timestamp}.keras",
            monitor='val_count_mae',
            save_best_only=True,
            mode='min',
            verbose=1
        ),
        EarlyStopping(
            monitor='val_count_mae',
            patience=15,
            restore_best_weights=True,
            mode='min',
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-6,
            verbose=1
        ),
        DetailedLogger()
    ]

    # TensorBoard
    log_dir = output_path / "logs" / timestamp
    callbacks.append(TensorBoard(log_dir=log_dir, histogram_freq=1))

    # Treina
    print("\n" + "=" * 60)
    print("TREINAMENTO")
    print("=" * 60)
    print(f"Épocas: {epochs}")
    print(f"GPU: {'Sim' if has_gpu else 'Não (CPU)'}")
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

    results = model.evaluate(val_ds, verbose=0)
    print(f"Val Loss (MSE): {results[0]:.4f}")
    print(f"Val MAE: {results[1]:.3f} caracteres")
    print(f"Val Accuracy: {results[2]*100:.1f}%")

    # Gera gráficos
    generate_training_charts(history, output_path, train_labels, val_labels)

    # Salva histórico
    history_path = output_path / f"history_{timestamp}.npy"
    np.save(history_path, history.history)

    print("\n" + "=" * 60)
    print("TREINAMENTO CONCLUÍDO!")
    print("=" * 60)
    print(f"Modelo: {final_path}")
    print(f"Classes: {output_path / 'class_mapping.txt'}")
    print(f"Gráficos: {output_path / 'charts'}")
    print(f"TensorBoard: tensorboard --logdir {log_dir}")

    return model, history


# ============================================================================
# MAIN
# ============================================================================


def main():
    parser = argparse.ArgumentParser(
        description="Treina modelo v4.0 - Contagem de múltiplos caracteres",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Exemplos:
  python train_model.py --dataset ./dataset --epochs 30
  python train_model.py --dataset ./dataset --batch-size 32 --epochs 50

O modelo conta quantos de cada caractere (0-9, A-Z) aparecem na imagem.
Output: 36 valores representando a contagem de cada caractere.

TensorBoard:
  tensorboard --logdir ./models/logs
        """
    )

    parser.add_argument("--dataset", "-d", required=True, help="Diretório do dataset")
    parser.add_argument("--output", "-o", default="./models", help="Diretório de saída")
    parser.add_argument("--epochs", "-e", type=int, default=DEFAULT_EPOCHS,
                        help=f"Épocas (default: {DEFAULT_EPOCHS})")
    parser.add_argument("--batch-size", "-b", type=int, default=DEFAULT_BATCH_SIZE,
                        help=f"Batch size (default: {DEFAULT_BATCH_SIZE})")

    args = parser.parse_args()

    train(args.dataset, args.output, args.epochs, args.batch_size)


if __name__ == "__main__":
    main()
