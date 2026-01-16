#!/usr/bin/env python3
"""
============================================================================
GERADOR DE DATASET v4.0 - Múltiplos Caracteres por Imagem
============================================================================

Este script gera imagens com MÚLTIPLOS caracteres para detecção e contagem:

1. Cada imagem contém 1-5 caracteres aleatórios
2. Caracteres são posicionados sem sobreposição
3. Cada caractere tem rotação/escala/distorção individual
4. Output: imagens + JSON com contagem de cada classe

PIPELINE:
---------
[Múltiplos caracteres] → Canvas 680x680 → Resize 64x64 → Grayscale → PNG + JSON

Estrutura de saída:
-------------------
dataset/
├── train/
│   ├── images/
│   │   ├── img_00001.png
│   │   └── ...
│   └── labels.json  # {"img_00001.png": {"A": 1, "W": 2}, ...}
└── val/
    ├── images/
    └── labels.json

Uso:
    python generate_dataset.py -o ./dataset -n 5000
    python generate_dataset.py -o ./dataset -n 5000 --max-chars 3
    python generate_dataset.py --preview
"""

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path
from multiprocessing import Pool, cpu_count
from functools import partial
from collections import Counter

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter, map_coordinates

# Importa matplotlib apenas quando necessário (para não atrasar workers)
try:
    import matplotlib
    matplotlib.use('Agg')  # Backend não-interativo
    import matplotlib.pyplot as plt
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False

# ============================================================================
# CONFIGURAÇÕES
# ============================================================================

CANVAS_SIZE = 680  # Tamanho do canvas web (igual ao HTML)
IMG_SIZE = 64      # Tamanho final após resize (igual ao que ESP32 recebe)

# Configurações de múltiplos caracteres
MIN_CHARS = 1      # Mínimo de caracteres por imagem
MAX_CHARS = 5      # Máximo de caracteres por imagem

# Range de tamanhos (permite variação dentro da mesma imagem)
# Canvas = 680, então max size ~ 600 para caber com margem
SIZE_SMALL = (80, 140)     # Caractere pequeno
SIZE_MEDIUM = (140, 220)   # Caractere médio
SIZE_LARGE = (220, 350)    # Caractere grande
SIZE_HUGE = (350, 500)     # Caractere enorme (1 só na imagem)

# Caracteres disponíveis
DIGITS = "0123456789"
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
ALL_CHARS = DIGITS + LETTERS  # 36 classes

# Variável global para fontes (necessário para multiprocessing)
FONTS_CACHE = None


# ============================================================================
# FUNÇÕES AUXILIARES
# ============================================================================


def find_system_fonts():
    """Busca fontes disponíveis no sistema."""
    font_candidates = [
        # Fontes sans-serif
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
        "/usr/share/fonts/truetype/ubuntu/Ubuntu-R.ttf",
        "/usr/share/fonts/truetype/ubuntu/Ubuntu-B.ttf",
        # Fontes mono
        "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
        "/usr/share/fonts/truetype/freefont/FreeMono.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        # Fontes serif
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
    ]

    # Busca adicional em diretórios
    extra_dirs = [
        "/usr/share/fonts/truetype/",
        "/usr/share/fonts/opentype/",
        "/usr/local/share/fonts/",
        os.path.expanduser("~/.fonts/"),
        os.path.expanduser("~/.local/share/fonts/"),
        # Fontes do projeto
        str(Path(__file__).parent.parent / "fonts"),
    ]

    for font_dir in extra_dirs:
        if os.path.exists(font_dir):
            for root, dirs, files in os.walk(font_dir):
                for f in files:
                    if f.endswith((".ttf", ".otf", ".TTF", ".OTF")):
                        font_candidates.append(os.path.join(root, f))

    # Filtra fontes com watermarks (demo, personal use, etc.)
    blocked_keywords = [
        "personal_use", "personal use", "demo", "trial",
        "sample", "preview", "watermark"
    ]

    available_fonts = []
    for path in font_candidates:
        if os.path.exists(path):
            path_lower = path.lower()
            is_blocked = any(keyword in path_lower for keyword in blocked_keywords)
            if not is_blocked:
                available_fonts.append(path)

    available_fonts = list(set(available_fonts))

    if not available_fonts:
        print("AVISO: Nenhuma fonte encontrada, usando fonte padrão")
        return [None]

    return available_fonts


# ============================================================================
# DISTORÇÕES (aplicadas individualmente em cada caractere)
# ============================================================================


def elastic_distortion(image, alpha=15, sigma=4):
    """Distorção elástica - simula tremor da mão."""
    shape = image.shape
    dx = gaussian_filter((np.random.rand(*shape) * 2 - 1), sigma) * alpha
    dy = gaussian_filter((np.random.rand(*shape) * 2 - 1), sigma) * alpha
    x, y = np.meshgrid(np.arange(shape[1]), np.arange(shape[0]))
    indices = (
        np.clip(y + dy, 0, shape[0] - 1).astype(np.float32),
        np.clip(x + dx, 0, shape[1] - 1).astype(np.float32),
    )
    return map_coordinates(image, indices, order=1, mode="constant", cval=255)


def apply_char_distortions(img_array, char_size):
    """
    Aplica distorções a um caractere individual.
    Retorna imagem distorcida e seu tamanho efetivo.
    """
    h, w = img_array.shape

    # 1. Rotação individual (±15 graus)
    rotation_angle = random.uniform(-15, 15)
    center = (w // 2, h // 2)
    rotation_matrix = cv2.getRotationMatrix2D(center, rotation_angle, 1.0)
    img_array = cv2.warpAffine(img_array, rotation_matrix, (w, h), borderValue=255)

    # 2. Distorção elástica leve (50% chance)
    if random.random() < 0.5:
        alpha = random.uniform(5, 12)
        sigma = random.uniform(3, 5)
        img_array = elastic_distortion(img_array, alpha=alpha, sigma=sigma)

    # 3. Variação de espessura (erosão/dilatação)
    if random.random() < 0.4:
        kernel = np.ones((2, 2), np.uint8)
        if random.random() < 0.5:
            img_array = cv2.erode(img_array, kernel, iterations=1)
        else:
            img_array = cv2.dilate(img_array, kernel, iterations=1)

    return img_array


def get_char_bounding_box(img_array):
    """
    Encontra o bounding box do caractere (área não-branca).
    Retorna (x, y, w, h) ou None se não encontrar.
    """
    # Encontra pixels não-brancos (< 250)
    mask = img_array < 250
    if not mask.any():
        return None

    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)

    if not rows.any() or not cols.any():
        return None

    y_min, y_max = np.where(rows)[0][[0, -1]]
    x_min, x_max = np.where(cols)[0][[0, -1]]

    return (x_min, y_min, x_max - x_min + 1, y_max - y_min + 1)


# ============================================================================
# GERAÇÃO DE CARACTERE INDIVIDUAL
# ============================================================================


def render_single_char(char, fonts, font_size):
    """
    Renderiza um único caractere em uma imagem temporária.
    Retorna imagem grayscale com fundo branco e o bounding box.
    """
    # Cria canvas maior para permitir rotação sem corte
    padding = int(font_size * 0.5)
    temp_size = font_size + padding * 2
    canvas = Image.new("L", (temp_size, temp_size), color=255)
    draw = ImageDraw.Draw(canvas)

    # Seleciona fonte
    font_path = random.choice(fonts)
    try:
        if font_path:
            font = ImageFont.truetype(font_path, font_size)
        else:
            font = ImageFont.load_default()
    except Exception:
        font = ImageFont.load_default()

    # Calcula posição para centralizar
    try:
        bbox = draw.textbbox((0, 0), char, font=font)
        text_width = bbox[2] - bbox[0]
        text_height = bbox[3] - bbox[1]
    except Exception:
        text_width = font_size
        text_height = font_size

    x = (temp_size - text_width) // 2
    y = (temp_size - text_height) // 2

    # Cor do traço (preto ou quase preto)
    stroke_color = random.randint(0, 30)

    # Desenha o caractere
    draw.text((x, y), char, fill=stroke_color, font=font)

    # Converte para numpy e aplica distorções
    img_array = np.array(canvas)
    img_array = apply_char_distortions(img_array, font_size)

    # Encontra bounding box real do caractere
    bbox = get_char_bounding_box(img_array)
    if bbox is None:
        return None, None

    # Recorta para o bounding box com pequena margem
    x, y, w, h = bbox
    margin = 5
    x = max(0, x - margin)
    y = max(0, y - margin)
    w = min(temp_size - x, w + margin * 2)
    h = min(temp_size - y, h + margin * 2)

    cropped = img_array[y:y+h, x:x+w]

    return cropped, (w, h)


# ============================================================================
# POSICIONAMENTO SEM SOBREPOSIÇÃO
# ============================================================================


def check_overlap(new_rect, placed_rects, margin=10):
    """
    Verifica se um novo retângulo sobrepõe com os já colocados.
    new_rect e placed_rects são tuplas (x, y, w, h).
    """
    nx, ny, nw, nh = new_rect

    for px, py, pw, ph in placed_rects:
        # Adiciona margem
        if (nx < px + pw + margin and
            nx + nw + margin > px and
            ny < py + ph + margin and
            ny + nh + margin > py):
            return True

    return False


def find_valid_position(char_size, placed_rects, canvas_size, max_attempts=50):
    """
    Encontra uma posição válida para um caractere sem sobreposição.
    Retorna (x, y) ou None se não conseguir.
    """
    w, h = char_size
    margin = 10

    # Verifica se o caractere cabe no canvas
    max_x = canvas_size - w - margin
    max_y = canvas_size - h - margin

    if max_x < margin or max_y < margin:
        # Caractere muito grande, centraliza
        x = max(0, (canvas_size - w) // 2)
        y = max(0, (canvas_size - h) // 2)
        if not check_overlap((x, y, w, h), placed_rects):
            return (x, y)
        return None

    for _ in range(max_attempts):
        x = random.randint(margin, max_x)
        y = random.randint(margin, max_y)

        new_rect = (x, y, w, h)

        if not check_overlap(new_rect, placed_rects):
            return (x, y)

    return None


# ============================================================================
# GERAÇÃO DE IMAGEM COM MÚLTIPLOS CARACTERES
# ============================================================================


def generate_multi_char_image(fonts, min_chars=MIN_CHARS, max_chars=MAX_CHARS):
    """
    Gera uma imagem com múltiplos caracteres de tamanhos VARIADOS.

    Melhorias v4.2:
    - Tamanhos variados NA MESMA imagem (ex: 1 A grande + 2 W pequenos)
    - Permite repetições: "3 A" ou "2 W + 1 X"
    - Posicionamento dinâmico sem sobreposição

    Retorna:
        - img_array: imagem 64x64 grayscale
        - char_counts: dict com contagem de cada caractere {"A": 2, "W": 1}
    """
    # Cria canvas branco
    canvas = np.ones((CANVAS_SIZE, CANVAS_SIZE), dtype=np.uint8) * 255

    # Decide quantos caracteres colocar (total)
    num_chars = random.randint(min_chars, max_chars)

    # Decide quantos caracteres ÚNICOS (permite repetição)
    if num_chars == 1:
        num_unique = 1
    else:
        # 50% chance de ter repetição
        if random.random() < 0.5:
            num_unique = random.randint(1, max(1, num_chars - 1))
        else:
            num_unique = min(num_chars, random.randint(2, num_chars))

    # Seleciona caracteres únicos
    unique_chars = random.sample(ALL_CHARS, num_unique)

    # Distribui as contagens entre os caracteres únicos
    selected_chars = []
    remaining = num_chars
    for i, char in enumerate(unique_chars):
        if i == len(unique_chars) - 1:
            count = remaining
        else:
            count = random.randint(1, remaining - (len(unique_chars) - i - 1))
        selected_chars.extend([char] * count)
        remaining -= count

    random.shuffle(selected_chars)

    # Gera tamanhos VARIADOS para cada caractere
    char_sizes_list = _generate_varied_sizes(num_chars)

    placed_rects = []
    placed_chars = []

    for i, char in enumerate(selected_chars):
        # Pega o tamanho designado para este caractere
        size_range = char_sizes_list[i] if i < len(char_sizes_list) else SIZE_SMALL
        font_size = random.randint(size_range[0], size_range[1])

        # Renderiza o caractere
        char_img, char_size = render_single_char(char, fonts, font_size)

        if char_img is None or char_size is None:
            continue

        # Encontra posição válida (sem sobreposição)
        position = find_valid_position(char_size, placed_rects, CANVAS_SIZE)

        if position is None:
            # Tenta com tamanho menor
            font_size = random.randint(SIZE_SMALL[0], SIZE_SMALL[1])
            char_img, char_size = render_single_char(char, fonts, font_size)
            if char_img is None:
                continue
            position = find_valid_position(char_size, placed_rects, CANVAS_SIZE)
            if position is None:
                continue

        x, y = position
        w, h = char_size

        # Coloca o caractere no canvas
        ch, cw = char_img.shape
        end_y = min(y + ch, CANVAS_SIZE)
        end_x = min(x + cw, CANVAS_SIZE)
        crop_h = end_y - y
        crop_w = end_x - x

        region = canvas[y:end_y, x:end_x]
        char_region = char_img[:crop_h, :crop_w]
        canvas[y:end_y, x:end_x] = np.minimum(region, char_region)

        placed_rects.append((x, y, w, h))
        placed_chars.append(char)

    # Se não conseguiu colocar nenhum caractere, tenta novamente
    if not placed_chars:
        return generate_multi_char_image(fonts, min_chars, max_chars)

    # Resize para 64x64
    img_64 = cv2.resize(canvas, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
    img_64 = cv2.normalize(img_64, None, 0, 255, cv2.NORM_MINMAX)

    # Conta caracteres
    char_counts = dict(Counter(placed_chars))

    return img_64.astype(np.uint8), char_counts


def _generate_varied_sizes(num_chars):
    """
    Gera lista de tamanhos variados para os caracteres.

    Exemplos:
    - 1 char: [HUGE] (enorme, preenche tudo)
    - 2 chars: [LARGE, LARGE] ou [LARGE, SMALL] ou [MEDIUM, MEDIUM]
    - 3 chars: [LARGE, SMALL, SMALL] ou [MEDIUM, MEDIUM, MEDIUM]
    - 4-5 chars: mix de tamanhos
    """
    if num_chars == 1:
        # 1 caractere: sempre grande/enorme
        return [random.choice([SIZE_HUGE, SIZE_LARGE])]

    elif num_chars == 2:
        # 2 caracteres: várias combinações
        options = [
            [SIZE_LARGE, SIZE_LARGE],      # Dois grandes
            [SIZE_LARGE, SIZE_SMALL],      # Um grande, um pequeno
            [SIZE_MEDIUM, SIZE_MEDIUM],    # Dois médios
            [SIZE_LARGE, SIZE_MEDIUM],     # Grande + médio
        ]
        return random.choice(options)

    elif num_chars == 3:
        options = [
            [SIZE_LARGE, SIZE_SMALL, SIZE_SMALL],     # 1 grande + 2 pequenos
            [SIZE_MEDIUM, SIZE_MEDIUM, SIZE_MEDIUM],  # 3 médios
            [SIZE_MEDIUM, SIZE_MEDIUM, SIZE_SMALL],   # 2 médios + 1 pequeno
            [SIZE_LARGE, SIZE_MEDIUM, SIZE_SMALL],    # Variado
        ]
        sizes = random.choice(options)
        random.shuffle(sizes)
        return sizes

    elif num_chars == 4:
        options = [
            [SIZE_MEDIUM, SIZE_SMALL, SIZE_SMALL, SIZE_SMALL],  # 1 médio + 3 pequenos
            [SIZE_MEDIUM, SIZE_MEDIUM, SIZE_SMALL, SIZE_SMALL], # 2 médios + 2 pequenos
            [SIZE_SMALL, SIZE_SMALL, SIZE_SMALL, SIZE_SMALL],   # 4 pequenos
        ]
        sizes = random.choice(options)
        random.shuffle(sizes)
        return sizes

    else:  # 5+
        # Maioria pequenos, talvez 1 médio
        sizes = [SIZE_SMALL] * num_chars
        if random.random() < 0.5:
            sizes[0] = SIZE_MEDIUM
        random.shuffle(sizes)
        return sizes


# ============================================================================
# MULTIPROCESSING - FUNÇÕES DE WORKER
# ============================================================================


def init_worker(fonts, min_c, max_c):
    """Inicializa worker com as fontes carregadas."""
    global FONTS_CACHE, MIN_CHARS_WORKER, MAX_CHARS_WORKER
    FONTS_CACHE = fonts
    MIN_CHARS_WORKER = min_c
    MAX_CHARS_WORKER = max_c


def generate_and_save_image(args):
    """
    Gera e salva uma única imagem com múltiplos caracteres.
    Retorna (filename, char_counts) para o JSON.
    """
    output_path, index = args
    global FONTS_CACHE, MIN_CHARS_WORKER, MAX_CHARS_WORKER

    img, char_counts = generate_multi_char_image(
        FONTS_CACHE, MIN_CHARS_WORKER, MAX_CHARS_WORKER
    )

    filename = f"img_{index:06d}.png"
    img_pil = Image.fromarray(img)
    img_pil.save(output_path / filename)

    return (filename, char_counts)


# ============================================================================
# GERAÇÃO DO DATASET
# ============================================================================


def generate_dataset(output_dir, num_samples, min_chars=MIN_CHARS,
                     max_chars=MAX_CHARS, num_workers=None, generate_charts=True):
    """Gera dataset completo usando multiprocessing."""

    output_path = Path(output_dir)

    # Estrutura de diretórios
    train_path = output_path / "train"
    val_path = output_path / "val"
    train_images = train_path / "images"
    val_images = val_path / "images"

    train_images.mkdir(parents=True, exist_ok=True)
    val_images.mkdir(parents=True, exist_ok=True)

    fonts = find_system_fonts()
    print(f"Fontes disponíveis: {len(fonts)}")

    # Define número de workers (75% dos cores)
    max_cores = cpu_count()
    if num_workers is None:
        num_workers = max(1, int(max_cores * 0.75))
    num_workers = min(num_workers, max_cores)
    print(f"Workers: {num_workers}/{max_cores} cores")

    # Split treino/validação (85%/15%)
    num_train = int(num_samples * 0.85)
    num_val = num_samples - num_train
    total_images = num_samples

    print(f"\n{'='*60}")
    print("GERAÇÃO DE DATASET v4.0 (Múltiplos Caracteres)")
    print(f"{'='*60}")
    print(f"Pipeline: Canvas {CANVAS_SIZE}x{CANVAS_SIZE} → {IMG_SIZE}x{IMG_SIZE}")
    print(f"Caracteres por imagem: {min_chars} a {max_chars}")
    print(f"Total de imagens: {num_samples}")
    print(f"  - Treino: {num_train}")
    print(f"  - Validação: {num_val}")
    print(f"Paralelismo: {num_workers} workers")
    print(f"{'='*60}\n")

    start_time = time.time()

    # Dicionários para labels
    train_labels = {}
    val_labels = {}

    # Cria pool de workers
    with Pool(processes=num_workers, initializer=init_worker,
              initargs=(fonts, min_chars, max_chars)) as pool:

        # === TREINO ===
        print("Gerando imagens de TREINO...")
        train_args = [(train_images, i) for i in range(num_train)]

        for i, (filename, char_counts) in enumerate(
            pool.imap_unordered(generate_and_save_image, train_args, chunksize=50)
        ):
            train_labels[filename] = char_counts

            # Progresso
            if (i + 1) % 100 == 0 or i == num_train - 1:
                elapsed = time.time() - start_time
                speed = (i + 1) / elapsed if elapsed > 0 else 0
                pct = (i + 1) / num_train * 100
                eta = (num_train - i - 1) / speed if speed > 0 else 0

                bar_width = 30
                filled = int(bar_width * pct / 100)
                bar = "█" * filled + "░" * (bar_width - filled)

                sys.stdout.write(
                    f"\r  Treino: [{bar}] {pct:5.1f}% | "
                    f"{i+1:,}/{num_train:,} | "
                    f"{speed:.0f} img/s | "
                    f"ETA: {eta:.0f}s   "
                )
                sys.stdout.flush()

        print("\n")

        # === VALIDAÇÃO ===
        print("Gerando imagens de VALIDAÇÃO...")
        val_args = [(val_images, i) for i in range(num_val)]

        for i, (filename, char_counts) in enumerate(
            pool.imap_unordered(generate_and_save_image, val_args, chunksize=50)
        ):
            val_labels[filename] = char_counts

            # Progresso
            if (i + 1) % 100 == 0 or i == num_val - 1:
                elapsed = time.time() - start_time
                pct = (i + 1) / num_val * 100

                bar_width = 30
                filled = int(bar_width * pct / 100)
                bar = "█" * filled + "░" * (bar_width - filled)

                sys.stdout.write(
                    f"\r  Valid.: [{bar}] {pct:5.1f}% | "
                    f"{i+1:,}/{num_val:,}   "
                )
                sys.stdout.flush()

        print("\n")

    # Salva labels JSON
    print("Salvando labels...")
    with open(train_path / "labels.json", "w") as f:
        json.dump(train_labels, f, indent=2, sort_keys=True)

    with open(val_path / "labels.json", "w") as f:
        json.dump(val_labels, f, indent=2, sort_keys=True)

    # Estatísticas finais
    total_time = time.time() - start_time
    avg_speed = total_images / total_time if total_time > 0 else 0

    # Estatísticas dos labels
    all_counts = []
    for counts in list(train_labels.values()) + list(val_labels.values()):
        all_counts.append(sum(counts.values()))

    # Formata tempo
    if total_time < 60:
        time_str = f"{total_time:.0f}s"
    elif total_time < 3600:
        time_str = f"{int(total_time//60)}m {int(total_time%60)}s"
    else:
        time_str = f"{int(total_time//3600)}h {int((total_time%3600)//60)}m"

    print(f"\n{'─'*60}")
    print("ESTATÍSTICAS FINAIS")
    print(f"{'─'*60}")
    print(f"  Total de imagens: {total_images:,}")
    print(f"  Tempo total:      {time_str}")
    print(f"  Velocidade média: {avg_speed:.1f} imagens/segundo")
    print(f"  Chars/imagem:     min={min(all_counts)}, max={max(all_counts)}, "
          f"média={np.mean(all_counts):.1f}")
    print(f"{'─'*60}")

    # Salva metadados
    metadata = {
        "version": "4.0",
        "type": "multi_char_counting",
        "canvas_size": CANVAS_SIZE,
        "output_size": IMG_SIZE,
        "min_chars": min_chars,
        "max_chars": max_chars,
        "num_train": num_train,
        "num_val": num_val,
        "classes": ALL_CHARS,
        "num_classes": len(ALL_CHARS),
    }
    with open(output_path / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    # Gera gráficos estatísticos para documentação
    if generate_charts:
        generate_statistics_charts(output_path, train_labels, val_labels, metadata)

    print(f"\n{'='*60}")
    print("DATASET GERADO COM SUCESSO!")
    print(f"{'='*60}")
    print(f"Local: {output_path}")
    print(f"\nEstrutura:")
    print(f"  {output_path}/")
    print(f"  ├── train/")
    print(f"  │   ├── images/  ({num_train} imagens)")
    print(f"  │   └── labels.json")
    print(f"  ├── val/")
    print(f"  │   ├── images/  ({num_val} imagens)")
    print(f"  │   └── labels.json")
    print(f"  ├── metadata.json")
    if generate_charts:
        print(f"  └── charts/  (5 gráficos PNG)")
    else:
        print(f"  └── (gráficos não gerados)")


def preview_samples(min_chars=MIN_CHARS, max_chars=MAX_CHARS, num_samples=5):
    """Mostra preview das amostras geradas."""

    fonts = find_system_fonts()

    print(f"\n{'='*60}")
    print(f"PREVIEW - {min_chars} a {max_chars} caracteres por imagem")
    print(f"Pipeline: {CANVAS_SIZE}x{CANVAS_SIZE} → {IMG_SIZE}x{IMG_SIZE}")
    print(f"{'='*60}\n")

    for sample_idx in range(num_samples):
        img, char_counts = generate_multi_char_image(fonts, min_chars, max_chars)

        # Formata label
        label_parts = [f"{char}:{count}" for char, count in sorted(char_counts.items())]
        label = ", ".join(label_parts)
        total = sum(char_counts.values())

        print(f"Amostra {sample_idx + 1}: {total} caractere(s) - {{{label}}}")
        print("-" * 40)

        # ASCII art
        for y in range(0, IMG_SIZE, 4):
            line = ""
            for x in range(0, IMG_SIZE, 2):
                pixel = img[y, x]
                if pixel < 64:
                    line += "█"
                elif pixel < 128:
                    line += "▓"
                elif pixel < 192:
                    line += "░"
                else:
                    line += " "
            print(line)
        print()


# ============================================================================
# GERAÇÃO DE GRÁFICOS PARA DOCUMENTAÇÃO
# ============================================================================


def generate_statistics_charts(output_dir, train_labels, val_labels, metadata):
    """
    Gera gráficos estatísticos do dataset para documentação.

    Gera:
    - Histograma de caracteres por imagem
    - Frequência de cada caractere (A-Z, 0-9)
    - Grid de amostras visuais
    """
    if not MATPLOTLIB_AVAILABLE:
        print("AVISO: matplotlib não disponível. Pulando geração de gráficos.")
        print("       Instale com: pip install matplotlib")
        return

    output_path = Path(output_dir)
    charts_path = output_path / "charts"
    charts_path.mkdir(parents=True, exist_ok=True)

    print("\nGerando gráficos estatísticos...")

    # Combina todos os labels
    all_labels = {**train_labels, **val_labels}

    # Configuração visual dos gráficos
    plt.rcParams['figure.facecolor'] = 'white'
    plt.rcParams['axes.facecolor'] = 'white'
    plt.rcParams['font.size'] = 10

    # =========================================================================
    # GRÁFICO 1: Distribuição de caracteres por imagem
    # =========================================================================
    print("  - Histograma de caracteres por imagem...")

    chars_per_image = [sum(counts.values()) for counts in all_labels.values()]

    fig, ax = plt.subplots(figsize=(10, 6))

    # Histograma
    bins = range(min(chars_per_image), max(chars_per_image) + 2)
    counts_hist, _, patches = ax.hist(chars_per_image, bins=bins, edgecolor='black',
                                       color='#3498db', alpha=0.8, align='left')

    # Adiciona valores nas barras
    for i, (count, patch) in enumerate(zip(counts_hist, patches)):
        if count > 0:
            ax.text(patch.get_x() + patch.get_width()/2, count + len(all_labels)*0.01,
                   f'{int(count):,}', ha='center', va='bottom', fontsize=9)

    ax.set_xlabel('Número de Caracteres por Imagem', fontsize=12)
    ax.set_ylabel('Quantidade de Imagens', fontsize=12)
    ax.set_title('Distribuição de Caracteres por Imagem', fontsize=14, fontweight='bold')
    ax.set_xticks(range(min(chars_per_image), max(chars_per_image) + 1))
    ax.grid(axis='y', alpha=0.3)

    # Adiciona estatísticas
    stats_text = f'Total: {len(all_labels):,} imagens\n'
    stats_text += f'Média: {np.mean(chars_per_image):.2f} chars/img\n'
    stats_text += f'Min: {min(chars_per_image)}, Max: {max(chars_per_image)}'
    ax.text(0.98, 0.98, stats_text, transform=ax.transAxes, fontsize=10,
            verticalalignment='top', horizontalalignment='right',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()
    plt.savefig(charts_path / 'distribuicao_chars_por_imagem.png', dpi=150)
    plt.close()

    # =========================================================================
    # GRÁFICO 2: Frequência de cada caractere
    # =========================================================================
    print("  - Frequência de cada caractere...")

    # Conta ocorrências de cada caractere
    char_frequency = Counter()
    for counts in all_labels.values():
        for char, count in counts.items():
            char_frequency[char] += count

    # Separa dígitos e letras para melhor visualização
    digits = "0123456789"
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    # Dígitos
    digit_counts = [char_frequency.get(d, 0) for d in digits]
    bars1 = ax1.bar(list(digits), digit_counts, color='#2ecc71', edgecolor='black', alpha=0.8)
    ax1.set_xlabel('Dígito', fontsize=12)
    ax1.set_ylabel('Frequência Total', fontsize=12)
    ax1.set_title('Frequência de Dígitos (0-9)', fontsize=14, fontweight='bold')
    ax1.grid(axis='y', alpha=0.3)

    # Valores nas barras
    for bar, count in zip(bars1, digit_counts):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(digit_counts)*0.01,
                f'{count:,}', ha='center', va='bottom', fontsize=8)

    # Letras
    letter_counts = [char_frequency.get(l, 0) for l in letters]
    bars2 = ax2.bar(list(letters), letter_counts, color='#e74c3c', edgecolor='black', alpha=0.8)
    ax2.set_xlabel('Letra', fontsize=12)
    ax2.set_ylabel('Frequência Total', fontsize=12)
    ax2.set_title('Frequência de Letras (A-Z)', fontsize=14, fontweight='bold')
    ax2.grid(axis='y', alpha=0.3)
    plt.xticks(rotation=0, fontsize=8)

    # Valores nas barras (apenas algumas para não poluir)
    for i, (bar, count) in enumerate(zip(bars2, letter_counts)):
        if i % 3 == 0:  # Mostra a cada 3 barras
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(letter_counts)*0.01,
                    f'{count:,}', ha='center', va='bottom', fontsize=7)

    plt.tight_layout()
    plt.savefig(charts_path / 'frequencia_caracteres.png', dpi=150)
    plt.close()

    # =========================================================================
    # GRÁFICO 3: Grid de amostras visuais
    # =========================================================================
    print("  - Grid de amostras visuais...")

    # Seleciona 20 amostras aleatórias
    sample_files = random.sample(list(train_labels.keys()), min(20, len(train_labels)))

    fig, axes = plt.subplots(4, 5, figsize=(15, 12))
    axes = axes.flatten()

    for idx, filename in enumerate(sample_files):
        # Carrega imagem
        img_path = output_path / "train" / "images" / filename
        if img_path.exists():
            img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        else:
            continue

        # Formata label
        counts = train_labels[filename]
        label_parts = [f"{char}:{c}" for char, c in sorted(counts.items())]
        label = ", ".join(label_parts)
        total = sum(counts.values())

        ax = axes[idx]
        ax.imshow(img, cmap='gray', vmin=0, vmax=255)
        ax.set_title(f'{total} char(s)\n{{{label}}}', fontsize=8)
        ax.axis('off')

    # Remove eixos vazios
    for idx in range(len(sample_files), len(axes)):
        axes[idx].axis('off')

    plt.suptitle('Amostras do Dataset (train)', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(charts_path / 'amostras_visuais.png', dpi=150)
    plt.close()

    # =========================================================================
    # GRÁFICO 4: Distribuição conjunta (heatmap de co-ocorrência)
    # =========================================================================
    print("  - Heatmap de co-ocorrência...")

    # Calcula co-ocorrência de caracteres
    all_chars = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    n_chars = len(all_chars)
    cooccurrence = np.zeros((n_chars, n_chars), dtype=int)

    for counts in all_labels.values():
        chars_in_img = list(counts.keys())
        for i, c1 in enumerate(chars_in_img):
            idx1 = all_chars.index(c1)
            for c2 in chars_in_img[i:]:
                idx2 = all_chars.index(c2)
                cooccurrence[idx1, idx2] += 1
                if idx1 != idx2:
                    cooccurrence[idx2, idx1] += 1

    fig, ax = plt.subplots(figsize=(14, 12))
    im = ax.imshow(cooccurrence, cmap='YlOrRd', aspect='auto')

    # Configura eixos
    ax.set_xticks(range(n_chars))
    ax.set_yticks(range(n_chars))
    ax.set_xticklabels(list(all_chars), fontsize=7)
    ax.set_yticklabels(list(all_chars), fontsize=7)

    ax.set_xlabel('Caractere', fontsize=12)
    ax.set_ylabel('Caractere', fontsize=12)
    ax.set_title('Matriz de Co-ocorrência de Caracteres', fontsize=14, fontweight='bold')

    # Colorbar
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Frequência de Co-ocorrência', fontsize=10)

    plt.tight_layout()
    plt.savefig(charts_path / 'coocorrencia_caracteres.png', dpi=150)
    plt.close()

    # =========================================================================
    # GRÁFICO 5: Resumo estatístico
    # =========================================================================
    print("  - Resumo estatístico...")

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.axis('off')

    # Calcula estatísticas
    total_images = len(all_labels)
    total_chars = sum(sum(c.values()) for c in all_labels.values())
    avg_chars = total_chars / total_images
    unique_chars = len(char_frequency)

    # Texto formatado
    summary_text = f"""
    RESUMO DO DATASET v4.0
    {'='*50}

    CONFIGURAÇÃO:
    • Canvas original: {metadata['canvas_size']}x{metadata['canvas_size']} pixels
    • Saída final: {metadata['output_size']}x{metadata['output_size']} pixels
    • Caracteres por imagem: {metadata['min_chars']} a {metadata['max_chars']}

    VOLUME:
    • Total de imagens: {total_images:,}
      - Treino: {metadata['num_train']:,} (85%)
      - Validação: {metadata['num_val']:,} (15%)
    • Total de caracteres: {total_chars:,}
    • Média por imagem: {avg_chars:.2f}

    CLASSES:
    • Número de classes: {unique_chars}
    • Dígitos: 0-9 (10 classes)
    • Letras: A-Z (26 classes)

    DISTRIBUIÇÃO:
    • Mín. chars/imagem: {min(chars_per_image)}
    • Máx. chars/imagem: {max(chars_per_image)}
    • Desvio padrão: {np.std(chars_per_image):.2f}

    CARACTERE MAIS FREQUENTE: {char_frequency.most_common(1)[0][0]} ({char_frequency.most_common(1)[0][1]:,} ocorrências)
    CARACTERE MENOS FREQUENTE: {char_frequency.most_common()[-1][0]} ({char_frequency.most_common()[-1][1]:,} ocorrências)
    """

    ax.text(0.05, 0.95, summary_text, transform=ax.transAxes, fontsize=11,
            verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='#f0f0f0', alpha=0.8))

    plt.tight_layout()
    plt.savefig(charts_path / 'resumo_estatistico.png', dpi=150)
    plt.close()

    print(f"\n  Gráficos salvos em: {charts_path}/")
    print(f"    - distribuicao_chars_por_imagem.png")
    print(f"    - frequencia_caracteres.png")
    print(f"    - amostras_visuais.png")
    print(f"    - coocorrencia_caracteres.png")
    print(f"    - resumo_estatistico.png")


# ============================================================================
# MAIN
# ============================================================================


def main():
    parser = argparse.ArgumentParser(
        description="Gera dataset v4.0 - Múltiplos caracteres por imagem",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f"""
Pipeline: Canvas {CANVAS_SIZE}x{CANVAS_SIZE} → Resize → {IMG_SIZE}x{IMG_SIZE}

Exemplos:
  python generate_dataset.py -o ./dataset -n 10000
  python generate_dataset.py -o ./dataset -n 5000 --min-chars 2 --max-chars 4
  python generate_dataset.py --preview

Saída:
  dataset/
  ├── train/
  │   ├── images/     # Imagens PNG 64x64
  │   └── labels.json # {{"img_000001.png": {{"A": 2, "W": 1}}, ...}}
  └── val/
      ├── images/
      └── labels.json
        """,
    )

    parser.add_argument("--output", "-o", default="./dataset", help="Diretório de saída")
    parser.add_argument("--samples", "-n", type=int, default=5000, help="Número total de imagens")
    parser.add_argument("--min-chars", type=int, default=MIN_CHARS, help=f"Mínimo de caracteres por imagem (default: {MIN_CHARS})")
    parser.add_argument("--max-chars", type=int, default=MAX_CHARS, help=f"Máximo de caracteres por imagem (default: {MAX_CHARS})")
    parser.add_argument("--workers", "-w", type=int, default=None, help="Número de workers (default: 75%% dos cores)")
    parser.add_argument("--preview", "-p", action="store_true", help="Preview das amostras")
    parser.add_argument("--no-charts", action="store_true", help="Não gerar gráficos estatísticos")

    args = parser.parse_args()

    if args.preview:
        preview_samples(args.min_chars, args.max_chars)
    else:
        generate_dataset(
            args.output,
            args.samples,
            args.min_chars,
            args.max_chars,
            num_workers=args.workers,
            generate_charts=not args.no_charts
        )


if __name__ == "__main__":
    main()
