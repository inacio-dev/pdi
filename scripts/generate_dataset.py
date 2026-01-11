#!/usr/bin/env python3
"""
============================================================================
GERADOR DE DATASET v3.0 - Pipeline Idêntico ao Sistema Real
============================================================================

Este script gera imagens simulando EXATAMENTE o pipeline real:

1. Desenho no Canvas (680x680) - simula usuário desenhando
2. Resize para 64x64 - idêntico ao JavaScript do browser
3. Conversão Grayscale - mesma fórmula do JS

Isso garante que o modelo treine com dados IDÊNTICOS aos que receberá
em produção, eliminando domain shift.

PIPELINE:
---------
[Fonte + Distorções] → Canvas 680x680 → Resize 64x64 → Grayscale → PNG

Uso:
    python generate_dataset.py -o ./dataset -n 5000
    python generate_dataset.py -o ./dataset -n 5000 --digits-only
    python generate_dataset.py --preview
"""

import argparse
import os
import random
import sys
import time
from pathlib import Path
from multiprocessing import Pool, cpu_count
from functools import partial

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter, map_coordinates

# ============================================================================
# CONFIGURAÇÕES - IDÊNTICAS AO SISTEMA REAL
# ============================================================================

CANVAS_SIZE = 680  # Tamanho do canvas web (igual ao HTML)
IMG_SIZE = 64      # Tamanho final após resize (igual ao que ESP32 recebe)
STROKE_WIDTH = 25  # Largura do traço no canvas (igual ao JS: lineWidth = 25)


# ============================================================================
# CLASSE DE PROGRESSO
# ============================================================================


class ProgressTracker:
    """Gerencia exibição de progresso detalhado durante a geração."""

    def __init__(self, total_images, num_classes, samples_per_class, num_train, num_val):
        self.total_images = total_images
        self.num_classes = num_classes
        self.samples_per_class = samples_per_class
        self.num_train = num_train
        self.num_val = num_val
        self.generated = 0
        self.start_time = time.time()
        self.class_start_time = None
        self.current_class = None
        self.current_class_idx = 0

    def format_time(self, seconds):
        if seconds < 60:
            return f"{seconds:.0f}s"
        elif seconds < 3600:
            m, s = divmod(seconds, 60)
            return f"{int(m)}m {int(s)}s"
        else:
            h, rem = divmod(seconds, 3600)
            m, s = divmod(rem, 60)
            return f"{int(h)}h {int(m)}m {int(s)}s"

    def get_progress_bar(self, current, total, width=30):
        filled = int(width * current / total)
        bar = "█" * filled + "░" * (width - filled)
        return f"[{bar}]"

    def start_class(self, char, class_idx):
        self.current_class = char
        self.current_class_idx = class_idx
        self.class_start_time = time.time()

    def update(self, phase, sample_num, total_samples):
        self.generated += 1
        elapsed = time.time() - self.start_time
        speed = self.generated / elapsed if elapsed > 0 else 0
        overall_pct = (self.generated / self.total_images) * 100

        if phase == "train":
            class_progress = sample_num
            class_total = self.samples_per_class
            phase_str = f"Treino {sample_num:>5}/{self.num_train}"
        else:
            class_progress = self.num_train + sample_num
            class_total = self.samples_per_class
            phase_str = f"Valid. {sample_num:>5}/{self.num_val}"

        class_pct = (class_progress / class_total) * 100
        remaining = self.total_images - self.generated
        eta = remaining / speed if speed > 0 else 0
        overall_bar = self.get_progress_bar(self.generated, self.total_images, 25)
        class_bar = self.get_progress_bar(class_progress, class_total, 20)

        status = (
            f"\r"
            f"Total: {overall_pct:5.1f}% {overall_bar} "
            f"| Classe '{self.current_class}' ({self.current_class_idx + 1}/{self.num_classes}): "
            f"{class_pct:5.1f}% {class_bar} "
            f"| {phase_str} "
            f"| {speed:.0f} img/s "
            f"| ETA: {self.format_time(eta)}"
        )
        sys.stdout.write(status)
        sys.stdout.flush()

    def finish_class(self):
        class_time = time.time() - self.class_start_time
        print()
        print(
            f"  ✓ Classe '{self.current_class}' completa: "
            f"{self.samples_per_class} amostras em {self.format_time(class_time)}"
        )

    def finish(self):
        total_time = time.time() - self.start_time
        avg_speed = self.generated / total_time if total_time > 0 else 0
        print(f"\n{'─'*60}")
        print("ESTATÍSTICAS FINAIS")
        print(f"{'─'*60}")
        print(f"  Total de imagens: {self.generated:,}")
        print(f"  Tempo total:      {self.format_time(total_time)}")
        print(f"  Velocidade média: {avg_speed:.1f} imagens/segundo")
        print(f"{'─'*60}")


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
        "/home/inacio-not/Documentos/pdi/fonts/",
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
# DISTORÇÕES (aplicadas no canvas 680x680)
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


def apply_stroke_thickness_variation(img_array):
    """Varia a espessura do traço (simula pressão da caneta)."""
    choice = random.random()

    if choice < 0.3:
        # Traço mais fino
        kernel = np.ones((2, 2), np.uint8)
        return cv2.erode(img_array, kernel, iterations=1)
    elif choice < 0.6:
        # Traço mais grosso
        kernel = np.ones((2, 2), np.uint8)
        return cv2.dilate(img_array, kernel, iterations=1)
    elif choice < 0.75:
        # Traço bem mais grosso
        kernel = np.ones((3, 3), np.uint8)
        return cv2.dilate(img_array, kernel, iterations=1)
    else:
        return img_array


# ============================================================================
# SIMULAÇÃO DO CANVAS WEB (680x680)
# ============================================================================


def draw_character_on_canvas(char, fonts):
    """
    Desenha um caractere no canvas 680x680, simulando o desenho do usuário.

    Retorna imagem grayscale 680x680 com:
    - Fundo branco (255)
    - Traço preto (0)
    """

    # Cria canvas branco (igual ao JS: ctx.fillStyle = 'white')
    canvas = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), color=255)
    draw = ImageDraw.Draw(canvas)

    # Seleciona fonte e tamanho
    font_path = random.choice(fonts)
    # Tamanho grande para simular desenho à mão (proporcional ao canvas)
    font_size = random.randint(280, 450)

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

    # Offset aleatório (simula usuário não centralizando perfeitamente)
    offset_x = random.randint(-80, 80)
    offset_y = random.randint(-80, 80)

    x = (CANVAS_SIZE - text_width) // 2 + offset_x
    y = (CANVAS_SIZE - text_height) // 2 + offset_y

    # Cor do traço (preto ou quase preto, como caneta)
    stroke_color = random.randint(0, 30)

    # Desenha o caractere
    draw.text((x, y), char, fill=stroke_color, font=font)

    return np.array(canvas)


def apply_canvas_distortions(img_array):
    """
    Aplica distorções MODERADAS que simulam variações naturais do desenho à mão.
    Todas aplicadas no tamanho 680x680 (antes do resize).

    IMPORTANTE: Distorções devem ser sutis para manter caracteres reconhecíveis!
    """

    # 1. Rotação (simula inclinação natural da escrita) - MODERADA
    rotation_angle = random.uniform(-12, 12)  # Reduzido de ±25°
    h, w = img_array.shape
    center = (w // 2, h // 2)
    rotation_matrix = cv2.getRotationMatrix2D(center, rotation_angle, 1.0)
    img_array = cv2.warpAffine(img_array, rotation_matrix, (w, h), borderValue=255)

    # 2. Escala (simula caracteres maiores/menores) - MODERADA
    if random.random() < 0.6:
        scale = random.uniform(0.85, 1.15)  # Reduzido de 0.6-1.3x
        new_size = int(CANVAS_SIZE * scale)
        img_array = cv2.resize(img_array, (new_size, new_size), interpolation=cv2.INTER_LINEAR)

        # Recorta ou preenche para voltar a 680x680
        if new_size > CANVAS_SIZE:
            start = (new_size - CANVAS_SIZE) // 2
            img_array = img_array[start:start + CANVAS_SIZE, start:start + CANVAS_SIZE]
        else:
            pad = (CANVAS_SIZE - new_size) // 2
            img_array = cv2.copyMakeBorder(
                img_array, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255
            )
            img_array = img_array[:CANVAS_SIZE, :CANVAS_SIZE]

    # 3. Translação adicional - MODERADA
    if random.random() < 0.4:
        shift_x = random.randint(-30, 30)  # Reduzido de ±50
        shift_y = random.randint(-30, 30)
        translation_matrix = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
        img_array = cv2.warpAffine(
            img_array, translation_matrix, (CANVAS_SIZE, CANVAS_SIZE), borderValue=255
        )

    # 4. Distorção elástica (simula tremor da mão) - SUTIL
    if random.random() < 0.4:
        alpha = random.uniform(8, 15)  # Reduzido de 10-25
        sigma = random.uniform(4, 6)   # Ajustado
        img_array = elastic_distortion(img_array, alpha=alpha, sigma=sigma)

    # 5. Distorção perspectiva (simula ângulo de visão) - SUTIL
    if random.random() < 0.3:
        rows, cols = img_array.shape
        src_points = np.float32([
            [0, 0], [cols - 1, 0], [0, rows - 1], [cols - 1, rows - 1]
        ])
        perturbation = random.randint(5, 20)  # Reduzido de 10-40
        dst_points = src_points + np.random.uniform(
            -perturbation, perturbation, src_points.shape
        ).astype(np.float32)

        perspective_matrix = cv2.getPerspectiveTransform(src_points, dst_points)
        img_array = cv2.warpPerspective(
            img_array, perspective_matrix, (cols, rows), borderValue=255
        )

    # 6. Variação de espessura do traço - 50%
    if random.random() < 0.5:
        img_array = apply_stroke_thickness_variation(img_array)

    # 7. Leve blur (simula traço de caneta/dedo) - 40%
    if random.random() < 0.4:
        blur_kernel = random.choice([3, 5])
        img_array = cv2.GaussianBlur(img_array, (blur_kernel, blur_kernel), 0)

    return img_array


# ============================================================================
# SIMULAÇÃO DO PIPELINE JAVASCRIPT (resize 680 → 64)
# ============================================================================


def simulate_javascript_resize(img_680):
    """
    Simula EXATAMENTE o que o JavaScript faz:

    const tempCanvas = document.createElement('canvas');
    tempCanvas.width = 64;
    tempCanvas.height = 64;
    tempCtx.drawImage(canvas, 0, 0, 64, 64);

    O drawImage do browser usa interpolação bilinear, similar ao cv2.INTER_LINEAR
    """

    # Resize 680x680 → 64x64 (mesmo que JavaScript)
    img_64 = cv2.resize(img_680, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)

    return img_64


def simulate_javascript_grayscale(img):
    """
    A imagem já está em grayscale (canvas mode "L").
    No JS, faz: grayscale[i] = Math.round(0.299 * r + 0.587 * g + 0.114 * b);
    Como já é grayscale, R=G=B=valor, então não precisa converter.
    """
    return img


# ============================================================================
# PIPELINE COMPLETO DE GERAÇÃO
# ============================================================================


def generate_character_image(char, fonts):
    """
    Gera uma imagem de caractere seguindo o pipeline REAL:

    1. Desenha no Canvas 680x680 (simula usuário)
    2. Aplica distorções naturais de escrita
    3. Resize para 64x64 (simula JavaScript)
    4. Retorna imagem pronta para treino
    """

    # ETAPA 1: Desenha no canvas 680x680
    canvas_img = draw_character_on_canvas(char, fonts)

    # ETAPA 2: Aplica distorções (ainda em 680x680)
    canvas_img = apply_canvas_distortions(canvas_img)

    # ETAPA 3: Resize para 64x64 (simula JavaScript)
    final_img = simulate_javascript_resize(canvas_img)

    # ETAPA 4: Normaliza para garantir range correto
    final_img = cv2.normalize(final_img, None, 0, 255, cv2.NORM_MINMAX)

    return final_img.astype(np.uint8)


# ============================================================================
# MULTIPROCESSING - FUNÇÕES DE WORKER
# ============================================================================


def init_worker(fonts):
    """Inicializa worker com as fontes carregadas."""
    global FONTS_CACHE
    FONTS_CACHE = fonts


def generate_and_save_image(args):
    """
    Gera e salva uma única imagem.
    Função wrapper para multiprocessing.
    """
    char, output_path, index = args
    global FONTS_CACHE

    img = generate_character_image(char, FONTS_CACHE)
    img_pil = Image.fromarray(img)
    img_pil.save(output_path / f"{char}_{index:05d}.png")
    return 1  # Retorna 1 para contagem


# ============================================================================
# GERAÇÃO DO DATASET (COM MULTIPROCESSING)
# ============================================================================


def generate_dataset(output_dir, samples_per_class, chars=ALL_CHARS, num_workers=None):
    """Gera dataset completo usando multiprocessing."""

    output_path = Path(output_dir)
    train_path = output_path / "train"
    val_path = output_path / "val"

    fonts = find_system_fonts()
    print(f"Fontes disponíveis: {len(fonts)}")

    # Define número de workers (75% dos cores para não travar o sistema)
    max_cores = cpu_count()
    if num_workers is None:
        num_workers = max(1, int(max_cores * 0.75))
    num_workers = min(num_workers, max_cores)  # Nunca mais que o disponível
    print(f"Workers: {num_workers}/{max_cores} cores (75% para não travar)")

    num_train = int(samples_per_class * 0.85)
    num_val = samples_per_class - num_train

    print(f"\n{'='*60}")
    print("GERAÇÃO DE DATASET v3.0 (Pipeline Real + Multiprocessing)")
    print(f"{'='*60}")
    print(f"Pipeline: Canvas {CANVAS_SIZE}x{CANVAS_SIZE} → Resize → {IMG_SIZE}x{IMG_SIZE}")
    print(f"Classes: {len(chars)}")
    print(f"Amostras por classe: {samples_per_class}")
    print(f"  - Treino: {num_train}")
    print(f"  - Validação: {num_val}")
    print(f"Total de imagens: {len(chars) * samples_per_class}")
    print(f"Paralelismo: {num_workers} workers")
    print(f"{'='*60}\n")

    total_images = len(chars) * samples_per_class
    start_time = time.time()

    print("Iniciando geração paralela...\n")

    # Cria pool de workers
    with Pool(processes=num_workers, initializer=init_worker, initargs=(fonts,)) as pool:

        generated = 0

        for char_idx, char in enumerate(chars):
            char_start = time.time()

            # Cria diretórios
            (train_path / char).mkdir(parents=True, exist_ok=True)
            (val_path / char).mkdir(parents=True, exist_ok=True)

            # Prepara argumentos para treino
            train_args = [(char, train_path / char, i) for i in range(num_train)]
            val_args = [(char, val_path / char, i) for i in range(num_val)]
            all_args = train_args + val_args

            # Gera imagens em paralelo com barra de progresso
            results = []
            for i, result in enumerate(pool.imap_unordered(generate_and_save_image, all_args, chunksize=50)):
                results.append(result)
                generated += 1

                # Atualiza progresso
                elapsed = time.time() - start_time
                speed = generated / elapsed if elapsed > 0 else 0
                overall_pct = (generated / total_images) * 100
                eta = (total_images - generated) / speed if speed > 0 else 0

                # Formata ETA
                if eta < 60:
                    eta_str = f"{eta:.0f}s"
                elif eta < 3600:
                    eta_str = f"{int(eta//60)}m {int(eta%60)}s"
                else:
                    eta_str = f"{int(eta//3600)}h {int((eta%3600)//60)}m"

                # Barra de progresso
                bar_width = 30
                filled = int(bar_width * overall_pct / 100)
                bar = "█" * filled + "░" * (bar_width - filled)

                sys.stdout.write(
                    f"\r[{bar}] {overall_pct:5.1f}% | "
                    f"Classe '{char}' ({char_idx + 1}/{len(chars)}) | "
                    f"{generated:,}/{total_images:,} | "
                    f"{speed:.0f} img/s | "
                    f"ETA: {eta_str}   "
                )
                sys.stdout.flush()

            char_time = time.time() - char_start
            print(f"\n  ✓ Classe '{char}': {samples_per_class} amostras em {char_time:.1f}s")

    # Estatísticas finais
    total_time = time.time() - start_time
    avg_speed = total_images / total_time if total_time > 0 else 0

    # Formata tempo total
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
    print(f"  Workers usados:   {num_workers}")
    print(f"{'─'*60}")

    # Salva metadados
    with open(output_path / "classes.txt", "w") as f:
        f.write("# Dataset v3.0 - Pipeline Real + Multiprocessing\n")
        f.write(f"# Canvas: {CANVAS_SIZE}x{CANVAS_SIZE}\n")
        f.write(f"# Output: {IMG_SIZE}x{IMG_SIZE}\n")
        f.write(f"# Workers: {num_workers}\n")
        f.write("# Mapeamento: índice,caractere\n")
        for i, char in enumerate(chars):
            f.write(f"{i},{char}\n")

    print(f"\n{'='*60}")
    print("DATASET GERADO COM SUCESSO!")
    print(f"{'='*60}")
    print(f"Local: {output_path}")


def preview_samples(chars=ALL_CHARS, num_samples=3):
    """Mostra preview das amostras."""

    fonts = find_system_fonts()

    print(f"\n{'='*60}")
    print(f"PREVIEW - Pipeline: {CANVAS_SIZE}x{CANVAS_SIZE} → {IMG_SIZE}x{IMG_SIZE}")
    print(f"{'='*60}\n")

    sample_chars = chars[:5] if len(chars) > 5 else chars

    for char in sample_chars:
        print(f"Caractere: '{char}'")
        print("-" * 40)

        for _ in range(num_samples):
            img = generate_character_image(char, fonts)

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
        print()


# ============================================================================
# MAIN
# ============================================================================


def main():
    parser = argparse.ArgumentParser(
        description="Gera dataset v3.0 - Pipeline idêntico ao sistema real",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f"""
Pipeline: Canvas {CANVAS_SIZE}x{CANVAS_SIZE} → Resize → {IMG_SIZE}x{IMG_SIZE}

Exemplos:
  python generate_dataset.py -o ./dataset -n 10000
  python generate_dataset.py -o ./dataset -n 5000 --digits-only
  python generate_dataset.py --preview
        """,
    )

    parser.add_argument("--output", "-o", default="./dataset", help="Diretório de saída")
    parser.add_argument("--samples", "-n", type=int, default=5000, help="Amostras por classe")
    parser.add_argument("--workers", "-w", type=int, default=None, help="Número de workers (default: 75%% dos cores)")
    parser.add_argument("--digits-only", "-d", action="store_true", help="Apenas dígitos")
    parser.add_argument("--preview", "-p", action="store_true", help="Preview das amostras")

    args = parser.parse_args()
    chars = DIGITS if args.digits_only else ALL_CHARS

    if args.preview:
        preview_samples(chars)
    else:
        generate_dataset(args.output, args.samples, chars, num_workers=args.workers)


if __name__ == "__main__":
    main()
