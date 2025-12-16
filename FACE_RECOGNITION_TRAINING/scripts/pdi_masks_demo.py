#!/usr/bin/env python3
"""
FACE RECOGNITION TRAINING - Demonstração de PDI com Máscaras
=============================================================

Script educacional para projeto de PDI (Processamento Digital de Imagens).
Demonstra aplicação de máscaras em diferentes etapas do processamento facial.

Técnicas de PDI implementadas:
1. Segmentação de rosto usando máscaras binárias
2. Detecção de bordas com Sobel e máscaras
3. Equalização de histograma com máscaras regionais
4. Filtros gaussianos com máscaras
5. Morfologia matemática (dilatação, erosão)
6. Segmentação por cor (skin detection)

Uso:
    python pdi_masks_demo.py --image foto.jpg --output ./pdi_results
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
import argparse
from pathlib import Path
from mtcnn import MTCNN


class PDIMasksDemo:
    def __init__(self, image_path, output_dir):
        self.image_path = Path(image_path)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.detector = MTCNN()
        self.image = None
        self.face_bbox = None

    def load_image(self):
        """Carrega imagem"""
        print("\n" + "="*70)
        print("PDI - PROCESSAMENTO DIGITAL DE IMAGENS COM MÁSCARAS")
        print("="*70)
        print(f"\nCarregando imagem: {self.image_path}")

        self.image = cv2.imread(str(self.image_path))
        if self.image is None:
            raise ValueError(f"Erro ao carregar imagem: {self.image_path}")

        print(f"Dimensões: {self.image.shape[1]}x{self.image.shape[0]}")
        print(f"Canais: {self.image.shape[2]}")

    def detect_face(self):
        """Detecta rosto e retorna bounding box"""
        print("\n1. DETECÇÃO DE ROSTO")
        print("-" * 70)

        rgb_image = cv2.cvtColor(self.image, cv2.COLOR_BGR2RGB)
        detections = self.detector.detect_faces(rgb_image)

        if len(detections) == 0:
            raise ValueError("Nenhum rosto detectado!")

        self.face_bbox = detections[0]['box']
        x, y, w, h = self.face_bbox

        print(f"✓ Rosto detectado em: x={x}, y={y}, w={w}, h={h}")
        print(f"  Confiança: {detections[0]['confidence']*100:.2f}%")

        # Visualiza detecção
        img_detection = self.image.copy()
        cv2.rectangle(img_detection, (x, y), (x+w, y+h), (0, 255, 0), 2)

        return img_detection

    def create_binary_mask(self):
        """
        TÉCNICA PDI #1: Criação de Máscara Binária

        Máscara binária é uma matriz do mesmo tamanho da imagem onde:
        - Pixels = 255 (branco) = região de interesse (ROI)
        - Pixels = 0 (preto) = região a ser ignorada

        Aplicação: Isolar o rosto para processamento específico
        """
        print("\n2. MÁSCARA BINÁRIA DE SEGMENTAÇÃO")
        print("-" * 70)
        print("Técnica: Criação de máscara binária para ROI (Region of Interest)")
        print("Objetivo: Isolar região do rosto para processamento independente")

        # Cria máscara preta (todos os pixels = 0)
        mask = np.zeros(self.image.shape[:2], dtype=np.uint8)

        # Define região do rosto como branca (pixels = 255)
        x, y, w, h = self.face_bbox
        margin = 20
        x = max(0, x - margin)
        y = max(0, y - margin)
        w = min(self.image.shape[1] - x, w + 2*margin)
        h = min(self.image.shape[0] - y, h + 2*margin)

        mask[y:y+h, x:x+w] = 255

        print(f"✓ Máscara criada: {mask.shape}")
        print(f"  Pixels brancos (ROI): {np.sum(mask == 255)}")
        print(f"  Pixels pretos (fundo): {np.sum(mask == 0)}")
        print(f"  Percentual da imagem: {(np.sum(mask == 255) / mask.size) * 100:.2f}%")

        # Aplica máscara na imagem
        masked_image = cv2.bitwise_and(self.image, self.image, mask=mask)

        return mask, masked_image

    def apply_edge_detection_mask(self, mask):
        """
        TÉCNICA PDI #2: Detecção de Bordas com Máscara

        Operador Sobel detecta bordas (gradientes de intensidade).
        Máscara limita detecção apenas à região do rosto.

        Equação Sobel:
        Gx = [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]
        Gy = [[-1, -2, -1], [0, 0, 0], [1, 2, 1]]
        G = sqrt(Gx² + Gy²)
        """
        print("\n3. DETECÇÃO DE BORDAS COM MÁSCARA (Sobel)")
        print("-" * 70)
        print("Técnica: Operador Sobel combinado com máscara de segmentação")
        print("Objetivo: Detectar características faciais (olhos, nariz, boca)")

        # Converte para escala de cinza
        gray = cv2.cvtColor(self.image, cv2.COLOR_BGR2GRAY)

        # Sobel em X
        sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sobelx = np.uint8(np.absolute(sobelx))

        # Sobel em Y
        sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        sobely = np.uint8(np.absolute(sobely))

        # Magnitude do gradiente
        sobel_combined = cv2.magnitude(sobelx.astype(float), sobely.astype(float))
        sobel_combined = np.uint8(sobel_combined)

        # Aplica máscara (detecta bordas APENAS no rosto)
        sobel_masked = cv2.bitwise_and(sobel_combined, sobel_combined, mask=mask)

        print(f"✓ Bordas detectadas")
        print(f"  Sobel X - Gradiente horizontal detectado")
        print(f"  Sobel Y - Gradiente vertical detectado")
        print(f"  Magnitude - Combinação dos gradientes")
        print(f"  Pixels de borda detectados (>50): {np.sum(sobel_masked > 50)}")

        return sobel_masked, sobelx, sobely

    def apply_histogram_equalization_mask(self, mask):
        """
        TÉCNICA PDI #3: Equalização de Histograma com Máscara

        CLAHE (Contrast Limited Adaptive Histogram Equalization) melhora
        contraste local. Máscara garante que apenas o rosto seja equalizado.

        Vantagem: Melhora detalhes faciais sem afetar o fundo
        """
        print("\n4. EQUALIZAÇÃO DE HISTOGRAMA COM MÁSCARA (CLAHE)")
        print("-" * 70)
        print("Técnica: CLAHE (Contrast Limited Adaptive Histogram Equalization)")
        print("Objetivo: Melhorar contraste e iluminação apenas no rosto")

        # Converte para LAB (melhor para equalização)
        lab = cv2.cvtColor(self.image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)

        # CLAHE no canal L (luminosidade)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l_clahe = clahe.apply(l)

        # Aplica equalização APENAS na região mascarada
        l_final = l.copy()
        l_final[mask == 255] = l_clahe[mask == 255]

        # Reconstrói imagem
        lab_final = cv2.merge([l_final, a, b])
        equalized = cv2.cvtColor(lab_final, cv2.COLOR_LAB2BGR)

        # Calcula histogramas para comparação
        hist_before = cv2.calcHist([l], [0], mask, [256], [0, 256])
        hist_after = cv2.calcHist([l_final], [0], mask, [256], [0, 256])

        print(f"✓ Equalização aplicada apenas no rosto")
        print(f"  Método: CLAHE (adaptativo)")
        print(f"  Clip Limit: 2.0")
        print(f"  Tile Grid: 8x8")

        return equalized, hist_before, hist_after

    def apply_morphological_operations(self, mask):
        """
        TÉCNICA PDI #4: Operações Morfológicas

        Morfologia matemática usa elementos estruturantes (kernels) para:
        - Erosão: Remove pixels da borda (reduz máscara)
        - Dilatação: Adiciona pixels na borda (expande máscara)
        - Abertura: Erosão + Dilatação (remove ruído)
        - Fechamento: Dilatação + Erosão (preenche buracos)
        """
        print("\n5. OPERAÇÕES MORFOLÓGICAS EM MÁSCARAS")
        print("-" * 70)
        print("Técnica: Morfologia matemática (erosão, dilatação, abertura, fechamento)")
        print("Objetivo: Refinar máscara removendo ruídos e preenchendo buracos")

        # Elemento estruturante (kernel)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

        # Erosão - Remove pixels da borda
        eroded = cv2.erode(mask, kernel, iterations=2)

        # Dilatação - Adiciona pixels na borda
        dilated = cv2.dilate(mask, kernel, iterations=2)

        # Abertura - Remove ruído pequeno
        opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

        # Fechamento - Preenche buracos pequenos
        closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        print(f"✓ Operações morfológicas aplicadas")
        print(f"  Kernel: Elipse 5x5")
        print(f"  Erosão: {np.sum(eroded == 255)} pixels (redução de {np.sum(mask == 255) - np.sum(eroded == 255)})")
        print(f"  Dilatação: {np.sum(dilated == 255)} pixels (aumento de {np.sum(dilated == 255) - np.sum(mask == 255)})")
        print(f"  Abertura: Remove ruído mantendo forma")
        print(f"  Fechamento: Preenche buracos mantendo forma")

        return eroded, dilated, opened, closed

    def apply_skin_detection_mask(self):
        """
        TÉCNICA PDI #5: Segmentação por Cor (Detecção de Pele)

        Usa espaço de cor HSV para detectar tons de pele.
        Cria máscara binária onde pixels de pele = 255.

        Faixa HSV para pele humana:
        H: 0-20 (tons avermelhados/amarelados)
        S: 30-255 (saturação mínima)
        V: 50-255 (brilho mínimo)
        """
        print("\n6. DETECÇÃO DE PELE COM MÁSCARA (Segmentação por Cor)")
        print("-" * 70)
        print("Técnica: Thresholding em espaço HSV")
        print("Objetivo: Criar máscara automática detectando tons de pele")

        # Converte para HSV
        hsv = cv2.cvtColor(self.image, cv2.COLOR_BGR2HSV)

        # Define range de tons de pele em HSV
        lower_skin = np.array([0, 30, 50], dtype=np.uint8)
        upper_skin = np.array([20, 255, 255], dtype=np.uint8)

        # Cria máscara binária
        skin_mask = cv2.inRange(hsv, lower_skin, upper_skin)

        # Remove ruído com morfologia
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_OPEN, kernel, iterations=2)
        skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_CLOSE, kernel, iterations=2)

        # Aplica máscara na imagem
        skin_only = cv2.bitwise_and(self.image, self.image, mask=skin_mask)

        print(f"✓ Máscara de pele criada")
        print(f"  Espaço de cor: HSV")
        print(f"  Range H: [0, 20] (tons avermelhados)")
        print(f"  Range S: [30, 255] (saturação)")
        print(f"  Range V: [50, 255] (brilho)")
        print(f"  Pixels de pele detectados: {np.sum(skin_mask == 255)}")
        print(f"  Percentual da imagem: {(np.sum(skin_mask == 255) / skin_mask.size) * 100:.2f}%")

        return skin_mask, skin_only

    def apply_gaussian_blur_mask(self, mask):
        """
        TÉCNICA PDI #6: Filtro Gaussiano com Máscara

        Blur gaussiano suaviza imagem (reduz ruído).
        Máscara permite borrar apenas o fundo, mantendo rosto nítido,
        ou vice-versa (efeito de foco seletivo).
        """
        print("\n7. FILTRO GAUSSIANO COM MÁSCARA (Desfoque Seletivo)")
        print("-" * 70)
        print("Técnica: Blur gaussiano aplicado seletivamente")
        print("Objetivo: Desfocar fundo mantendo rosto nítido (efeito retrato)")

        # Aplica blur gaussiano forte
        blurred = cv2.GaussianBlur(self.image, (21, 21), 0)

        # Máscara inversa (fundo = 255, rosto = 0)
        mask_inv = cv2.bitwise_not(mask)

        # Rosto nítido
        face_sharp = cv2.bitwise_and(self.image, self.image, mask=mask)

        # Fundo borrado
        background_blur = cv2.bitwise_and(blurred, blurred, mask=mask_inv)

        # Combina
        result = cv2.add(face_sharp, background_blur)

        print(f"✓ Desfoque seletivo aplicado")
        print(f"  Kernel gaussiano: 21x21")
        print(f"  Região nítida: Rosto ({np.sum(mask == 255)} pixels)")
        print(f"  Região borrada: Fundo ({np.sum(mask_inv == 255)} pixels)")
        print(f"  Efeito: Simulação de profundidade de campo")

        return result, blurred

    def create_visualization(self, results):
        """Cria visualização completa de todas as técnicas"""
        print("\n8. GERANDO VISUALIZAÇÕES")
        print("-" * 70)

        # Figura principal - Grid de todas as técnicas
        fig = plt.figure(figsize=(20, 15))
        fig.suptitle('PROCESSAMENTO DIGITAL DE IMAGENS - TÉCNICAS COM MÁSCARAS',
                    fontsize=16, fontweight='bold')

        # 1. Imagem original
        plt.subplot(4, 4, 1)
        plt.imshow(cv2.cvtColor(self.image, cv2.COLOR_BGR2RGB))
        plt.title('1. Imagem Original')
        plt.axis('off')

        # 2. Detecção de rosto
        plt.subplot(4, 4, 2)
        plt.imshow(cv2.cvtColor(results['detection'], cv2.COLOR_BGR2RGB))
        plt.title('2. Detecção de Rosto')
        plt.axis('off')

        # 3. Máscara binária
        plt.subplot(4, 4, 3)
        plt.imshow(results['mask'], cmap='gray')
        plt.title('3. Máscara Binária\n(ROI Segmentation)')
        plt.axis('off')

        # 4. Imagem mascarada
        plt.subplot(4, 4, 4)
        plt.imshow(cv2.cvtColor(results['masked_image'], cv2.COLOR_BGR2RGB))
        plt.title('4. Imagem com Máscara\nAplicada')
        plt.axis('off')

        # 5. Bordas Sobel
        plt.subplot(4, 4, 5)
        plt.imshow(results['sobel_masked'], cmap='gray')
        plt.title('5. Detecção de Bordas\n(Sobel + Máscara)')
        plt.axis('off')

        # 6. Sobel X
        plt.subplot(4, 4, 6)
        plt.imshow(results['sobelx'], cmap='gray')
        plt.title('6. Gradiente Horizontal\n(Sobel X)')
        plt.axis('off')

        # 7. Sobel Y
        plt.subplot(4, 4, 7)
        plt.imshow(results['sobely'], cmap='gray')
        plt.title('7. Gradiente Vertical\n(Sobel Y)')
        plt.axis('off')

        # 8. Equalização
        plt.subplot(4, 4, 8)
        plt.imshow(cv2.cvtColor(results['equalized'], cv2.COLOR_BGR2RGB))
        plt.title('8. Equalização CLAHE\n(Rosto apenas)')
        plt.axis('off')

        # 9. Erosão
        plt.subplot(4, 4, 9)
        plt.imshow(results['eroded'], cmap='gray')
        plt.title('9. Erosão\n(Morfologia)')
        plt.axis('off')

        # 10. Dilatação
        plt.subplot(4, 4, 10)
        plt.imshow(results['dilated'], cmap='gray')
        plt.title('10. Dilatação\n(Morfologia)')
        plt.axis('off')

        # 11. Abertura
        plt.subplot(4, 4, 11)
        plt.imshow(results['opened'], cmap='gray')
        plt.title('11. Abertura\n(Remove Ruído)')
        plt.axis('off')

        # 12. Fechamento
        plt.subplot(4, 4, 12)
        plt.imshow(results['closed'], cmap='gray')
        plt.title('12. Fechamento\n(Preenche Buracos)')
        plt.axis('off')

        # 13. Máscara de pele
        plt.subplot(4, 4, 13)
        plt.imshow(results['skin_mask'], cmap='gray')
        plt.title('13. Detecção de Pele\n(Segmentação HSV)')
        plt.axis('off')

        # 14. Pele extraída
        plt.subplot(4, 4, 14)
        plt.imshow(cv2.cvtColor(results['skin_only'], cv2.COLOR_BGR2RGB))
        plt.title('14. Apenas Pele\n(Máscara Aplicada)')
        plt.axis('off')

        # 15. Desfoque seletivo
        plt.subplot(4, 4, 15)
        plt.imshow(cv2.cvtColor(results['blur_selective'], cv2.COLOR_BGR2RGB))
        plt.title('15. Desfoque Seletivo\n(Rosto Nítido)')
        plt.axis('off')

        # 16. Comparação histogramas
        plt.subplot(4, 4, 16)
        plt.plot(results['hist_before'], color='blue', label='Antes', alpha=0.7)
        plt.plot(results['hist_after'], color='red', label='Depois', alpha=0.7)
        plt.title('16. Histograma\n(Equalização)')
        plt.xlabel('Intensidade')
        plt.ylabel('Frequência')
        plt.legend()
        plt.grid(True, alpha=0.3)

        plt.tight_layout()

        # Salva
        output_path = self.output_dir / 'pdi_techniques_complete.png'
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"✓ Visualização salva: {output_path}")

        plt.show()

    def generate_report(self, results):
        """Gera relatório técnico em texto"""
        report_path = self.output_dir / 'pdi_report.txt'

        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("="*70 + "\n")
            f.write("RELATÓRIO TÉCNICO - PROCESSAMENTO DIGITAL DE IMAGENS\n")
            f.write("Projeto: Reconhecimento Facial com Máscaras\n")
            f.write("="*70 + "\n\n")

            f.write("1. INTRODUÇÃO\n")
            f.write("-"*70 + "\n")
            f.write("Este relatório documenta a aplicação de técnicas de PDI usando máscaras\n")
            f.write("para segmentação e processamento seletivo de imagens faciais.\n\n")

            f.write("2. TÉCNICAS IMPLEMENTADAS\n")
            f.write("-"*70 + "\n\n")

            f.write("2.1 MÁSCARA BINÁRIA DE SEGMENTAÇÃO\n")
            f.write("   - Objetivo: Isolar região de interesse (rosto)\n")
            f.write("   - Método: Matriz binária (0/255)\n")
            f.write(f"   - Pixels ROI: {np.sum(results['mask'] == 255)}\n")
            f.write(f"   - Percentual: {(np.sum(results['mask'] == 255) / results['mask'].size) * 100:.2f}%\n\n")

            f.write("2.2 DETECÇÃO DE BORDAS COM OPERADOR SOBEL\n")
            f.write("   - Objetivo: Identificar características faciais\n")
            f.write("   - Método: Gradientes Sobel X e Y combinados com máscara\n")
            f.write("   - Equação: G = sqrt(Gx² + Gy²)\n")
            f.write(f"   - Bordas detectadas: {np.sum(results['sobel_masked'] > 50)} pixels\n\n")

            f.write("2.3 EQUALIZAÇÃO DE HISTOGRAMA (CLAHE)\n")
            f.write("   - Objetivo: Melhorar contraste e iluminação\n")
            f.write("   - Método: CLAHE aplicado apenas na região mascarada\n")
            f.write("   - Parâmetros: Clip Limit=2.0, Tile Grid=8x8\n\n")

            f.write("2.4 OPERAÇÕES MORFOLÓGICAS\n")
            f.write("   - Erosão: Reduz máscara removendo pixels da borda\n")
            f.write("   - Dilatação: Expande máscara adicionando pixels\n")
            f.write("   - Abertura: Remove ruído pequeno\n")
            f.write("   - Fechamento: Preenche buracos\n\n")

            f.write("2.5 SEGMENTAÇÃO POR COR (DETECÇÃO DE PELE)\n")
            f.write("   - Objetivo: Criar máscara automática de tons de pele\n")
            f.write("   - Método: Thresholding em espaço HSV\n")
            f.write("   - Range HSV: H[0-20], S[30-255], V[50-255]\n")
            f.write(f"   - Pixels detectados: {np.sum(results['skin_mask'] == 255)}\n\n")

            f.write("2.6 FILTRO GAUSSIANO COM MÁSCARA\n")
            f.write("   - Objetivo: Desfoque seletivo (fundo borrado, rosto nítido)\n")
            f.write("   - Método: Gaussian Blur com kernel 21x21\n")
            f.write("   - Efeito: Simulação de profundidade de campo\n\n")

            f.write("3. CONCLUSÃO\n")
            f.write("-"*70 + "\n")
            f.write("As técnicas de PDI com máscaras permitem processamento seletivo,\n")
            f.write("fundamental para reconhecimento facial. A combinação de segmentação,\n")
            f.write("detecção de bordas, equalização e morfologia resulta em melhor\n")
            f.write("qualidade de features para treinamento de redes neurais.\n\n")

            f.write("="*70 + "\n")

        print(f"✓ Relatório técnico salvo: {report_path}")

    def run_demo(self):
        """Executa demo completo de todas as técnicas"""
        # Carrega imagem
        self.load_image()

        # Detecta rosto
        detection_img = self.detect_face()

        # 1. Máscara binária
        mask, masked_image = self.create_binary_mask()

        # 2. Detecção de bordas
        sobel_masked, sobelx, sobely = self.apply_edge_detection_mask(mask)

        # 3. Equalização de histograma
        equalized, hist_before, hist_after = self.apply_histogram_equalization_mask(mask)

        # 4. Operações morfológicas
        eroded, dilated, opened, closed = self.apply_morphological_operations(mask)

        # 5. Detecção de pele
        skin_mask, skin_only = self.apply_skin_detection_mask()

        # 6. Desfoque seletivo
        blur_selective, blurred = self.apply_gaussian_blur_mask(mask)

        # Resultados
        results = {
            'detection': detection_img,
            'mask': mask,
            'masked_image': masked_image,
            'sobel_masked': sobel_masked,
            'sobelx': sobelx,
            'sobely': sobely,
            'equalized': equalized,
            'hist_before': hist_before,
            'hist_after': hist_after,
            'eroded': eroded,
            'dilated': dilated,
            'opened': opened,
            'closed': closed,
            'skin_mask': skin_mask,
            'skin_only': skin_only,
            'blur_selective': blur_selective,
            'blurred': blurred
        }

        # Visualiza
        self.create_visualization(results)

        # Gera relatório
        self.generate_report(results)

        print("\n" + "="*70)
        print("DEMO CONCLUÍDA!")
        print("="*70)
        print(f"\nArquivos gerados em: {self.output_dir}")
        print("  - pdi_techniques_complete.png (visualização)")
        print("  - pdi_report.txt (relatório técnico)")


def main():
    parser = argparse.ArgumentParser(
        description='Demonstração de técnicas PDI com máscaras para projeto acadêmico'
    )
    parser.add_argument(
        '--image',
        type=str,
        required=True,
        help='Caminho para imagem de teste'
    )
    parser.add_argument(
        '--output',
        type=str,
        default='./pdi_results',
        help='Diretório para salvar resultados'
    )

    args = parser.parse_args()

    # Executa demo
    demo = PDIMasksDemo(args.image, args.output)
    demo.run_demo()


if __name__ == '__main__':
    main()
