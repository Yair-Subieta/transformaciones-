"""
Transformaciones Geométricas con OpenCV
========================================
Autor: Generado con Claude
Descripción: Scripts para aplicar traslación, rotación y escalado
             a imágenes usando Python y OpenCV.

Requisitos:
    pip install opencv-python numpy matplotlib

Uso:
    python transformaciones.py
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
import os


# ─────────────────────────────────────────────
# UTILIDADES
# ─────────────────────────────────────────────

def cargar_imagen(ruta: str = None) -> np.ndarray:
    """
    Carga una imagen desde disco o genera una imagen de prueba
    si no se proporciona ruta.
    """
    if ruta and os.path.exists(ruta):
        imagen = cv2.imread(ruta)
        imagen = cv2.cvtColor(imagen, cv2.COLOR_BGR2RGB)
        print(f"✅ Imagen cargada: {ruta} ({imagen.shape[1]}x{imagen.shape[0]} px)")
    else:
        print("ℹ️  No se encontró imagen. Generando imagen de prueba...")
        imagen = _crear_imagen_prueba()
    return imagen


def _crear_imagen_prueba() -> np.ndarray:
    """Crea una imagen colorida de prueba con formas geométricas."""
    img = np.ones((400, 600, 3), dtype=np.uint8) * 30  # fondo oscuro

    # Rectángulo azul
    cv2.rectangle(img, (50, 80), (200, 200), (70, 130, 230), -1)

    # Círculo rojo
    cv2.circle(img, (350, 150), 90, (220, 60, 60), -1)

    # Triángulo verde
    pts = np.array([[480, 80], [580, 280], [380, 280]], np.int32)
    cv2.fillPoly(img, [pts], (60, 200, 100))

    # Elipse amarilla
    cv2.ellipse(img, (150, 310), (100, 60), 30, 0, 360, (240, 200, 50), -1)

    # Texto
    cv2.putText(img, "OpenCV Demo", (160, 380),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)

    return img


def mostrar_comparacion(original: np.ndarray,
                        transformada: np.ndarray,
                        titulo_orig: str = "Original",
                        titulo_trans: str = "Transformada",
                        titulo_figura: str = "Comparación") -> None:
    """Muestra imagen original vs transformada lado a lado."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(titulo_figura, fontsize=15, fontweight="bold")

    axes[0].imshow(original)
    axes[0].set_title(titulo_orig, fontsize=12)
    axes[0].axis("off")

    axes[1].imshow(transformada)
    axes[1].set_title(titulo_trans, fontsize=12)
    axes[1].axis("off")

    plt.tight_layout()
    plt.show()


def mostrar_multiples(imagenes: list, titulos: list, titulo_figura: str = "") -> None:
    """Muestra múltiples imágenes en una sola figura."""
    n = len(imagenes)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 5))
    if titulo_figura:
        fig.suptitle(titulo_figura, fontsize=15, fontweight="bold")

    if n == 1:
        axes = [axes]

    for ax, img, titulo in zip(axes, imagenes, titulos):
        ax.imshow(img)
        ax.set_title(titulo, fontsize=11)
        ax.axis("off")

    plt.tight_layout()
    plt.show()


# ─────────────────────────────────────────────
# 1. TRASLACIÓN
# ─────────────────────────────────────────────

def trasladar(imagen: np.ndarray, tx: int, ty: int) -> np.ndarray:
    """
    Aplica una traslación a la imagen.

    Parámetros:
        imagen  : imagen de entrada (numpy array)
        tx      : desplazamiento en X (píxeles, positivo → derecha)
        ty      : desplazamiento en Y (píxeles, positivo → abajo)

    Retorna:
        Imagen trasladada.

    Matriz de traslación:
        M = [[1, 0, tx],
             [0, 1, ty]]
    """
    alto, ancho = imagen.shape[:2]

    # Matriz de transformación afín 2×3
    M = np.float32([[1, 0, tx],
                    [0, 1, ty]])

    imagen_trasladada = cv2.warpAffine(imagen, M, (ancho, alto))
    return imagen_trasladada


def demo_traslacion(imagen: np.ndarray) -> None:
    """Demuestra traslación con varios desplazamientos."""
    print("\n📐 TRASLACIÓN")
    print("─" * 40)

    traslaciones = [
        (100,  50, "tx=+100, ty=+50  (↓→)"),
        (-80,  30, "tx=-80,  ty=+30  (↓←)"),
        (  0, -60, "tx=0,    ty=-60  (↑)"),
    ]

    imgs  = [imagen]
    tits  = ["Original"]

    for tx, ty, etiqueta in traslaciones:
        imgs.append(trasladar(imagen, tx, ty))
        tits.append(etiqueta)
        print(f"   → {etiqueta}")

    mostrar_multiples(imgs, tits, "Traslación")


# ─────────────────────────────────────────────
# 2. ROTACIÓN
# ─────────────────────────────────────────────

def rotar(imagen: np.ndarray,
          angulo: float,
          centro: tuple = None,
          escala: float = 1.0) -> np.ndarray:
    """
    Aplica una rotación a la imagen alrededor de un punto.

    Parámetros:
        imagen  : imagen de entrada
        angulo  : ángulo en grados (positivo → antihorario en OpenCV)
        centro  : (x, y) del punto de pivote; None usa el centro de la imagen
        escala  : factor de escala durante la rotación (default 1.0)

    Retorna:
        Imagen rotada.
    """
    alto, ancho = imagen.shape[:2]

    if centro is None:
        centro = (ancho // 2, alto // 2)

    # getRotationMatrix2D genera la matriz 2×3 combinada rotación + escala
    M = cv2.getRotationMatrix2D(centro, angulo, escala)

    imagen_rotada = cv2.warpAffine(imagen, M, (ancho, alto))
    return imagen_rotada


def rotar_sin_recorte(imagen: np.ndarray, angulo: float) -> np.ndarray:
    """
    Rota la imagen expandiendo el lienzo para evitar recortes.

    Parámetros:
        imagen  : imagen de entrada
        angulo  : ángulo de rotación en grados

    Retorna:
        Imagen rotada sin recortar.
    """
    alto, ancho = imagen.shape[:2]
    cx, cy = ancho // 2, alto // 2

    M = cv2.getRotationMatrix2D((cx, cy), angulo, 1.0)

    # Calcular nuevas dimensiones del lienzo
    cos_a = abs(M[0, 0])
    sin_a = abs(M[0, 1])
    nuevo_ancho = int(alto * sin_a + ancho * cos_a)
    nuevo_alto  = int(alto * cos_a + ancho * sin_a)

    # Ajustar la traslación en la matriz
    M[0, 2] += (nuevo_ancho / 2) - cx
    M[1, 2] += (nuevo_alto  / 2) - cy

    return cv2.warpAffine(imagen, M, (nuevo_ancho, nuevo_alto))


def demo_rotacion(imagen: np.ndarray) -> None:
    """Demuestra rotación con múltiples ángulos."""
    print("\n🔄 ROTACIÓN")
    print("─" * 40)

    angulos = [45, 90, 135, 180]
    imgs    = [imagen]
    tits    = ["Original"]

    for ang in angulos:
        imgs.append(rotar(imagen, ang))
        tits.append(f"{ang}°")
        print(f"   → Rotación de {ang}°")

    mostrar_multiples(imgs, tits, "Rotación (con recorte)")

    # Sin recorte
    img_sin_recorte = rotar_sin_recorte(imagen, 45)
    mostrar_comparacion(imagen, img_sin_recorte,
                        "Original",
                        "Rotación 45° (sin recorte)",
                        "Rotación Sin Recorte vs Original")


# ─────────────────────────────────────────────
# 3. ESCALADO
# ─────────────────────────────────────────────

def escalar(imagen: np.ndarray,
            fx: float = None,
            fy: float = None,
            ancho_nuevo: int = None,
            alto_nuevo: int = None,
            interpolacion: int = cv2.INTER_LINEAR) -> np.ndarray:
    """
    Escala la imagen por factor o por dimensiones absolutas.

    Parámetros:
        imagen       : imagen de entrada
        fx           : factor escala horizontal (ej. 0.5 → mitad)
        fy           : factor escala vertical   (ej. 2.0 → doble)
        ancho_nuevo  : ancho en píxeles (alternativa a fx)
        alto_nuevo   : alto  en píxeles (alternativa a fy)
        interpolacion: método de interpolación de OpenCV

    Métodos de interpolación disponibles:
        cv2.INTER_NEAREST  – Vecino más cercano (rápido, pixelado)
        cv2.INTER_LINEAR   – Bilineal (buena calidad, default)
        cv2.INTER_CUBIC    – Bicúbica (alta calidad, más lento)
        cv2.INTER_AREA     – Ideal para reducir
        cv2.INTER_LANCZOS4 – Lanczos (máxima calidad)

    Retorna:
        Imagen escalada.
    """
    alto, ancho = imagen.shape[:2]

    if ancho_nuevo or alto_nuevo:
        # Dimensiones absolutas; mantener proporción si solo se da uno
        if ancho_nuevo and not alto_nuevo:
            ratio     = ancho_nuevo / ancho
            alto_nuevo = int(alto * ratio)
        elif alto_nuevo and not ancho_nuevo:
            ratio      = alto_nuevo / alto
            ancho_nuevo = int(ancho * ratio)
        dim = (ancho_nuevo, alto_nuevo)
        imagen_escalada = cv2.resize(imagen, dim, interpolation=interpolacion)
    else:
        # Factor relativo
        fx = fx if fx is not None else 1.0
        fy = fy if fy is not None else fx
        imagen_escalada = cv2.resize(imagen, None, fx=fx, fy=fy,
                                     interpolation=interpolacion)

    return imagen_escalada


def demo_escalado(imagen: np.ndarray) -> None:
    """Demuestra escalado uniforme, no uniforme y por dimensión."""
    print("\n🔲 ESCALADO")
    print("─" * 40)

    # Escalado uniforme
    factores = [0.4, 0.7, 1.5, 2.0]
    imgs     = [imagen]
    tits     = [f"Original\n{imagen.shape[1]}×{imagen.shape[0]}"]

    for f in factores:
        img_e = escalar(imagen, fx=f, fy=f)
        imgs.append(img_e)
        tits.append(f"fx=fy={f}\n{img_e.shape[1]}×{img_e.shape[0]}")
        print(f"   → Factor {f}: {img_e.shape[1]}×{img_e.shape[0]} px")

    mostrar_multiples(imgs, tits, "Escalado Uniforme")

    # Escalado no uniforme
    print("\n   Escalado no uniforme (fx≠fy):")
    img_nu1 = escalar(imagen, fx=2.0, fy=0.5)
    img_nu2 = escalar(imagen, fx=0.5, fy=2.0)
    mostrar_multiples(
        [imagen, img_nu1, img_nu2],
        ["Original", "fx=2.0, fy=0.5\n(estirado horizontal)",
         "fx=0.5, fy=2.0\n(estirado vertical)"],
        "Escalado No Uniforme"
    )
    print(f"   → fx=2.0, fy=0.5: {img_nu1.shape[1]}×{img_nu1.shape[0]} px")
    print(f"   → fx=0.5, fy=2.0: {img_nu2.shape[1]}×{img_nu2.shape[0]} px")

    # Comparación de métodos de interpolación (ampliación ×3)
    print("\n   Comparación de interpolaciones (factor 3):")
    metodos = [
        (cv2.INTER_NEAREST,  "NEAREST"),
        (cv2.INTER_LINEAR,   "LINEAR"),
        (cv2.INTER_CUBIC,    "CUBIC"),
        (cv2.INTER_LANCZOS4, "LANCZOS4"),
    ]
    imgs_interp = []
    tits_interp = []
    for met, nombre in metodos:
        img_i = escalar(imagen, fx=3.0, fy=3.0, interpolacion=met)
        imgs_interp.append(img_i)
        tits_interp.append(nombre)
        print(f"   → {nombre}")

    mostrar_multiples(imgs_interp, tits_interp,
                      "Métodos de Interpolación (Ampliación ×3)")


# ─────────────────────────────────────────────
# 4. TRANSFORMACIONES COMBINADAS
# ─────────────────────────────────────────────

def demo_combinada(imagen: np.ndarray) -> None:
    """Aplica traslación + rotación + escalado en secuencia."""
    print("\n⚡ TRANSFORMACIONES COMBINADAS")
    print("─" * 40)

    # Paso 1 – Escalar al 70%
    img1 = escalar(imagen, fx=0.7, fy=0.7)

    # Paso 2 – Rotar 30°
    img2 = rotar(img1, 30)

    # Paso 3 – Trasladar +80px a la derecha
    img3 = trasladar(img2, 80, 0)

    mostrar_multiples(
        [imagen, img1, img2, img3],
        ["Original", "1) Escalado 70%", "2) + Rotación 30°", "3) + Traslación +80px"],
        "Pipeline: Escalado → Rotación → Traslación"
    )
    print("   Secuencia: escalar(0.7) → rotar(30°) → trasladar(80, 0)")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def main():
    print("=" * 50)
    print("  TRANSFORMACIONES GEOMÉTRICAS CON OPENCV")
    print("=" * 50)

    # ── Cambia aquí la ruta a tu propia imagen ──
    RUTA_IMAGEN = "mi_imagen.jpg"   # ← pon tu archivo aquí
    # ────────────────────────────────────────────

    imagen = cargar_imagen(RUTA_IMAGEN)

    demo_traslacion(imagen)
    demo_rotacion(imagen)
    demo_escalado(imagen)
    demo_combinada(imagen)

    print("\n✅ ¡Demos completadas!")


if __name__ == "__main__":
    main()