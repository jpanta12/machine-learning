import torch
from torchvision import transforms
from PIL import Image
import cv2
import numpy as np
import torch.nn.functional as F

# --- 1. CONFIGURACIÓN ---
DISPOSITIVO = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RUTA_MODELO = "modelo_resnet_latas.pth"
UMBRAL_OK = 0.90
INVERTIR_LOGICA = False
UMBRAL_AREA_MINIMA = 4000

# --- 2. PREPARACIÓN ---
promedio = [0.485, 0.456, 0.406]
desviacion = [0.229, 0.224, 0.225]

transformacion = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(promedio, desviacion)
])

# RANGOS DE COLOR (HSV)
# Rojo (Coca-Cola)
rojo_bajo1, rojo_alto1 = np.array([0, 120, 70]), np.array([10, 255, 255])
rojo_bajo2, rojo_alto2 = np.array([170, 120, 70]), np.array([180, 255, 255])

# Verde (Sprite)
verde_bajo = np.array([35, 100, 100])
verde_alto = np.array([85, 255, 255])

# --- 3. CARGAR MODELO ---
print("Cargando sistema Multiproducto...")
try:
    modelo = torch.load(RUTA_MODELO, map_location=DISPOSITIVO, weights_only=False)
    modelo.eval()
    print("✅ Modelo cargado.")
except Exception as e:
    print(f"❌ Error: {e}")
    exit()

# --- 4. BUCLE DE VIDEO ---
cap = cv2.VideoCapture(0)
ANCHO_CAJA, ALTO_CAJA = 300, 400

print("\n--- DEFECT VISION MULTI-LATA ---")
print("Detecta: Coca-Cola (Rojo) y Sprite (Verde)")
print("Q = Salir\n")

while True:
    ret, frame = cap.read()
    if not ret: break

    h, w, _ = frame.shape
    x1, y1 = (w // 2) - (ANCHO_CAJA // 2), (h // 2) - (ALTO_CAJA // 2)
    x2, y2 = x1 + ANCHO_CAJA, y1 + ALTO_CAJA

    recorte = frame[y1:y2, x1:x2]

    lata_detectada = False
    tipo_lata = ""
    color_borde = (200, 200, 200)  # Gris por defecto

    if recorte.size > 0:
        # CONVERTIR A HSV
        hsv_recorte = cv2.cvtColor(recorte, cv2.COLOR_BGR2HSV)

        # 1. Buscar ROJO
        mask_r1 = cv2.inRange(hsv_recorte, rojo_bajo1, rojo_alto1)
        mask_r2 = cv2.inRange(hsv_recorte, rojo_bajo2, rojo_alto2)
        mask_roja = cv2.add(mask_r1, mask_r2)
        area_roja = cv2.countNonZero(mask_roja)

        # 2. Buscar VERDE
        mask_verde = cv2.inRange(hsv_recorte, verde_bajo, verde_alto)
        area_verde = cv2.countNonZero(mask_verde)

        # DECIDIR QUÉ LATA ES (La que tenga más color presente)
        if area_roja > UMBRAL_AREA_MINIMA and area_roja > area_verde:
            lata_detectada = True
            tipo_lata = "COCA-COLA"
            color_borde = (0, 0, 255)  # Rojo visual

        elif area_verde > UMBRAL_AREA_MINIMA and area_verde > area_roja:
            lata_detectada = True
            tipo_lata = "SPRITE"
            color_borde = (0, 255, 0)  # Verde visual

        # SI SE DETECTÓ CUALQUIERA DE LAS DOS -> ANALIZAR DEFECTO
        if lata_detectada:
            img_pil = Image.fromarray(cv2.cvtColor(recorte, cv2.COLOR_BGR2RGB))
            tensor = transformacion(img_pil).unsqueeze(0).to(DISPOSITIVO)

            with torch.no_grad():
                salida = modelo(tensor)
                probs = F.softmax(salida, dim=1)
                p0, p1 = probs[0][0].item(), probs[0][1].item()

                if not INVERTIR_LOGICA:
                    prob_ok, prob_defecto = p1, p0
                else:
                    prob_ok, prob_defecto = p0, p1

                if prob_ok > UMBRAL_OK:
                    estado = "OK"
                    color_estado = (0, 255, 0)  # Verde
                    confianza = prob_ok
                else:
                    estado = "DEFECTO"
                    color_estado = (0, 0, 255)  # Rojo
                    confianza = prob_defecto if prob_defecto > 0.5 else (1.0 - prob_ok)

            # DIBUJAR RESULTADOS
            # Caja principal del color de la lata (Rojo o Verde)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color_borde, 4)

            # Etiqueta Superior (Tipo de Lata)
            cv2.rectangle(frame, (x1, y1 - 30), (x1 + ANCHO_CAJA, y1), color_borde, -1)
            cv2.putText(frame, f"{tipo_lata}", (x1 + 10, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

            # Etiqueta Inferior (Estado OK/DEFECTO)
            cv2.rectangle(frame, (x1, y2), (x1 + ANCHO_CAJA, y2 + 40), color_estado, -1)
            cv2.putText(frame, f"{estado} ({confianza:.0%})", (x1 + 10, y2 + 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    # DIBUJAR GUÍAS DE ESPERA (Si no hay lata)
    if not lata_detectada:
        col_guia = (200, 200, 200)
        len_guia = 30
        cv2.line(frame, (x1, y1), (x1 + len_guia, y1), col_guia, 2)
        cv2.line(frame, (x1, y1), (x1, y1 + len_guia), col_guia, 2)
        cv2.line(frame, (x2, y2), (x2 - len_guia, y2), col_guia, 2)
        cv2.line(frame, (x2, y2), (x2, y2 - len_guia), col_guia, 2)
        cv2.putText(frame, "Esperando lata...", (x1 + 50, y1 - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, col_guia, 2)

    cv2.imshow('DefectVision - MultiLata', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()
