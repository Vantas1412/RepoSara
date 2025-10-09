import cv2
import face_recognition
import os
import pickle
import numpy as np

# =============================
# CONFIGURACIÓN GLOBAL
# =============================
DATA_DIR = "faces"
if not os.path.exists(DATA_DIR):
    os.makedirs(DATA_DIR)

ENCODINGS_FILE = os.path.join(DATA_DIR, "encodings.pkl")

# Parámetros de sensibilidad
TOLERANCE = 0.45
MIN_SAMPLES = 3
CONFIDENCE_THRESHOLD = 0.55

# Parámetros de calidad ajustados para iVCam
BLUR_THRESHOLD = 50  # Reducido de 100 (más permisivo)
MIN_BRIGHTNESS = 30  # Reducido de 40
MAX_BRIGHTNESS = 230  # Aumentado de 220
MIN_FACE_SIZE = 60  # Reducido de 80


# =============================
# DETECCIÓN Y CONFIGURACIÓN DE iVCAM
# =============================
def get_ivcam_index():
    """Detecta automáticamente el índice de la cámara iVCam"""
    print("🔍 Buscando cámaras disponibles...")
    
    # Lista de nombres comunes de iVCam
    ivcam_keywords = ['ivcam', 'e2esoft', 'virtual']
    
    for i in range(10):  # Buscar en más índices
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
        if cap.isOpened():
            ret, frame = cap.read()
            if ret:
                # Obtener nombre de la cámara (si está disponible)
                backend_name = cap.getBackendName()
                width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
                height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
                
                print(f"  Índice {i}: Resolución {int(width)}x{int(height)} - Backend: {backend_name}")
                
                # Si es el primer dispositivo funcional, guardarlo como respaldo
                if i == 0:
                    default_index = i
                    
                cap.release()
                
                # Dar preferencia a índices 1 o 2 (común para iVCam)
                if i in [1, 2]:
                    print(f"✅ Usando cámara en índice {i} (típico para iVCam)")
                    return i
            else:
                cap.release()
        else:
            cap.release()
    
    # Si no encontramos nada en 1 o 2, usar el primer dispositivo que funcionó
    print(f"✅ Usando cámara en índice 0 por defecto")
    return 0


def configure_camera(cap):
    """Configura la cámara para mejor rendimiento con iVCam"""
    # Configuración optimizada para iVCam
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Reducir latencia
    
    # Verificar configuración aplicada
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    
    print(f"📹 Cámara configurada: {w}x{h} @ {fps}fps")
    return cap


# Índice de cámara detectado
CAM_INDEX = get_ivcam_index()


# =============================
# CARGAR / GUARDAR DATOS
# =============================
if os.path.exists(ENCODINGS_FILE):
    with open(ENCODINGS_FILE, "rb") as f:
        known_faces = pickle.load(f)
else:
    known_faces = {}

def save_encodings():
    with open(ENCODINGS_FILE, "wb") as f:
        pickle.dump(known_faces, f)


# =============================
# FUNCIONES DE CALIDAD DE IMAGEN
# =============================
def calculate_face_quality(rgb, box):
    """Evalúa si la imagen de la cara tiene buena calidad (ajustado para iVCam)"""
    top, right, bottom, left = box
    face_img = rgb[top:bottom, left:right]

    height, width = face_img.shape[:2]
    if height < MIN_FACE_SIZE or width < MIN_FACE_SIZE:
        return False, "Cara muy pequeña. Acércate más."

    gray = cv2.cvtColor(cv2.cvtColor(face_img, cv2.COLOR_RGB2BGR), cv2.COLOR_BGR2GRAY)
    brightness = np.mean(gray)
    
    if brightness < MIN_BRIGHTNESS:
        return False, "Muy oscuro. Mejora la iluminación."
    if brightness > MAX_BRIGHTNESS:
        return False, "Muy brillante. Reduce la luz."

    # Verificar nitidez (más permisivo para iVCam)
    laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    
    if laplacian_var < BLUR_THRESHOLD:
        return False, f"Imagen borrosa (nitidez: {laplacian_var:.0f}). Mantén quieto el teléfono."

    return True, f"✓ Calidad OK (nitidez: {laplacian_var:.0f})"


# =============================
# REGISTRO DE NUEVAS CARAS
# =============================
def register_face(name):
    cap = cv2.VideoCapture(CAM_INDEX, cv2.CAP_DSHOW)
    cap = configure_camera(cap)
    
    if not cap.isOpened():
        print("❌ Error: No se pudo abrir la cámara iVCam")
        return
    
    captured_encodings = []
    samples_needed = MIN_SAMPLES

    print(f"\n📸 Registrando a '{name}'")
    print(f"📋 Instrucciones:")
    print(f"   • Mira directamente a la cámara")
    print(f"   • Captura {samples_needed} muestras con diferentes ángulos")
    print(f"   • Presiona 's' para capturar cada muestra")
    print(f"   • Presiona 'q' para cancelar")

    while len(captured_encodings) < samples_needed:
        ret, frame = cap.read()
        if not ret:
            print("⚠️ Error al leer frame de iVCam")
            break

        # Procesar frame
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        boxes = face_recognition.face_locations(rgb, model="hog")

        # Mostrar progreso
        info_text = f"Muestras: {len(captured_encodings)}/{samples_needed}"
        cv2.putText(frame, info_text, (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        
        cv2.putText(frame, "Presiona 'S' para capturar", (10, 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        if boxes:
            # Seleccionar la cara más grande
            box = max(boxes, key=lambda b: (b[2]-b[0]) * (b[1]-b[3]))
            top, right, bottom, left = box
            quality_ok, msg = calculate_face_quality(rgb, box)
            color = (0, 255, 0) if quality_ok else (0, 0, 255)

            # Dibujar rectángulo y estado
            cv2.rectangle(frame, (left, top), (right, bottom), color, 3)
            cv2.putText(frame, msg, (left, bottom + 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        else:
            cv2.putText(frame, "No se detecta cara", (10, 90),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        cv2.imshow("Registro - iVCam", frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord('s') or key == ord('S'):
            if boxes:
                box = max(boxes, key=lambda b: (b[2]-b[0]) * (b[1]-b[3]))
                quality_ok, msg = calculate_face_quality(rgb, box)
                if quality_ok:
                    encodings = face_recognition.face_encodings(rgb, [box])
                    if encodings:
                        captured_encodings.append(encodings[0])
                        print(f"✓ Muestra {len(captured_encodings)}/{samples_needed} capturada")
                        
                        # Sugerencias para próximas capturas
                        if len(captured_encodings) == 1:
                            print("  💡 Gira ligeramente la cabeza a la izquierda")
                        elif len(captured_encodings) == 2:
                            print("  💡 Ahora gira ligeramente a la derecha")
                else:
                    print(f"✗ {msg}")
            else:
                print("✗ No se detectó ninguna cara. Asegúrate de estar frente a la cámara.")
                
        elif key == ord('q') or key == ord('Q'):
            print("❌ Registro cancelado.")
            cap.release()
            cv2.destroyAllWindows()
            return

    cap.release()
    cv2.destroyAllWindows()

    if len(captured_encodings) >= samples_needed:
        if name not in known_faces:
            known_faces[name] = []
        known_faces[name].extend(captured_encodings)
        save_encodings()
        print(f"\n✅ ¡{name} registrado exitosamente con {len(captured_encodings)} muestras!")
    else:
        print(f"\n⚠️ Registro incompleto. Se necesitan al menos {samples_needed} muestras.")


# =============================
# ELIMINAR / LISTAR
# =============================
def delete_face(name):
    if name in known_faces:
        del known_faces[name]
        save_encodings()
        print(f"🗑️ '{name}' eliminado correctamente.")
    else:
        print(f"✗ No se encontró '{name}' en la base de datos")

def list_registered_faces():
    if not known_faces:
        print("\n📋 No hay caras registradas en el sistema")
        return
    print("\n" + "="*40)
    print("📋 CARAS REGISTRADAS")
    print("="*40)
    for idx, (name, encodings) in enumerate(known_faces.items(), 1):
        print(f"{idx}. {name}: {len(encodings)} muestras")
    print("="*40)


# =============================
# RECONOCIMIENTO FACIAL
# =============================
def recognize_faces():
    cap = cv2.VideoCapture(CAM_INDEX, cv2.CAP_DSHOW)
    cap = configure_camera(cap)
    
    if not cap.isOpened():
        print("❌ Error: No se pudo abrir la cámara iVCam")
        return
    
    print("\n🟢 Modo reconocimiento activo")
    print("   Presiona 'q' para salir")

    # Preparar datos de caras conocidas
    known_encodings, known_names = [], []
    for name, encs in known_faces.items():
        for e in encs:
            known_encodings.append(e)
            known_names.append(name)

    if not known_encodings:
        print("✗ No hay caras registradas. Registra al menos una cara primero.")
        cap.release()
        return

    print(f"📊 Cargadas {len(known_faces)} personas con {len(known_encodings)} muestras totales")

    frame_count = 0
    process_this_frame = True
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("⚠️ Error al leer frame de iVCam")
            break

        # Procesar solo cada 2 frames para mejor rendimiento
        if process_this_frame:
            # Reducir tamaño para procesamiento más rápido
            small_frame = cv2.resize(frame, (0, 0), fx=0.5, fy=0.5)
            rgb = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
            
            boxes = face_recognition.face_locations(rgb, model="hog")
            encodings = face_recognition.face_encodings(rgb, boxes)
            
            # Escalar las coordenadas de vuelta al tamaño original
            boxes = [(top*2, right*2, bottom*2, left*2) for (top, right, bottom, left) in boxes]

        process_this_frame = not process_this_frame

        # Dibujar resultados en todos los frames
        for (top, right, bottom, left), encoding in zip(boxes, encodings):
            distances = face_recognition.face_distance(known_encodings, encoding)
            best_idx = np.argmin(distances)
            best_dist = distances[best_idx]
            confidence = 1 - best_dist

            if best_dist <= CONFIDENCE_THRESHOLD:
                name = known_names[best_idx]
                
                # Verificar consistencia con todas las muestras de esta persona
                person_distances = [d for d, n in zip(distances, known_names) if n == name]
                avg_distance = np.mean(person_distances)
                
                if avg_distance <= CONFIDENCE_THRESHOLD:
                    color = (0, 255, 0)  # Verde
                    label = f"{name} ({confidence*100:.0f}%)"
                else:
                    color = (0, 165, 255)  # Naranja
                    label = f"Dudoso ({confidence*100:.0f}%)"
            else:
                color = (0, 0, 255)  # Rojo
                label = f"Desconocido ({confidence*100:.0f}%)"

            # Dibujar rectángulo y etiqueta
            cv2.rectangle(frame, (left, top), (right, bottom), color, 3)
            cv2.rectangle(frame, (left, bottom - 40), (right, bottom), color, cv2.FILLED)
            cv2.putText(frame, label, (left + 8, bottom - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        # Información del sistema
        info = f"Personas: {len(known_faces)} | Tolerancia: {TOLERANCE}"
        cv2.putText(frame, info, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        cv2.putText(frame, "Presiona 'Q' para salir", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

        cv2.imshow("Reconocimiento Facial - iVCam", frame)
        
        if cv2.waitKey(1) & 0xFF in [ord('q'), ord('Q')]:
            break

    cap.release()
    cv2.destroyAllWindows()
    print("\n✅ Reconocimiento detenido")


# =============================
# AJUSTE DE PARÁMETROS DE CALIDAD
# =============================
def adjust_quality_settings():
    global BLUR_THRESHOLD, MIN_BRIGHTNESS, MAX_BRIGHTNESS, MIN_FACE_SIZE
    
    print("\n" + "="*50)
    print("⚙️  AJUSTE DE PARÁMETROS DE CALIDAD")
    print("="*50)
    print(f"Umbral de nitidez actual: {BLUR_THRESHOLD}")
    print(f"Brillo mínimo: {MIN_BRIGHTNESS}")
    print(f"Brillo máximo: {MAX_BRIGHTNESS}")
    print(f"Tamaño mínimo cara: {MIN_FACE_SIZE}px")
    print("\n💡 Si iVCam siempre dice 'borrosa', reduce el umbral de nitidez")
    print("   Valores recomendados: 30-80 para iVCam")
    print("="*50)
    
    try:
        choice = input("\n¿Qué deseas ajustar? (1=Nitidez, 2=Brillo, 3=Tamaño, Enter=Volver): ").strip()
        
        if choice == "1":
            new_blur = input(f"Nuevo umbral de nitidez [actual: {BLUR_THRESHOLD}]: ").strip()
            if new_blur:
                BLUR_THRESHOLD = float(new_blur)
                print(f"✅ Umbral de nitidez ajustado a {BLUR_THRESHOLD}")
                
        elif choice == "2":
            new_min = input(f"Brillo mínimo [actual: {MIN_BRIGHTNESS}]: ").strip()
            new_max = input(f"Brillo máximo [actual: {MAX_BRIGHTNESS}]: ").strip()
            if new_min:
                MIN_BRIGHTNESS = float(new_min)
            if new_max:
                MAX_BRIGHTNESS = float(new_max)
            print(f"✅ Rango de brillo ajustado: {MIN_BRIGHTNESS}-{MAX_BRIGHTNESS}")
            
        elif choice == "3":
            new_size = input(f"Tamaño mínimo [actual: {MIN_FACE_SIZE}]: ").strip()
            if new_size:
                MIN_FACE_SIZE = int(new_size)
                print(f"✅ Tamaño mínimo ajustado a {MIN_FACE_SIZE}px")
                
    except ValueError:
        print("✗ Valor inválido")
def adjust_tolerance():
    global TOLERANCE, CONFIDENCE_THRESHOLD
    print("\n" + "="*40)
    print("⚙️  AJUSTE DE SENSIBILIDAD")
    print("="*40)
    print(f"Tolerancia actual: {TOLERANCE}")
    print("\nGuía de valores:")
    print("  • 0.35 - Muy estricto (menos falsos positivos)")
    print("  • 0.45 - Equilibrado (recomendado)")
    print("  • 0.55 - Más permisivo (menos falsos negativos)")
    print("="*40)
    
    try:
        new_tol = input("Nueva tolerancia (0.30-0.70) [Enter para mantener]: ").strip()
        if new_tol == "":
            print("✓ Manteniendo tolerancia actual")
            return
            
        new_tol = float(new_tol)
        if 0.3 <= new_tol <= 0.7:
            TOLERANCE = new_tol
            CONFIDENCE_THRESHOLD = new_tol + 0.1
            print(f"✅ Tolerancia ajustada a {TOLERANCE}")
        else:
            print("✗ Valor fuera de rango (0.30-0.70)")
    except ValueError:
        print("✗ Valor inválido. Debe ser un número.")


# =============================
# CAMBIAR CÁMARA MANUALMENTE
# =============================
def change_camera():
    global CAM_INDEX
    print("\n" + "="*40)
    print("📹 CAMBIAR CÁMARA")
    print("="*40)
    print(f"Índice de cámara actual: {CAM_INDEX}")
    print("\nCámaras disponibles:")
    
    available = []
    for i in range(5):
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
        if cap.isOpened():
            ret, _ = cap.read()
            if ret:
                w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                print(f"  {i}: {w}x{h}")
                available.append(i)
            cap.release()
    
    if not available:
        print("✗ No se encontraron cámaras disponibles")
        return
    
    print("="*40)
    try:
        new_idx = int(input(f"Nuevo índice de cámara {available}: "))
        if new_idx in available:
            CAM_INDEX = new_idx
            print(f"✅ Cámara cambiada al índice {CAM_INDEX}")
        else:
            print("✗ Índice no válido")
    except ValueError:
        print("✗ Debe ingresar un número")


# =============================
# MENÚ PRINCIPAL
# =============================
def main_menu():
    print("\n" + "="*50)
    print("  🎭 SISTEMA DE RECONOCIMIENTO FACIAL")
    print("  📹 Compatible con iVCam")
    print("="*50)
    
    while True:
        print("\n" + "─"*50)
        print("MENÚ PRINCIPAL")
        print("─"*50)
        print("1 - 📸 Registrar nueva cara")
        print("2 - 🗑️  Eliminar cara registrada")
        print("3 - 📋 Listar caras registradas")
        print("4 - 🔍 Reconocer en tiempo real")
        print("5 - ⚙️  Ajustar sensibilidad")
        print("6 - 📹 Cambiar cámara")
        print("7 - 🎚️  Ajustar calidad de imagen")
        print("q - 🚪 Salir")
        print("─"*50)

        op = input("Elige una opción: ").strip().lower()
        
        if op == "1":
            name = input("\n👤 Nombre de la persona: ").strip()
            if name:
                register_face(name)
            else:
                print("✗ El nombre no puede estar vacío")
                
        elif op == "2":
            list_registered_faces()
            if known_faces:
                name = input("\n🗑️  Nombre a eliminar: ").strip()
                if name:
                    delete_face(name)
                    
        elif op == "3":
            list_registered_faces()
            
        elif op == "4":
            recognize_faces()
            
        elif op == "5":
            adjust_tolerance()
            
        elif op == "6":
            change_camera()
            
        elif op == "7":
            adjust_quality_settings()
            
        elif op == "q":
            print("\n" + "="*50)
            print("  👋 ¡Hasta luego!")
            print("="*50)
            break
            
        else:
            print("✗ Opción no válida. Intenta de nuevo.")


# =============================
# EJECUCIÓN
# =============================
if __name__ == "__main__":
    main_menu()