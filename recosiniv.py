import cv2
import face_recognition
import os
import pickle
import numpy as np
from threading import Thread
from queue import Queue

# =============================
# CONFIGURACIÓN GLOBAL OPTIMIZADA
# =============================
DATA_DIR = "faces"
if not os.path.exists(DATA_DIR):
    os.makedirs(DATA_DIR)

ENCODINGS_FILE = os.path.join(DATA_DIR, "encodings.pkl")

# Parámetros optimizados para velocidad
TOLERANCE = 0.45
MIN_SAMPLES = 2  # OPTIMIZADO: Reducido de 3 a 2
CONFIDENCE_THRESHOLD = 0.55

# Parámetros de calidad
BLUR_THRESHOLD = 50
MIN_BRIGHTNESS = 30
MAX_BRIGHTNESS = 230
MIN_FACE_SIZE = 60

# Parámetros de rendimiento
FRAME_SKIP = 2  # NUEVO: Procesar cada 3 frames (0, 1, 2 = cada 3)
RESIZE_SCALE = 0.25  # OPTIMIZADO: Reducido de 0.5 a 0.25


# =============================
# CLASE DE STREAMING OPTIMIZADA
# =============================
class WebcamStream:
    """Captura frames en un thread separado para mejor rendimiento"""
    def __init__(self, src=0):
        self.stream = cv2.VideoCapture(src, cv2.CAP_DSHOW)
        self.stream.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.stream.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.stream.set(cv2.CAP_PROP_FPS, 30)
        self.stream.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        
        (self.grabbed, self.frame) = self.stream.read()
        self.stopped = False
        self.q = Queue(maxsize=2)

    def start(self):
        Thread(target=self.update, args=(), daemon=True).start()
        return self

    def update(self):
        while not self.stopped:
            if not self.grabbed:
                self.stop()
            else:
                (self.grabbed, self.frame) = self.stream.read()

    def read(self):
        return self.frame

    def stop(self):
        self.stopped = True
        self.stream.release()


# =============================
# DETECCIÓN Y CONFIGURACIÓN DE CÁMARA
# =============================
def get_camera_index():
    """Detecta automáticamente el índice de la cámara disponible"""
    print("🔍 Buscando cámaras disponibles...")
    
    for i in range(10):
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
        if cap.isOpened():
            ret, frame = cap.read()
            if ret:
                backend_name = cap.getBackendName()
                width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
                height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
                
                print(f"  Índice {i}: Resolución {int(width)}x{int(height)} - Backend: {backend_name}")
                cap.release()
                
                if i >= 0:
                    print(f"✅ Usando cámara en índice {i}")
                    return i
            else:
                cap.release()
        else:
            cap.release()
    
    print(f"✅ Usando cámara en índice 0 por defecto")
    return 0


def configure_camera(cap):
    """Configura la cámara para mejor rendimiento"""
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    
    print(f"📹 Cámara configurada: {w}x{h} @ {fps}fps")
    return cap


CAM_INDEX = get_camera_index()


# =============================
# CARGAR / GUARDAR DATOS OPTIMIZADO
# =============================
if os.path.exists(ENCODINGS_FILE):
    with open(ENCODINGS_FILE, "rb") as f:
        known_faces = pickle.load(f)
else:
    known_faces = {}

# NUEVO: Cache de encodings como numpy array para comparaciones más rápidas
known_encodings_cache = None
known_names_cache = None

def rebuild_cache():
    """Reconstruye el cache de encodings como numpy arrays"""
    global known_encodings_cache, known_names_cache
    
    encodings_list = []
    names_list = []
    
    for name, encs in known_faces.items():
        for e in encs:
            encodings_list.append(e)
            names_list.append(name)
    
    if encodings_list:
        known_encodings_cache = np.array(encodings_list)
        known_names_cache = names_list
    else:
        known_encodings_cache = None
        known_names_cache = None
    
    print(f"🔄 Cache actualizado: {len(encodings_list)} encodings")

def save_encodings():
    with open(ENCODINGS_FILE, "wb") as f:
        pickle.dump(known_faces, f)
    rebuild_cache()


# Construir cache inicial
rebuild_cache()


# =============================
# FUNCIONES DE CALIDAD DE IMAGEN
# =============================
def calculate_face_quality(rgb, box):
    """Evalúa si la imagen de la cara tiene buena calidad"""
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

    laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    
    if laplacian_var < BLUR_THRESHOLD:
        return False, f"Imagen borrosa (nitidez: {laplacian_var:.0f}). Mantén quieta la cámara."

    return True, f"✓ Calidad OK (nitidez: {laplacian_var:.0f})"


# =============================
# REGISTRO DE NUEVAS CARAS
# =============================
def register_face(name):
    cap = cv2.VideoCapture(CAM_INDEX, cv2.CAP_DSHOW)
    cap = configure_camera(cap)
    
    if not cap.isOpened():
        print("❌ Error: No se pudo abrir la cámara")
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
            print("⚠️ Error al leer frame de la cámara")
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        boxes = face_recognition.face_locations(rgb, model="hog")

        info_text = f"Muestras: {len(captured_encodings)}/{samples_needed}"
        cv2.putText(frame, info_text, (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        
        cv2.putText(frame, "Presiona 'S' para capturar", (10, 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        if boxes:
            box = max(boxes, key=lambda b: (b[2]-b[0]) * (b[1]-b[3]))
            top, right, bottom, left = box
            quality_ok, msg = calculate_face_quality(rgb, box)
            color = (0, 255, 0) if quality_ok else (0, 0, 255)

            cv2.rectangle(frame, (left, top), (right, bottom), color, 3)
            cv2.putText(frame, msg, (left, bottom + 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        else:
            cv2.putText(frame, "No se detecta cara", (10, 90),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        cv2.imshow("Registro de Cara", frame)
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
                        
                        if len(captured_encodings) == 1 and samples_needed > 1:
                            print("  💡 Gira ligeramente la cabeza a la izquierda")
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
# RECONOCIMIENTO FACIAL OPTIMIZADO
# =============================
def recognize_faces():
    # OPTIMIZADO: Usar WebcamStream con threading
    vs = WebcamStream(src=CAM_INDEX).start()
    
    print("\n🟢 Modo reconocimiento activo (OPTIMIZADO)")
    print("   Presiona 'q' para salir")
    print(f"⚡ Optimizaciones activas:")
    print(f"   • Resolución procesamiento: {RESIZE_SCALE}x")
    print(f"   • Frames procesados: 1 de cada {FRAME_SKIP + 1}")
    print(f"   • Threading: Activado")
    print(f"   • Muestras por persona: {MIN_SAMPLES}")

    if known_encodings_cache is None:
        print("✗ No hay caras registradas. Registra al menos una cara primero.")
        vs.stop()
        return

    print(f"📊 Cargadas {len(known_faces)} personas con {len(known_encodings_cache)} muestras totales")

    frame_count = 0
    boxes = []
    encodings = []
    
    # Cache para distancias (evita recalcular)
    distance_cache = {}
    
    import time
    fps_start = time.time()
    fps_counter = 0
    current_fps = 0
    
    while True:
        frame = vs.read()
        if frame is None:
            print("⚠️ Error al leer frame de la cámara")
            break

        frame_count += 1
        fps_counter += 1

        # OPTIMIZADO: Procesar solo cada N frames
        if frame_count % (FRAME_SKIP + 1) == 0:
            # OPTIMIZADO: Reducir resolución más agresivamente
            small_frame = cv2.resize(frame, (0, 0), fx=RESIZE_SCALE, fy=RESIZE_SCALE)
            rgb = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
            
            boxes = face_recognition.face_locations(rgb, model="hog")
            encodings = face_recognition.face_encodings(rgb, boxes)
            
            # Escalar coordenadas de vuelta
            scale_factor = int(1 / RESIZE_SCALE)
            boxes = [(top*scale_factor, right*scale_factor, 
                     bottom*scale_factor, left*scale_factor) 
                    for (top, right, bottom, left) in boxes]

        # Calcular FPS cada segundo
        if time.time() - fps_start > 1.0:
            current_fps = fps_counter
            fps_counter = 0
            fps_start = time.time()

        # Dibujar resultados (esto se hace en cada frame para fluidez visual)
        for (top, right, bottom, left), encoding in zip(boxes, encodings):
            # OPTIMIZADO: Usar numpy array cacheado
            distances = face_recognition.face_distance(known_encodings_cache, encoding)
            best_idx = np.argmin(distances)
            best_dist = distances[best_idx]
            confidence = 1 - best_dist

            if best_dist <= CONFIDENCE_THRESHOLD:
                name = known_names_cache[best_idx]
                
                # OPTIMIZADO: Usar cache para person_distances
                cache_key = f"{name}_{hash(encoding.tobytes())}"
                if cache_key not in distance_cache:
                    person_distances = [d for d, n in zip(distances, known_names_cache) if n == name]
                    distance_cache[cache_key] = np.mean(person_distances)
                    # Limitar tamaño del cache
                    if len(distance_cache) > 100:
                        distance_cache.clear()
                
                avg_distance = distance_cache.get(cache_key, best_dist)
                
                if avg_distance <= CONFIDENCE_THRESHOLD:
                    color = (0, 255, 0)
                    label = f"{name} ({confidence*100:.0f}%)"
                else:
                    color = (0, 165, 255)
                    label = f"Dudoso ({confidence*100:.0f}%)"
            else:
                color = (0, 0, 255)
                label = f"Desconocido ({confidence*100:.0f}%)"

            cv2.rectangle(frame, (left, top), (right, bottom), color, 3)
            cv2.rectangle(frame, (left, bottom - 40), (right, bottom), color, cv2.FILLED)
            cv2.putText(frame, label, (left + 8, bottom - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        # Información optimizada en pantalla
        info = f"FPS: {current_fps} | Personas: {len(known_faces)}"
        cv2.putText(frame, info, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        cv2.putText(frame, "Presiona 'Q' para salir", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

        cv2.imshow("Reconocimiento Facial (Optimizado)", frame)
        
        if cv2.waitKey(1) & 0xFF in [ord('q'), ord('Q')]:
            break

    vs.stop()
    cv2.destroyAllWindows()
    print("\n✅ Reconocimiento detenido")


# =============================
# AJUSTE DE PARÁMETROS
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
    print("\n💡 Si la cámara siempre dice 'borrosa', reduce el umbral de nitidez")
    print("   Valores recomendados: 30-80")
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


def adjust_performance():
    global FRAME_SKIP, RESIZE_SCALE
    print("\n" + "="*50)
    print("⚡ AJUSTE DE RENDIMIENTO")
    print("="*50)
    print(f"Frame skip actual: {FRAME_SKIP} (procesa 1 de cada {FRAME_SKIP + 1})")
    print(f"Escala de resize: {RESIZE_SCALE}")
    print("\n💡 Valores recomendados:")
    print("   Frame skip: 1-3 (mayor = más rápido, menos fluido)")
    print("   Resize: 0.20-0.30 (menor = más rápido, menos preciso)")
    print("="*50)
    
    try:
        choice = input("\n¿Qué ajustar? (1=Frame skip, 2=Resize, Enter=Volver): ").strip()
        
        if choice == "1":
            new_skip = input(f"Nuevo frame skip [actual: {FRAME_SKIP}]: ").strip()
            if new_skip:
                FRAME_SKIP = int(new_skip)
                print(f"✅ Frame skip ajustado a {FRAME_SKIP}")
                
        elif choice == "2":
            new_scale = input(f"Nueva escala resize [actual: {RESIZE_SCALE}]: ").strip()
            if new_scale:
                RESIZE_SCALE = float(new_scale)
                print(f"✅ Escala resize ajustada a {RESIZE_SCALE}")
                
    except ValueError:
        print("✗ Valor inválido")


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
    print("  ⚡ VERSIÓN OPTIMIZADA")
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
        print("8 - ⚡ Ajustar rendimiento")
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
            
        elif op == "8":
            adjust_performance()
            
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