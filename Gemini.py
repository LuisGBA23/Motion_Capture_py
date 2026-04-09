import cv2

# 1. Cargar el clasificador preentrenado de rostros
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# 2. Iniciar la captura de video (0 suele ser la cámara integrada)
cap = cv2.VideoCapture(0)

print("Presiona 'q' para salir.")

while True:
    # Leer el frame actual de la cámara
    ret, frame = cap.read()
    if not ret:
        break

    # Convertir a escala de grises (mejora el rendimiento de la detección)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # 3. Detectar rostros
    # scaleFactor: compensa que algunos rostros se vean más grandes por estar cerca
    # minNeighbors: cuántos cuadros vecinos debe tener un objeto para ser un rostro
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))

    # 4. Dibujar rectángulos sobre los rostros detectados
    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(frame, 'Rostro Detectado', (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    # Mostrar el resultado en una ventana
    cv2.imshow('Deteccion de Rostros - Presiona Q para salir', frame)

    # Salir si se presiona la tecla 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# 5. Liberar recursos
cap.release()
cv2.destroyAllWindows()