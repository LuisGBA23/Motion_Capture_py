import cv2 as cv 
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

base_options= python.BaseOptions(model_asset_path= "hand_landmarker.task")
options= vision.HandLandmarkerOptions(base_options= base_options, num_hands= 2)
hand_landmarker= vision.HandLandmarker.create_from_options(options)

cam= cv.VideoCapture(0)

while True: 
    success, img = cam.read()
    if not success: 
        break

    imgRGB= cv.cvtColor(img, cv.COLOR_BGR2RGB)
    mp_image= mp.Image(image_format= mp.ImageFormat.SRGB, data= imgRGB)
    results= hand_landmarker.detect(mp_image)

    if results.hand_landmarks:
        for hand_landmarks in results.hand_landmarks: 

            # Detectar puño cerrado
            # Las puntas de los dedos deben estar por debajo de los nudillos
            pulgar_punta = hand_landmarks[4].y
            muñeca = hand_landmarks[0].y

            indice_punta = hand_landmarks[8].y
            indice_base = hand_landmarks[5].y
            
            medio_punta = hand_landmarks[12].y
            medio_base = hand_landmarks[9].y
            
            anular_punta = hand_landmarks[16].y
            anular_base = hand_landmarks[13].y
            
            menique_punta = hand_landmarks[20].y
            menique_base = hand_landmarks[17].y
            
            # Si todas las puntas están por debajo de las bases, es un puño cerrado
            if (indice_punta > indice_base and 
                medio_punta > medio_base and 
                anular_punta > anular_base and 
                menique_punta > menique_base):
                cv.putText(img, "Mano cerrada", (10, 80), cv.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 3)
            
            vision.drawing_utils.draw_landmarks(img, hand_landmarks, connections= vision.HandLandmarksConnections.HAND_CONNECTIONS)

    cv.imshow("Manos - Presiona 'q' para salir", img)
    if cv.waitKey(1) & 0xFF == ord("q"):
        break

cam.release()
cv.destroyAllWindows()
hand_landmarker.close()