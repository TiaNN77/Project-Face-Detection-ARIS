import cv2
import numpy as np
import os
from mtcnn.mtcnn import MTCNN
from keras_facenet import FaceNet
from PIL import Image
import serial
import time

# --- Global variables ---
DATABASE_PATH = "C:/face_data1/labeled/"
ARDUINO_PORT = "COM6"
BAUD_RATE = 9600
REGISTERED_NAMES = ["Theeraphat", "Saranphat", "Voramet"]
embedder = FaceNet()
detector = MTCNN()
face_embeddings = {}
camera_id = 0

# Initialize Arduino serial communication
try:
    arduino = serial.Serial(ARDUINO_PORT, BAUD_RATE, timeout=1)
    print(f"Connected to Arduino on port {ARDUINO_PORT}")
except serial.SerialException as e:
    print(f"Error: Could not connect to Arduino on port {ARDUINO_PORT}. Please check the port and cable.")
    arduino = None

# Variables for controlling Arduino commands
last_start_time = 0
start_cooldown_time = 5  # 5 seconds
is_waiting_to_send_start = False
start_wait_time = 2      # 2 seconds
found_face_time = 0

# --- Core Recognition Functions ---
def load_face_data():
    """Load face embeddings from saved images."""
    global face_embeddings
    face_embeddings.clear()
    for name in os.listdir(DATABASE_PATH):
        person_dir = os.path.join(DATABASE_PATH, name)
        if os.path.isdir(person_dir):
            embeddings = []
            for filename in os.listdir(person_dir):
                filepath = os.path.join(person_dir, filename)
                try:
                    img = Image.open(filepath).convert('RGB').resize((160, 160))
                    face_array = np.asarray(img)
                    embedding = embedder.embeddings([face_array])[0]
                    embeddings.append(embedding)
                except Exception as e:
                    print(f"Error loading image {filepath}: {e}")
            if embeddings:
                face_embeddings[name] = np.mean(embeddings, axis=0)
    print("Face data loaded successfully.")

def get_face_embedding(frame):
    """Detect a face and return its embedding."""
    faces = detector.detect_faces(frame)
    if not faces:
        return None, None

    largest_face = max(faces, key=lambda f: f['box'][2] * f['box'][3])
    x, y, width, height = largest_face['box']
    face_roi = frame[y:y + height, x:x + width]
    image = Image.fromarray(face_roi)
    image = image.resize((160, 160))
    face_array = np.asarray(image)
    embedding = embedder.embeddings([face_array])[0]

    return embedding, (x, y, width, height)

def capture_faces_for_training():
    """Capture and save face images for a new person."""
    name = input("Enter the name of the person: ")
    person_dir = os.path.join(DATABASE_PATH, name)
    os.makedirs(person_dir, exist_ok=True)

    cap = cv2.VideoCapture(camera_id)
    if not cap.isOpened():
        print("Error: Could not open camera.")
        return

    count = 0
    while count < 100:
        ret, frame = cap.read()
        if not ret:
            break

        faces = detector.detect_faces(frame)
        if faces:
            x, y, width, height = faces[0]['box']
            cv2.rectangle(frame, (x, y), (x + width, y + height), (255, 0, 0), 2)
            face_roi = frame[y:y + height, x:x + width]
            filepath = os.path.join(person_dir, f"{name}_{count}.jpg")
            cv2.imwrite(filepath, face_roi)
            count += 1
            print(f"Captured image {count}/100 for {name}")

        cv2.putText(frame, f"Capturing: {name} ({count}/100)", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.imshow("Capture Faces", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("Capture finished. Reloading face data...")
    load_face_data()

def recognize_faces():
    """
    Real-time face recognition from a webcam with Arduino control.
    """
    global last_start_time, is_waiting_to_send_start, found_face_time
    
    load_face_data()
    if not face_embeddings:
        print("No face data available. Please capture faces first (Option 1).")
        return

    cap = cv2.VideoCapture(camera_id)
    if not cap.isOpened():
        print("Error: Could not open camera.")
        return
        
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 160)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 120)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        embedding, bbox = get_face_embedding(rgb_frame)
        name_recognized = "Unknown"
        
        recognized_person_found = False
        
        if embedding is not None:
            min_distance = float('inf')
            for name, known_embedding in face_embeddings.items():
                distance = np.linalg.norm(embedding - known_embedding)
                if distance < min_distance:
                    min_distance = distance
                    name_recognized = name

            threshold = 0.65
            if min_distance > threshold:
                name_recognized = "Unknown/FAKE"
            
            if name_recognized in REGISTERED_NAMES:
                recognized_person_found = True

            x, y, w, h = bbox
            color = (0, 0, 255) if name_recognized in ["Unknown/FAKE"] else (0, 255, 0)
            
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv2.putText(frame, f"{name_recognized}", (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
        
        # --- Arduino Communication ---
        if arduino:
            if recognized_person_found:
                if not is_waiting_to_send_start:
                    if time.time() - last_start_time > start_cooldown_time:
                        found_face_time = time.time()
                        is_waiting_to_send_start = True
                
                if is_waiting_to_send_start and (time.time() - found_face_time > start_wait_time):
                    arduino.write(b'START\n')
                    print("Sent: START")
                    last_start_time = time.time()
                    is_waiting_to_send_start = False
            else:
                arduino.write(b'STOP\n')
                print("Sent: STOP")
                is_waiting_to_send_start = False
        
        cv2.imshow("Face Recognition", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    if arduino:
        arduino.close()
    cap.release()
    cv2.destroyAllWindows()

def main_menu():
    """
    Main menu for the application.
    """
    while True:
        print("\n--- Face Recognition Menu ---")
        print("1. Scan and save a new face")
        print("2. Start real-time face recognition")
        print("3. Exit")
        choice = input("Enter your choice (1-3): ")

        if choice == '1':
            capture_faces_for_training()
        elif choice == '2':
            recognize_faces()
        elif choice == '3':
            print("Exiting program.")
            break
        else:
            print("Invalid choice. Please enter 1, 2, or 3.")

if __name__ == "__main__":
    main_menu()