import cv2
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
import numpy

face_cas = cv2.CascadeClassifier('haarcascade_frontalface_alt2.xml')

model = load_model('mask_recog.h5')

def face_mas_detect(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cas.detectMultiScale(gray, minNeighbors=4)
    for x,y,w,h in faces:
        face_frame = frame[y:y+h, x:x+w]
        # print(face_frame.shape)
    face_frame = cv2.cvtColor(face_frame, cv2.COLOR_BGR2RGB)
    face_frame = cv2.resize(face_frame, (224, 224))
    face_frame = face_frame.reshape(1, 224, 224, 3)
    # print(face_frame)
    face_frame = preprocess_input(face_frame)
    # print(face_frame)
    pred = model.predict(face_frame)[0]              #[0] for covert 2 dim to 1 dim
    # print(pred)
    with_mask, without_mask = pred
    labels = "Mask" if with_mask > without_mask else "No Mask"
    print(labels)
    cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 0, 225), 3)
    cv2.putText(frame, labels, (x,y), cv2.FONT_HERSHEY_COMPLEX, 2, (255, 0, 0), 2)
    return frame

img = cv2.imread('img3.jpg')
result = face_mas_detect(img)

cv2.imshow('Result', result)
cv2.waitKey()
cv2.destroyAllWindows()

cam = cv2.VideoCapture(1)
while True:
    suc, img = cam.read()
    
    gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_cas.detectMultiScale(gray_img)
    for x,y,w,h in faces:
        face_frame = img[y:y+h, x:x+w]
        face_frame = cv2.cvtColor(face_frame, cv2.COLOR_BGR2RGB)
        face_frame = cv2.resize(face_frame, (224, 224))
        face_frame = face_frame.reshape(1, 224, 224, 3)
        face_frame = preprocess_input(face_frame)
        pred = model.predict(face_frame)[0]
        with_mask, without_mask = pred
        labels = 'Mask' if with_mask > without_mask else 'No Mask'
    
        cv2.rectangle(img, (x, y), (x+w, y+h), (0, 0, 225), 3)
        cv2.putText(img, labels, (x,y), cv2.FONT_HERSHEY_COMPLEX, 2, (255, 0, 0), 2)
    
  
    cv2.imshow('webcam', img)
    
    if cv2.waitKey(1) & 0XFF == ord('q'):
        break
cam.release()
cv2.destroyAllWindows()
    