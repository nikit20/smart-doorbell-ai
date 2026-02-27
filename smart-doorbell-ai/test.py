import cv2
import numpy as np
import face_recognition
import os
from datetime import datetime

# Ensure the Training_images folder exists
path = 'Training_images'
if not os.path.exists(path):
    os.makedirs(path)
    print(f"Created folder: {path}")

# Ensure the data.csv file exists
attendance_file = 'data.csv'
if not os.path.exists(attendance_file):
    with open(attendance_file, 'w') as f:
        f.write('Name,Date,Time,Status,Camera Trigger Status,Camera Trigger Time,PIR Trigger Status,PIR Trigger Time,Honing Bell Trigger Status,Honing Bell Trigger Time,SMS Log Data,Log to Wearable,SOS Alert\n')  # CSV Header
    print(f"Created file: {attendance_file}")

images = []
classNames = []
myList = os.listdir(path)
print("Training images:", myList)
for cl in myList:
    curImg = cv2.imread(f'{path}/{cl}')
    if curImg is not None:  # Ensure the image is valid
        images.append(curImg)
        classNames.append(os.path.splitext(cl)[0])
print("Class names:", classNames)

def findEncodings(images):
    encodeList = []
    for img in images:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        encode = face_recognition.face_encodings(img)[0]
        encodeList.append(encode)
    return encodeList

def markAttendance(name, status="Recognized", camera_status="ON", pir_status="OFF", bell_status="OFF", sms_log="None", wearable_log="None", sos_alert="None"):
    now = datetime.now()
    dateString = now.strftime('%Y-%m-%d')
    timeString = now.strftime('%H:%M:%S')
    logEntry = f'{name},{dateString},{timeString},{status},{camera_status},{timeString},{pir_status},{timeString},{bell_status},{timeString},{sms_log},{wearable_log},{sos_alert}\n'
    
    with open(attendance_file, 'a') as f:  # Append mode
        f.write(logEntry)

encodeListKnown = findEncodings(images)
print('Encoding Complete')

cap = cv2.VideoCapture(0)

while True:
    success, img = cap.read()
    imgS = cv2.resize(img, (0, 0), None, 0.25, 0.25)
    imgS = cv2.cvtColor(imgS, cv2.COLOR_BGR2RGB)

    facesCurFrame = face_recognition.face_locations(imgS)
    encodesCurFrame = face_recognition.face_encodings(imgS, facesCurFrame)

    for encodeFace, faceLoc in zip(encodesCurFrame, facesCurFrame):
        matches = face_recognition.compare_faces(encodeListKnown, encodeFace)
        faceDis = face_recognition.face_distance(encodeListKnown, encodeFace)
        matchIndex = np.argmin(faceDis)

        if matches[matchIndex]:
            name = classNames[matchIndex].upper()
            y1, x2, y2, x1 = faceLoc
            y1, x2, y2, x1 = y1 * 4, x2 * 4, y2 * 4, x1 * 4
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.rectangle(img, (x1, y2 - 35), (x2, y2), (0, 255, 0), cv2.FILLED)
            cv2.putText(img, name, (x1 + 6, y2 - 6), cv2.FONT_HERSHEY_COMPLEX, 1, (255, 255, 255), 2)
            markAttendance(name)
        else:
            markAttendance("Unknown", status="Unrecognized")

    cv2.imshow('Webcam', img)
    cv2.waitKey(1)
