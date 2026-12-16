import cv2

video = cv2.VideoCapture(0) # use the webcam


while True:

    success, img  = video.read()

    if not success:
        break

    cv2.imshow('Video', img)
    cv2.waitKey(1)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break