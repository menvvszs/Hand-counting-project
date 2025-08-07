# -*- coding: utf-8 -*-
import cv2
import numpy as np

cam = cv2.VideoCapture(0)

while True:
    ret, frame = cam.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1) 
    roi = frame[100:400, 100:400]

  
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (35, 35), 0)
    _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

 
    _,contours, _ = cv2.findContours(thresh, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    if contours:
        cnt = max(contours, key=cv2.contourArea) 

        # رسم خط أخضر حول اليد
        cv2.drawContours(roi, [cnt], -1, (0, 255, 0), 2)

   
        hull = cv2.convexHull(cnt, returnPoints=False)
        if hull is not None and len(hull) > 3:
            defects = cv2.convexityDefects(cnt, hull)
            if defects is not None:
                fingers = 0
                for i in range(defects.shape[0]):
                    s, e, f, d = defects[i, 0]
                    start = tuple(cnt[s][0])
                    end = tuple(cnt[e][0])
                    far = tuple(cnt[f][0])

              
                    a = np.linalg.norm(np.array(end) - np.array(start))
                    b = np.linalg.norm(np.array(far) - np.array(start))
                    c = np.linalg.norm(np.array(end) - np.array(far))
                    angle = np.arccos((b**2 + c**2 - a**2) / (2*b*c))

                    if angle <= np.pi / 2:
                        fingers += 1
                        cv2.circle(roi, far, 8, (255, 0, 0), -1)  

             
                cv2.putText(frame, "Fingers: " + str(fingers + 1), (10, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 255), 2)

    # رسم مستطيل منطقة اليد
    cv2.rectangle(frame, (100, 100), (400, 400), (255, 255, 255), 2)
    cv2.imshow("Camera", frame)
    cv2.imshow("Gray", gray)

    if cv2.waitKey(1)&0xFF == ord('q') :  # زر qللخروج
        break

cam.release()
cv2.destroyAllWindows()
