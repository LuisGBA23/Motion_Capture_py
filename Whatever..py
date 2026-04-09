import cv2 as cv
import numpy as np
print(cv.__version__)

print("OpenCV: ", cv.__version__)
img= np.zeros((120, 400, 3), dtype=np.uint8)
cv.putText(img, "OpenCV OK", (10, 80), cv.FONT_HERSHEY_SIMPLEX, 2, (255,255,255), 3)
cv.imshow("hello", img); cv.waitKey(0)
cv.imwrite("hello.png", img)