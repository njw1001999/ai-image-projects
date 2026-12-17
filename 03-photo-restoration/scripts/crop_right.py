import cv2, numpy as np
im = cv2.imread("demo_web/after.png")
h, w = im.shape[:2]
crop = im[int(0.35*h):int(0.95*h), int(0.80*w):w]
crop = cv2.resize(crop, (crop.shape[1]*2, crop.shape[0]*2), interpolation=cv2.INTER_NEAREST)
cv2.imwrite("demo_web/_crop_right.png", crop)
print(crop.shape)
# 同时给一张 8bit 放大 + 灰阶参考
g = cv2.cvtColor(im[int(0.35*h):int(0.95*h), int(0.80*w):w], cv2.COLOR_BGR2GRAY)
cv2.imwrite("demo_web/_crop_right_gray.png", g)