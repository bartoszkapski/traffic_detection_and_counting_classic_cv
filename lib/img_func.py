import cv2
import numpy as np




### example:
# imgBlank = np.zeros_like(img)
# imgStack = stackImages(0.5, ([img, imgGray, imgBlur],
#                              [imgCanny, imgContour, imgBlank]))
# cv2.imshow("Stacked Images", imgStack)

def stackImages(scale: float, imgArray: list[list[np.ndarray]]) -> np.ndarray:
    rows = len(imgArray)
    cols = len(imgArray[0])
    rowsAvailable = isinstance(imgArray[0], list)
    width = imgArray[0][0].shape[1]
    height = imgArray[0][0].shape[0]
    if rowsAvailable:
        for x in range ( 0, rows):
            for y in range(0, cols):
                if imgArray[x][y].shape[:2] == imgArray[0][0].shape [:2]:
                    imgArray[x][y] = cv2.resize(imgArray[x][y], (0, 0), None, scale, scale)
                else:
                    imgArray[x][y] = cv2.resize(imgArray[x][y], (imgArray[0][0].shape[1], imgArray[0][0].shape[0]), None, scale, scale)
                if len(imgArray[x][y].shape) == 2: imgArray[x][y]= cv2.cvtColor( imgArray[x][y], cv2.COLOR_GRAY2BGR)
        imageBlank = np.zeros((height, width, 3), np.uint8)
        hor = [imageBlank]*rows
        hor_con = [imageBlank]*rows
        for x in range(0, rows):
            hor[x] = np.hstack(imgArray[x])
        ver = np.vstack(hor)
    else:
        for x in range(0, rows):
            if imgArray[x].shape[:2] == imgArray[0].shape[:2]:
                imgArray[x] = cv2.resize(imgArray[x], (0, 0), None, scale, scale)
            else:
                imgArray[x] = cv2.resize(imgArray[x], (imgArray[0].shape[1], imgArray[0].shape[0]), None,scale, scale)
            if len(imgArray[x].shape) == 2: imgArray[x] = cv2.cvtColor(imgArray[x], cv2.COLOR_GRAY2BGR)
        hor= np.hstack(imgArray)
        ver = hor
    return ver




### example
# stack = stackImagesVertically([img1, img2, img3])

def stackImagesVertically(imgList: list[np.ndarray]) -> np.ndarray:
    # Sprawdzenie, czy lista nie jest pusta
    if not imgList:
        raise ValueError("Lista obrazów jest pusta.")

    # Sprawdzenie, czy wszystkie obrazy mają tę samą szerokość
    width = imgList[0].shape[1]
    for img in imgList:
        if img.shape[1] != width:
            raise ValueError("Wszystkie obrazy muszą mieć tę samą szerokość.")

    # Konwersja obrazów do 3 kanałów jeśli są w skali szarości
    imgListColor = []
    for img in imgList:
        if len(img.shape) == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        imgListColor.append(img)

    # Tworzenie białej linii oddzielającej obrazy (2 piksele wysokości, ta sama szerokość, 3 kanały)
    separator = np.full((4, width, 3), 255, dtype=np.uint8)

    # Łączenie obrazów z separatorem pomiędzy nimi
    stacked = imgListColor[0]
    for img in imgListColor[1:]:
        stacked = np.vstack((stacked, separator, img))

    return stacked