import numpy as np
import cv2
import argparse
import json
import os
from skimage.metrics import structural_similarity as ssim

from lib.img_func import stackImages, stackImagesVertically
from lib.resize_img import resize_img


"""
QT_QPA_PLATFORM=xcb python3 detection_v1.py res/videos/pl_drive_to_stop.mp4 result_v1
QT_QPA_PLATFORM=xcb python3 detection_v1.py res/videos/lp_cars_and_bimba.mp4 
QT_QPA_PLATFORM=xcb python3 detection_v1.py res/videos/pl_drive_to_stop.mp4 result_v1
QT_QPA_PLATFORM=xcb python3 detection_v1.py res/videos/pl_bimba_1.mp4 result_v1
QT_QPA_PLATFORM=xcb python3 detection_v1.py res/videos/lp_all.mp4 result_v1
QT_QPA_PLATFORM=xcb python3 detection_v1.py res/videos/human2.mp4 result_v1
"""


SHOW_PREVIEW = 0



class ObjectsConuter():
    def __init__(self):
        self.c_bimba = 0
        self.c_lp_auto = 0
        self.c_lp_truck = 0
        self.c_pl_auto = 0
        self.c_pl_truck = 0
        self.c_human = 0
        self.c_bike = 0




class ObjectDetected():
    def __init__(self, frame_to_pass: int = 3):
        self.frame_to_pass = frame_to_pass
        self.frame_at_detect = 0
        self.frames = 0
        self.sensor_active = False
        self.object_detected = False

    def detected(self, frame_at_detect: int):
        self.frame_at_detect = frame_at_detect
        self.object_detected = True


    def is_the_same_object(self, current_frame_count: int):
        if self.object_detected:
            if self.sensor_active:
                self.frames = current_frame_count - self.frame_at_detect
            elif not self.sensor_active and self.frames > self.frame_to_pass:
                self.object_detected = False







def compare_images(img: np.ndarray, bg: np.ndarray) -> float:
    score, _ = ssim(img, bg, full=True)
    return score




def detect_move_by_gauss(img: np.ndarray, bg: cv2.BackgroundSubtractorMOG2, y_min: int = 5, y_max: int = 45, min_area: int = 600, color: tuple = (0,255,0), draw: bool = False):
    # gauss
    fgMask = bg.apply(img)
    fgMask_cleaned = np.where((fgMask == 0) | (fgMask == 255), fgMask, 0).astype(np.uint8)
    img_blur = cv2.GaussianBlur(fgMask_cleaned, (7, 7), 0.6)
    img_erode = cv2.erode(img_blur, (11,11), iterations=3)

    # detection
    img_output = cv2.cvtColor(img_erode.copy(), cv2.COLOR_GRAY2BGR)
    contours, _ = cv2.findContours(img_erode, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    bbAndC = []

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue

        x, y, w, h = cv2.boundingRect(cnt)
        cx, cy = x + w // 2, y + h // 2
        # if y_min <= y <= y_max or y_min <= y + h <= y_max:

        bbAndC.append(((x, y), (x + w, y + h), (cx,cy)))

        if draw:
            cv2.circle(img_output, (cx,cy), 10, (0,255,255), -1)
            cv2.rectangle(img_output, (x, y), (x + w, y + h), color, 2)

    return img_output, bbAndC








def main():
    img_scaler = 50
    img_bg = cv2.imread('res/pictures/BACKGROUND.png')
    img_bg = resize_img(cv2.cvtColor(img_bg, cv2.COLOR_BGR2GRAY), img_scaler)

    parser = argparse.ArgumentParser(description='python3 detection_v1.py <video> <json filename>')
    parser.add_argument('video', type=str, help='path to video file')
    parser.add_argument('output_json', type=str, help='JSON filename (without .json)')
    args = parser.parse_args()

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        print("Nie udało się otworzyć pliku wideo.")
        exit()
    ret, first_frame = cap.read()
    first_frame = resize_img(first_frame,img_scaler)
    h,w,_ = first_frame.shape

    edge_top_upper_lane = int(w*0.05)
    edge_bottom_upper_lane = int(w*0.175)
    edge_top_bimba = int(w*0.15)
    edge_bottom_bimba = int(w*0.2)
    edge_top_lower_lane = int(w*0.185)
    edge_bottom_lower_lane = int(w*0.3)
    edge_top_human = int(w*0.33)
    edge_bottom_human = w


    xw_ = 10
    x1_ = 55
    x2_ = x1_ + xw_
    x3_ = 920
    x4_ = x3_ + xw_
    x5_ = 500
    x6_ = x5_ + 10

    daul = (((x3_,15),(x4_,42)), ((x3_,44),(x4_,60)), ((x3_,61),(x4_,80)), ((x3_,81),(x4_,100)), ((x3_,101),(x4_,119)))
    dab = (((x1_,0),(x2_,47)), ((x3_,0),(x4_,47)))
    dall = (((x1_,18),(x2_,50)), ((x1_,50),(x2_,78)), ((x1_,85),(x2_,110)))
    dah = (((x5_,75),(x6_,119)), ((x5_,120),(x6_,159)), ((x5_,160),(x6_,185)), ((x5_,5),(x6_,45)))

    img_bg_upper_lane = img_bg[edge_top_upper_lane:edge_bottom_upper_lane, :]
    img_bg_bimba =      img_bg[edge_top_bimba:edge_bottom_bimba, :]
    img_bg_lower_lane = img_bg[edge_top_lower_lane:edge_bottom_lower_lane, :]
    img_bg_human =      img_bg[edge_top_human:edge_bottom_human, :]
    
    bg1 = cv2.createBackgroundSubtractorMOG2()
    bg2 = cv2.createBackgroundSubtractorMOG2()
    bg3 = cv2.createBackgroundSubtractorMOG2()
    bg4 = cv2.createBackgroundSubtractorMOG2()  # na obszar z ludźmi



    # print('=================== LOOP ===================')
    frame_bimba = 0
    added_bimba = False
    bimba_na_obrazie = False

    skip_next_frame = False

    truck_ll_1 = ObjectDetected()
    auto_ll_1 = ObjectDetected()
    auto_ll_2 = ObjectDetected()
    auto_ll_3 = ObjectDetected()
    truck_ul_1 = ObjectDetected(frame_to_pass=50)
    auto_ul_1 = ObjectDetected()
    human = ObjectDetected(frame_to_pass=3)
    bike = ObjectDetected()


    frame_count = 0
    counter = ObjectsConuter()
    while True:
        ret, frame = cap.read()
        if ret == True:
            frame_count += 1
            frame = resize_img(frame,img_scaler)

            img_area_upper_lane_ =  frame[edge_top_upper_lane:edge_bottom_upper_lane, :]
            img_area_bimba_ =       frame[edge_top_bimba:edge_bottom_bimba, :]
            img_area_lower_lane_ =  frame[edge_top_lower_lane:edge_bottom_lower_lane, :]
            img_area_human_ =       frame[edge_top_human:edge_bottom_human, :]

            truck_ll_1.is_the_same_object(frame_count)
            auto_ll_1.is_the_same_object(frame_count)
            auto_ll_2.is_the_same_object(frame_count)
            auto_ll_3.is_the_same_object(frame_count)
            truck_ul_1.is_the_same_object(frame_count)
            auto_ul_1.is_the_same_object(frame_count)
            human.is_the_same_object(frame_count)
            bike.is_the_same_object(frame_count)


            ###
            ### Compare images skimages
            ###
            comp_ul = [0] * len(daul)
            for k, ((x1, y1), (x2, y2)) in enumerate(daul):
                comp_ul[k] = compare_images(cv2.cvtColor(img_area_upper_lane_[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY), img_bg_upper_lane[y1:y2, x1:x2])

            comp_ll = [0] * len(dall)
            for k, ((x1, y1), (x2, y2)) in enumerate(dall):
                comp_ll[k] = compare_images(cv2.cvtColor(img_area_lower_lane_[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY), img_bg_lower_lane[y1:y2, x1:x2])

            comp_b = [0] * len(dab)
            for k, ((x1, y1), (x2, y2)) in enumerate(dab):
                comp_b[k] = compare_images(cv2.cvtColor(img_area_bimba_[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY), img_bg_bimba[y1:y2, x1:x2])

            comp_h = [0] * len(dah)
            for k, ((x1, y1), (x2, y2)) in enumerate(dah):
                comp_h[k] = compare_images(cv2.cvtColor(img_area_human_[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY), img_bg_human[y1:y2, x1:x2])



            ###
            ### Gauss
            ###
            img_g_ul, bbAndC_ul = detect_move_by_gauss(img_area_upper_lane_, bg1, y_min=5, y_max=110, min_area=800, draw=True)
            img_g_b,  bbAndC_b  = detect_move_by_gauss(img_area_bimba_, bg2, color=(255,0,255), y_min=0, y_max=40, min_area=1000, draw=True)
            img_g_ll, bbAndC_ll = detect_move_by_gauss(img_area_lower_lane_, bg3, color=(255,0,0), y_min=10, y_max=120, min_area=1000, draw=True)
            img_g_h, bbAndC_h    = detect_move_by_gauss(img_area_human_, bg4, color=(0,255,255), min_area=800, draw=True)



            ###
            ### Recognize objects
            ### Bimba
            ###
            result_bimba = 0.0
            if comp_b[0] < 0.4:
                tolerance = 15 * 5
                matched_cx = []

                for _, _, c1 in bbAndC_ul:
                    for _, _, c2 in bbAndC_b:
                        if (abs(c1[0] - c2[0]) <= tolerance
                            and not truck_ll_1.object_detected):
                            matched_cx.append(c2[0])

                if len(matched_cx) < 2:
                    result_bimba =  0
                else:
                    result_bimba =  abs(max(matched_cx) - min(matched_cx))
                    if result_bimba > 350:
                        if frame_bimba == 0:
                            frame_bimba = frame_count
                        if frame_bimba != 0 and (frame_count - frame_bimba > 18) and not added_bimba:
                            # print(f'BIMBA JEDZIE --> {round(result_bimba, 3)}')
                            counter.c_bimba += 1
                            added_bimba = True

            elif comp_b[0] > 0.85 and added_bimba:
                added_bimba = False
                frame_bimba = 0

            bimba_z_prawej = False
            if comp_b[1] < 0.4:
                tolerance = 15 * 10
                for xy1, _, c1 in bbAndC_ul:
                    for xy2, _, c2 in bbAndC_b:
                        if (abs(c1[0] - c2[0]) <= tolerance):
                            if xy2[0] > 820:
                                bimba_z_prawej = True

            bimba_na_obrazie = result_bimba > 150 or bimba_z_prawej



            ###
            ### Recognize objects
            ### Pojazdy na pasie dolnym
            ###
            truck_ll_1.sensor_active = comp_ll[0] < 0.4 and comp_ll[1] < 0.4 and comp_ll[2] < 0.4
            auto_ll_1.sensor_active = comp_ll[0] < 0.4 and comp_ll[1] < 0.4 and comp_ll[2] > 0.4 # wyższy pas
            auto_ll_2.sensor_active = comp_ll[0] > 0.4 and comp_ll[1] < 0.4 and comp_ll[2] < 0.4 # niższy pas
            auto_ll_3.sensor_active = comp_ll[0] < 0.4 and comp_ll[1] < 0.4 and comp_ll[2] < 0.4 # tylko środek (mały)

            if comp_ll[0] < 0.4 or comp_ll[1] < 0.4 or comp_ll[2] < 0.4:
                for xy, xwyh, c in bbAndC_ll:
                    if 25 < c[0] < 155:
                        
                        if truck_ll_1.sensor_active: # truck detect
                            if xwyh[0] - xy[0] > 150 and (45 < c[1] < 65):
                                if not truck_ll_1.object_detected:
                                    truck_ll_1.detected(frame_count)
                                    counter.c_lp_truck += 1
                                    # print(f'truck lower conuter = {counter.c_lp_truck}')

                        if auto_ll_1.sensor_active:
                            if xwyh[0] - xy[0] > 120 and (35 < c[1] < 65):
                                if not auto_ll_1.object_detected:
                                    auto_ll_1.detected(frame_count)
                                    counter.c_lp_auto += 1
                                    # print(f'auto lower conuter 1 = {counter.c_lp_auto}')

                        if auto_ll_2.sensor_active:
                            if xwyh[0] - xy[0] > 120 and (70 < c[1] < 90):
                                if not auto_ll_2.object_detected:
                                    auto_ll_2.detected(frame_count)
                                    counter.c_lp_auto += 1
                                    # print(f'auto lower conuter 2 = {counter.c_lp_auto}')

                        if auto_ll_3.sensor_active:
                            if xwyh[0] - xy[0] > 100 and (50 < c[1] < 80):
                                if not auto_ll_3.object_detected:
                                    auto_ll_3.detected(frame_count)
                                    counter.c_lp_auto += 1
                                    # print(f'auto lower conuter 3 = {counter.c_lp_auto}')



            ###
            ### Recognize objects
            ### Pojazdy na pasie górnym
            ### 
            truck_ul_1.sensor_active = comp_ul[0] < 0.4 and comp_ul[1] < 0.4

            auto_ul_1.sensor_active = False
            if sum(x < 0.4 for x in comp_ul) > 0:
                for xy, xwyh, c in bbAndC_ul:
                    if 880 < c[0] < 950:
                
                        if truck_ul_1.sensor_active:
                            if xwyh[0] - xy[0] > 80 and (25 < c[1] < 55):
                                if not truck_ul_1.object_detected:
                                    truck_ul_1.detected(frame_count)
                                    counter.c_pl_truck += 1
                                    # print(f'truck upper conuter = {counter.c_pl_truck}')

                        if not bimba_na_obrazie and (c[1] < 70 and truck_ul_1.sensor_active):
                            skip_next_frame = True
                            continue
                        if skip_next_frame:
                            skip_next_frame = False
                            continue

                        if not bimba_na_obrazie:
                            auto_ul_1.sensor_active = 30 < c[1] < 100
                            if auto_ul_1.sensor_active and not auto_ul_1.object_detected:
                                auto_ul_1.detected(frame_count)
                                counter.c_pl_auto += 1
                                # print(f'auto upper conuter = {counter.c_pl_auto}')


            ###
            ### Recognize objects
            ### Ludzie i rowery
            ###           
            human.sensor_active = sum(x < 0.4 for x in comp_h[:-1]) > 0
            if human.sensor_active and not human.object_detected:
                human.detected(frame_count)
                counter.c_human += 1
                # print(f'human detected: {round(comp_h[0],3)}, {round(comp_h[1],3)}, {round(comp_h[2],3)}')



            bike.sensor_active = comp_h[-1] < 0.4 
            if bike.sensor_active and not bike.object_detected:
                bike.detected(frame_count)
                counter.c_bike += 1
                # print('bike detected')




            ##################
            ###
            ### Images to show
            ###
            img_aup_draw = img_area_upper_lane_.copy()
            img_ab_draw = img_area_bimba_.copy()
            img_aul_draw = img_area_lower_lane_.copy()
            img_ah_draw = img_area_human_.copy()
            if 1:
                for k, ((x1, y1), (x2, y2)) in enumerate(daul):
                    if k % 2 == 0:
                        c = (255,255,255)
                    else:
                        c = (0,0,0)
                    cv2.rectangle(img_aup_draw, (x1,y1), (x2,y2), c, 2)
                    if comp_ul[k] < 0.2:
                        cv2.rectangle(img_aup_draw, (x1,y1), (x2,y2), c, -1)


                for k, ((x1, y1), (x2, y2)) in enumerate(dall):
                    if k % 2 == 0:
                        c = (255,255,255)
                    else:
                        c = (0,0,0)
                    cv2.rectangle(img_aul_draw, (x1,y1), (x2,y2), c, 2)
                    if comp_ll[k] < 0.2:
                        cv2.rectangle(img_aul_draw, (x1,y1), (x2,y2), c, -1)


                for k, ((x1, y1), (x2, y2)) in enumerate(dab):
                    if k % 2 == 0:
                        c = (255,255,255)
                    else:
                        c = (0,0,0)
                    cv2.rectangle(img_ab_draw, (x1,y1), (x2,y2), c, 2)
                    if comp_b[k] < 0.4:
                        cv2.rectangle(img_ab_draw, (x1,y1), (x2,y2), c, -1)

                for k, ((x1, y1), (x2, y2)) in enumerate(dah):
                    if k % 2 == 0:
                        c = (255,255,255)
                    else:
                        c = (0,0,0)
                    cv2.rectangle(img_ah_draw, (x1,y1), (x2,y2), c, 2)
                    if comp_h[k] < 0.4:
                        cv2.rectangle(img_ah_draw, (x1,y1), (x2,y2), c, -1)





            if SHOW_PREVIEW:
                cv2.imshow('compare areas', stackImagesVertically((img_aup_draw, img_ab_draw, img_aul_draw)))
                cv2.imshow('compare areas2', stackImagesVertically((img_g_ul, img_g_b, img_g_ll)))
                cv2.imshow('gauss detection', stackImagesVertically((img_g_h, img_ah_draw)))


            
            k = cv2.waitKey(1) & 0xff
            if k == 27:
                break
        else:
            what_next = ('exit', 'pause', 'loop')
            choise = what_next[0]

            if choise == what_next[0]:
                save_results_to_json(counter, args.video, args.output_json)
                break
            elif choise == what_next[1]:
                k = cv2.waitKey(30) & 0xff
                if k == 27:
                    break
            elif choise == what_next[2]:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # Restart filmu
            else:
                break







def save_results_to_json(counter: ObjectsConuter, video_path: str, filename: str = "results"):
    # Pobierz nazwę pliku wideo bez rozszerzenia
    video_name = os.path.splitext(os.path.basename(video_path))[0]
    sequence_key = f"{video_name}_mtx"

    # Przygotuj dane w formacie JSON
    data = {
        sequence_key: {
            "liczba_samochodow_osobowych_z_prawej_na_lewa": counter.c_pl_auto,
            "liczba_samochodow_osobowych_z_lewej_na_prawa": counter.c_lp_auto,
            "liczba_samochodow_ciezarowych_autobusow_z_prawej_na_lewa": counter.c_pl_truck,
            "liczba_samochodow_ciezarowych_autobusow_z_lewej_na_prawa": counter.c_lp_truck,
            "liczba_tramwajow": counter.c_bimba,
            "liczba_pieszych": counter.c_human,
            "liczba_rowerzystow": counter.c_bike
        }
    }

    # Wczytaj istniejące dane z pliku (jeśli istnieje)
    output_file = filename + ".json"
    if os.path.exists(output_file):
        with open(output_file, "r") as file:
            try:
                existing_data = json.load(file)
            except json.JSONDecodeError:
                existing_data = {}
    else:
        existing_data = {}

    # Dodaj nowe dane do istniejących
    existing_data.update(data)

    # Zapisz dane do pliku JSON
    with open(output_file, "w") as file:
        json.dump(existing_data, file, indent=4, ensure_ascii=False)

    print(f"Wyniki zapisano do pliku: {output_file}")



if __name__ == '__main__':
    main()
    cv2.destroyAllWindows()
