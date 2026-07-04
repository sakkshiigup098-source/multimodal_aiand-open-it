import cv2
import mediapipe as mp

class HandDetector:
    def __init__(self, max_hands=2, detection_confidence=0.7, tracking_confidence=0.7):
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            max_num_hands=max_hands,
            min_detection_confidence=detection_confidence,
            min_tracking_confidence=tracking_confidence
        )
        self.mp_draw = mp.solutions.drawing_utils
        self.tip_ids = [4, 8, 12, 16, 20]

    def find_hands(self, frame, draw=True):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        self.results = self.hands.process(rgb)
        if self.results.multi_hand_landmarks and draw:
            for hand_lm in self.results.multi_hand_landmarks:
                self.mp_draw.draw_landmarks(frame, hand_lm, self.mp_hands.HAND_CONNECTIONS)
        return frame

    def get_finger_count(self, frame):
        finger_count = 0
        gesture = "No Hand"
        if self.results.multi_hand_landmarks:
            for hand_lm in self.results.multi_hand_landmarks:
                lm_list = []
                for id, lm in enumerate(hand_lm.landmark):
                    h, w, _ = frame.shape
                    lm_list.append((int(lm.x * w), int(lm.y * h)))
                if len(lm_list) >= 21:
                    fingers = []
                    if lm_list[self.tip_ids[0]][0] < lm_list[self.tip_ids[0] - 1][0]:
                        fingers.append(1)
                    else:
                        fingers.append(0)
                    for i in range(1, 5):
                        if lm_list[self.tip_ids[i]][1] < lm_list[self.tip_ids[i] - 2][1]:
                            fingers.append(1)
                        else:
                            fingers.append(0)
                    finger_count = fingers.count(1)
                    gesture = self._classify_gesture(fingers)
        return finger_count, gesture

    def _classify_gesture(self, fingers):
        if fingers == [0, 0, 0, 0, 0]:
            return "Fist"
        elif fingers == [1, 1, 1, 1, 1]:
            return "Open Hand"
        elif fingers == [0, 1, 0, 0, 0]:
            return "Pointing"
        elif fingers == [0, 1, 1, 0, 0]:
            return "Peace"
        elif fingers == [1, 0, 0, 0, 0]:
            return "Thumbs Up"
        else:
            return f"{sum(fingers)} fingers"