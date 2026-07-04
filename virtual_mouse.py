import cv2
import mediapipe as mp
import pyautogui
import numpy as np
import time

# Safety setting - disable pyautogui fail-safe corners
pyautogui.FAILSAFE = False
pyautogui.PAUSE = 0


class VirtualMouse:
    def __init__(self):
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            max_num_hands=1,
            min_detection_confidence=0.85,
            min_tracking_confidence=0.8
        )
        self.mp_draw = mp.solutions.drawing_utils

        # Screen size
        self.screen_w, self.screen_h = pyautogui.size()

        # Camera frame size
        self.cam_w = 640
        self.cam_h = 480

        # Smoothing
        self.smooth = 5
        self.prev_x, self.prev_y = 0, 0
        self.curr_x, self.curr_y = 0, 0

        # Click detection
        self.click_threshold = 35
        self.last_click_time = 0
        self.click_delay = 0.3

        # State
        self.is_clicking = False
        self.is_right_clicking = False
        self.is_dragging = False
        self.gesture = "None"

        print("[VirtualMouse] Initialized!")
        print(f"[VirtualMouse] Screen: {self.screen_w}x{self.screen_h}")

    def find_distance(self, p1, p2):
        return np.sqrt((p2[0] - p1[0])**2 + (p2[1] - p1[1])**2)

    def get_landmarks(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        self.results = self.hands.process(rgb)
        lm_list = []

        if self.results.multi_hand_landmarks:
            for hand_lm in self.results.multi_hand_landmarks:
                self.mp_draw.draw_landmarks(
                    frame, hand_lm, self.mp_hands.HAND_CONNECTIONS,
                    self.mp_draw.DrawingSpec(color=(0, 255, 255), thickness=2, circle_radius=4),
                    self.mp_draw.DrawingSpec(color=(0, 128, 255), thickness=2)
                )
                for id, lm in enumerate(hand_lm.landmark):
                    h, w, _ = frame.shape
                    lm_list.append((int(lm.x * w), int(lm.y * h)))

        return lm_list

    def get_fingers_up(self, lm_list):
        tips = [4, 8, 12, 16, 20]
        fingers = []

        if len(lm_list) < 21:
            return fingers

        # Thumb
        if lm_list[4][0] < lm_list[3][0]:
            fingers.append(1)
        else:
            fingers.append(0)

        # Other fingers
        for tip in tips[1:]:
            if lm_list[tip][1] < lm_list[tip - 2][1]:
                fingers.append(1)
            else:
                fingers.append(0)

        return fingers

    def run(self):
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.cam_w)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.cam_h)

        print("\n🖱️ Virtual Mouse Running!")
        print("Controls:")
        print("  ☝  Index finger only  = Move cursor")
        print("  🤏 Pinch (index+thumb) = Left Click")
        print("  ✌️  Index+Middle up    = Right Click")
        print("  👊 Fist               = Drag")
        print("  Q                     = Quit\n")

        # Reduction area (avoid edges)
        frame_reduce = 80

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            h, w, _ = frame.shape

            # Draw boundary box
            cv2.rectangle(frame,
                          (frame_reduce, frame_reduce),
                          (w - frame_reduce, h - frame_reduce),
                          (0, 255, 255), 2)

            lm_list = self.get_landmarks(frame)

            if len(lm_list) >= 21:
                fingers = self.get_fingers_up(lm_list)

                # Key points
                index_tip = lm_list[8]
                middle_tip = lm_list[12]
                thumb_tip = lm_list[4]
                ring_tip = lm_list[16]
                pinky_tip = lm_list[20]

                # ── MOVE MODE: Only index finger up ──
                if fingers == [0, 1, 0, 0, 0]:
                    self.gesture = "Moving 🖱️"

                    # Map finger position to screen
                    x = np.interp(index_tip[0],
                                  (frame_reduce, w - frame_reduce),
                                  (0, self.screen_w))
                    y = np.interp(index_tip[1],
                                  (frame_reduce, h - frame_reduce),
                                  (0, self.screen_h))

                    # Smooth movement
                    self.curr_x = self.prev_x + (x - self.prev_x) / self.smooth
                    self.curr_y = self.prev_y + (y - self.prev_y) / self.smooth

                    pyautogui.moveTo(self.curr_x, self.curr_y)
                    self.prev_x, self.prev_y = self.curr_x, self.curr_y

                    # Draw circle on index tip
                    cv2.circle(frame, index_tip, 12, (0, 255, 0), cv2.FILLED)

                # ── LEFT CLICK: Index + Middle up, check pinch ──
                elif fingers[1] == 1 and fingers[2] == 1 and fingers[3] == 0:
                    dist = self.find_distance(index_tip, middle_tip)

                    if dist < self.click_threshold:
                        current_time = time.time()
                        if current_time - self.last_click_time > self.click_delay:
                            pyautogui.click()
                            self.last_click_time = current_time
                            self.gesture = "Left Click 👆"
                            cv2.circle(frame, index_tip, 15, (0, 255, 0), cv2.FILLED)
                            cv2.circle(frame, middle_tip, 15, (0, 255, 0), cv2.FILLED)
                    else:
                        self.gesture = "Right Click ✌️"
                        # Right click when fingers spread
                        current_time = time.time()
                        if dist > 60 and current_time - self.last_click_time > self.click_delay:
                            pyautogui.rightClick()
                            self.last_click_time = current_time
                            self.gesture = "Right Click! ✌️"

                # ── SCROLL UP: Three fingers up ──
                elif fingers == [0, 1, 1, 1, 0]:
                    self.gesture = "Scroll Up ⬆️"
                    pyautogui.scroll(3)
                    time.sleep(0.1)

                # ── SCROLL DOWN: Pinky + Index ──
                elif fingers == [0, 1, 0, 0, 1]:
                    self.gesture = "Scroll Down ⬇️"
                    pyautogui.scroll(-3)
                    time.sleep(0.1)

                # ── DRAG: Fist ──
                elif fingers == [0, 0, 0, 0, 0]:
                    self.gesture = "Drag ✊"
                    if not self.is_dragging:
                        pyautogui.mouseDown()
                        self.is_dragging = True
                else:
                    self.gesture = "Idle 🤚"
                    if self.is_dragging:
                        pyautogui.mouseUp()
                        self.is_dragging = False

            else:
                self.gesture = "No Hand"
                if self.is_dragging:
                    pyautogui.mouseUp()
                    self.is_dragging = False

            # ── UI Panel ──
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (300, 160), (20, 20, 20), -1)
            cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

            cv2.putText(frame, "VIRTUAL MOUSE", (10, 30),
                        cv2.FONT_HERSHEY_DUPLEX, 0.8, (0, 255, 255), 2)
            cv2.putText(frame, f"Gesture: {self.gesture}", (10, 65),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 100), 2)
            cv2.putText(frame, f"Screen: {int(self.curr_x)}, {int(self.curr_y)}", (10, 95),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)
            cv2.putText(frame, "Q = Quit", (10, 125),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)

            # Gesture guide bottom
            guide = [
                "☝ Index = Move",
                "✌ 2 fingers = Click",
                "3 fingers = Scroll Up",
                "✊ Fist = Drag",
            ]
            gy = h - 90
            for g in guide:
                cv2.putText(frame, g, (10, gy),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 180, 180), 1)
                gy += 20

            cv2.imshow("🖱️ Virtual Mouse", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()
        print("Virtual Mouse stopped.")


if __name__ == "__main__":
    vm = VirtualMouse()
    vm.run()