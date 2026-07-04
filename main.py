import cv2
import time
import sys
import os

# Add current directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from hand_module import HandDetector
from face_module import FaceDetector
from voice_module import VoiceDetector


class MultimodalAISystem:
    def __init__(self):
        print("=" * 50)
        print("  🤖 Multimodal AI Detection System")
        print("=" * 50)
        print("Initializing modules...")

        self.hand_detector = HandDetector()
        self.face_detector = FaceDetector()
        self.voice_detector = VoiceDetector()

        self.cap = None
        self.fps = 0
        self.frame_count = 0
        self.start_time = time.time()
        self.recording = False
        self.video_writer = None
        self.screenshot_count = 0

        # Display settings
        self.show_hand = True
        self.show_face = True
        self.show_info = True

        print("✅ All modules initialized!")
        print("\nControls:")
        print("  Q     - Quit")
        print("  S     - Screenshot")
        print("  H     - Toggle Hand Detection")
        print("  F     - Toggle Face Detection")
        print("  I     - Toggle Info Panel")
        print("  R     - Toggle Recording")
        print("  Voice - Say 'stop', 'hello', 'screenshot', 'quit'")
        print("=" * 50)

    def start(self):
        # Try different camera indices
        for cam_index in [0, 1, 2]:
            self.cap = cv2.VideoCapture(cam_index)
            if self.cap.isOpened():
                print(f"✅ Camera {cam_index} opened successfully")
                break
        else:
            print("❌ No camera found! Please connect a webcam.")
            return

        time.sleep(1)

        # Start voice detection
        self.voice_detector.start_listening()

        print("\n🚀 System running! Press Q to quit.\n")

        while True:
            ret, frame = self.cap.read()
            if not ret:
                retry_count = 0
                while not ret and retry_count < 30:
                    ret, frame = self.cap.read()
                    retry_count += 1
                    time.sleep(0.1)
                if not ret:
                    print("❌ Camera read failed after retries!")
                    break

            frame = cv2.flip(frame, 1)
            self.frame_count += 1

            # Calculate FPS
            elapsed = time.time() - self.start_time
            if elapsed > 0:
                self.fps = self.frame_count / elapsed

            # ── Hand Detection ──
            finger_count = 0
            gesture = "No Hand"
            if self.show_hand:
                frame = self.hand_detector.find_hands(frame)
                finger_count, gesture = self.hand_detector.get_finger_count(frame)

            # ── Face Detection ──
            face_count = 0
            eye_status = "No Face"
            head_pose = "Unknown"
            if self.show_face:
                frame, face_count, _ = self.face_detector.find_faces(frame)
                eye_status, _ = self.face_detector.get_eye_status(frame)
                head_pose = self.face_detector.get_head_pose(frame)

            # ── Voice Detection ──
            voice_text = self.voice_detector.get_latest_text()
            voice_command = self.voice_detector.detect_command(voice_text)

            # Handle voice commands
            if voice_command:
                if "Quit" in voice_command:
                    break
                elif "Screenshot" in voice_command:
                    self._take_screenshot(frame)
                    self.voice_detector.clear_text()

            # ── Draw Info Panel ──
            if self.show_info:
                frame = self._draw_info_panel(
                    frame, finger_count, gesture,
                    face_count, eye_status, head_pose,
                    voice_text, voice_command
                )

            # ── Recording indicator ──
            if self.recording:
                if self.video_writer:
                    self.video_writer.write(frame)
                cv2.circle(frame, (30, 30), 12, (0, 0, 255), -1)
                cv2.putText(frame, "REC", (50, 38),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

            cv2.imshow("🤖 Multimodal AI System", frame)

            # ── Keyboard Controls ──
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == ord('Q'):
                print("\n👋 Quitting...")
                break
            elif key == ord('s') or key == ord('S'):
                self._take_screenshot(frame)
            elif key == ord('h') or key == ord('H'):
                self.show_hand = not self.show_hand
                print(f"Hand Detection: {'ON' if self.show_hand else 'OFF'}")
            elif key == ord('f') or key == ord('F'):
                self.show_face = not self.show_face
                print(f"Face Detection: {'ON' if self.show_face else 'OFF'}")
            elif key == ord('i') or key == ord('I'):
                self.show_info = not self.show_info
            elif key == ord('r') or key == ord('R'):
                self._toggle_recording(frame)

        self.cleanup()

    def _draw_info_panel(self, frame, finger_count, gesture,
                         face_count, eye_status, head_pose,
                         voice_text, voice_command):
        h, w = frame.shape[:2]

        overlay = frame.copy()
        panel_w = 320
        cv2.rectangle(overlay, (0, 0), (panel_w, h), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

        cv2.putText(frame, "AI DETECTION", (10, 35),
                    cv2.FONT_HERSHEY_DUPLEX, 0.8, (0, 200, 255), 2)
        cv2.line(frame, (10, 45), (panel_w - 10, 45), (0, 200, 255), 1)

        y = 75
        line_h = 32

        def put_label(label, value, color=(255, 255, 255)):
            nonlocal y
            cv2.putText(frame, label, (10, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)
            cv2.putText(frame, str(value), (10, y + 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)
            y += line_h + 8

        cv2.putText(frame, "✋ HAND", (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (100, 255, 100), 1)
        y += 22
        put_label("Fingers:", str(finger_count), (100, 255, 100))
        put_label("Gesture:", gesture, (100, 255, 100))

        cv2.line(frame, (10, y), (panel_w - 10, y), (60, 60, 60), 1)
        y += 15

        cv2.putText(frame, "😊 FACE", (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 180, 100), 1)
        y += 22
        put_label("Faces:", str(face_count), (255, 180, 100))
        put_label("Eyes:", eye_status, (255, 180, 100))
        put_label("Head:", head_pose, (255, 180, 100))

        cv2.line(frame, (10, y), (panel_w - 10, y), (60, 60, 60), 1)
        y += 15

        cv2.putText(frame, "🎙 VOICE", (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 100, 255), 1)
        y += 22

        display_text = voice_text[-20:] if len(voice_text) > 20 else voice_text
        put_label("Heard:", f'"{display_text}"' if display_text else "(listening...)", (200, 100, 255))
        put_label("Command:", voice_command or "None", (200, 100, 255))

        cv2.line(frame, (10, y), (panel_w - 10, y), (60, 60, 60), 1)
        y += 15

        cv2.putText(frame, "⚙ SYSTEM", (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (100, 200, 255), 1)
        y += 22
        put_label("FPS:", f"{self.fps:.1f}", (100, 200, 255))
        put_label("Frames:", str(self.frame_count), (100, 200, 255))

        status_y = h - 50
        modules = [
            ("HAND", self.show_hand),
            ("FACE", self.show_face),
            ("VOICE", self.voice_detector.available),
        ]
        x_start = 10
        for name, active in modules:
            color = (0, 255, 100) if active else (100, 100, 100)
            cv2.rectangle(frame, (x_start, status_y), (x_start + 70, status_y + 28), color, -1)
            cv2.putText(frame, name, (x_start + 5, status_y + 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2)
            x_start += 80

        hints = ["Q:Quit", "S:Shot", "H:Hand", "F:Face", "R:Rec"]
        hx = w - 200
        hy = h - 30
        for hint in hints:
            cv2.putText(frame, hint, (hx, hy),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (150, 150, 150), 1)
            hx += 90
            if hx > w - 10:
                hx = w - 200
                hy -= 18

        return frame

    def _take_screenshot(self, frame):
        self.screenshot_count += 1
        filename = f"screenshot_{self.screenshot_count:03d}.png"
        cv2.imwrite(filename, frame)
        print(f"📸 Screenshot saved: {filename}")

    def _toggle_recording(self, frame):
        if not self.recording:
            h, w = frame.shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            filename = f"recording_{int(time.time())}.mp4"
            self.video_writer = cv2.VideoWriter(filename, fourcc, 20, (w, h))
            self.recording = True
            print(f"🎥 Recording started: {filename}")
        else:
            self.recording = False
            if self.video_writer:
                self.video_writer.release()
                self.video_writer = None
            print("⏹ Recording stopped")

    def cleanup(self):
        print("Cleaning up...")
        self.voice_detector.stop_listening()
        if self.recording and self.video_writer:
            self.video_writer.release()
        if self.cap:
            self.cap.release()
        cv2.destroyAllWindows()
        print("✅ Done. Goodbye!")


if __name__ == "__main__":
    app = MultimodalAISystem()
    app.start()