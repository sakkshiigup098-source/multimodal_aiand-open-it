import cv2
import mediapipe as mp
import numpy as np

class FaceDetector:
    def __init__(self, detection_confidence=0.7):
        self.mp_face = mp.solutions.face_detection
        self.mp_face_mesh = mp.solutions.face_mesh
        self.mp_draw = mp.solutions.drawing_utils
        self.face_detection = self.mp_face.FaceDetection(min_detection_confidence=detection_confidence)
        self.face_mesh = self.mp_face_mesh.FaceMesh(max_num_faces=5, refine_landmarks=True,
            min_detection_confidence=detection_confidence, min_tracking_confidence=0.5)
        self.LEFT_EYE = [362,382,381,380,374,373,390,249,263,466,388,387,386,385,384,398]
        self.RIGHT_EYE = [33,7,163,144,145,153,154,155,133,173,157,158,159,160,161,246]

    def find_faces(self, frame, draw=True):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        self.results = self.face_detection.process(rgb)
        self.mesh_results = self.face_mesh.process(rgb)
        face_count = 0
        face_boxes = []
        if self.results.detections:
            face_count = len(self.results.detections)
            for detection in self.results.detections:
                bbox = detection.location_data.relative_bounding_box
                h, w, _ = frame.shape
                x, y = int(bbox.xmin * w), int(bbox.ymin * h)
                bw, bh = int(bbox.width * w), int(bbox.height * h)
                face_boxes.append((x, y, bw, bh))
                if draw:
                    cv2.rectangle(frame, (x, y), (x+bw, y+bh), (0,255,0), 2)
                    cv2.putText(frame, f"Face {detection.score[0]:.2f}", (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)
        return frame, face_count, face_boxes

    def get_eye_status(self, frame):
        status = "No Face"
        blink_detected = False
        if self.mesh_results and self.mesh_results.multi_face_landmarks:
            for face_landmarks in self.mesh_results.multi_face_landmarks:
                h, w, _ = frame.shape
                landmarks = [(int(lm.x*w), int(lm.y*h)) for lm in face_landmarks.landmark]
                left_ear = self._eye_aspect_ratio(landmarks, self.LEFT_EYE[:6])
                right_ear = self._eye_aspect_ratio(landmarks, self.RIGHT_EYE[:6])
                avg_ear = (left_ear + right_ear) / 2.0
                if avg_ear < 0.25:
                    status = "Eyes Closed"
                    blink_detected = True
                else:
                    status = "Eyes Open"
        return status, blink_detected

    def _eye_aspect_ratio(self, landmarks, eye_indices):
        try:
            pts = [landmarks[i] for i in eye_indices if i < len(landmarks)]
            if len(pts) < 6:
                return 0.3
            A = np.linalg.norm(np.array(pts[1]) - np.array(pts[5]))
            B = np.linalg.norm(np.array(pts[2]) - np.array(pts[4]))
            C = np.linalg.norm(np.array(pts[0]) - np.array(pts[3]))
            return (A + B) / (2.0 * C) if C != 0 else 0.3
        except:
            return 0.3

    def get_head_pose(self, frame):
        pose = "Unknown"
        if self.mesh_results and self.mesh_results.multi_face_landmarks:
            for face_landmarks in self.mesh_results.multi_face_landmarks:
                nose = face_landmarks.landmark[1]
                left_eye = face_landmarks.landmark[33]
                right_eye = face_landmarks.landmark[263]
                center = (left_eye.x + right_eye.x) / 2
                if nose.x < center - 0.05:
                    pose = "Looking Left"
                elif nose.x > center + 0.05:
                    pose = "Looking Right"
                else:
                    pose = "Looking Forward"
        return pose