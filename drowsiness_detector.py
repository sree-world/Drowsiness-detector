import time
import cv2
import mediapipe as mp
import numpy as np

# MediaPipe Face Mesh landmark indices (468/478-point topology)
LEFT_EYE = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]
MOUTH_OUTER = [61, 291, 0, 17, 269, 405, 314, 84]  # left, right, top, bottom + mid helpers

EAR_THRESHOLD = 0.22
MAR_THRESHOLD = 0.65
EYE_CLOSED_SECONDS = 1.5
YAWN_SECONDS = 1.2


def dist(p1, p2):
    return np.linalg.norm(p1 - p2)


def compute_ear(landmarks, indices, w, h):
    pts = np.array([(landmarks[i].x * w, landmarks[i].y * h) for i in indices], dtype=np.float32)
    # pts: [p1, p2, p3, p4, p5, p6] -> horizontal (p1, p4), vertical pairs (p2, p6) and (p3, p5)
    vertical_1 = dist(pts[1], pts[5])
    vertical_2 = dist(pts[2], pts[4])
    horizontal = dist(pts[0], pts[3]) + 1e-6
    return (vertical_1 + vertical_2) / (2.0 * horizontal)


def compute_mar(landmarks, w, h):
    left = np.array((landmarks[61].x * w, landmarks[61].y * h), dtype=np.float32)
    right = np.array((landmarks[291].x * w, landmarks[291].y * h), dtype=np.float32)
    top = np.array((landmarks[13].x * w, landmarks[13].y * h), dtype=np.float32)
    bottom = np.array((landmarks[14].x * w, landmarks[14].y * h), dtype=np.float32)
    horizontal = dist(left, right) + 1e-6
    return dist(top, bottom) / horizontal


def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam (index 0).")

    mp_face_mesh = mp.solutions.face_mesh
    eye_closed_start = None
    yawn_start = None

    with mp_face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as face_mesh:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            h, w, _ = frame.shape
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = face_mesh.process(rgb)

            status = "ALERT"
            color = (0, 200, 0)
            ear_val = 0.0
            mar_val = 0.0

            if results.multi_face_landmarks:
                lm = results.multi_face_landmarks[0].landmark
                left_ear = compute_ear(lm, LEFT_EYE, w, h)
                right_ear = compute_ear(lm, RIGHT_EYE, w, h)
                ear_val = (left_ear + right_ear) / 2.0
                mar_val = compute_mar(lm, w, h)

                now = time.monotonic()

                if ear_val < EAR_THRESHOLD:
                    if eye_closed_start is None:
                        eye_closed_start = now
                else:
                    eye_closed_start = None

                if mar_val > MAR_THRESHOLD:
                    if yawn_start is None:
                        yawn_start = now
                else:
                    yawn_start = None

                eyes_drowsy = eye_closed_start is not None and (now - eye_closed_start) >= EYE_CLOSED_SECONDS
                yawn_drowsy = yawn_start is not None and (now - yawn_start) >= YAWN_SECONDS

                if eyes_drowsy:
                    status = "DROWSY: EYES CLOSED"
                    color = (0, 0, 255)
                elif yawn_drowsy:
                    status = "FATIGUE: YAWNING"
                    color = (0, 140, 255)

            cv2.putText(frame, f"Status: {status}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
            cv2.putText(frame, f"EAR: {ear_val:.2f}  MAR: {mar_val:.2f}", (20, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

            cv2.imshow("Drowsiness Detector", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
