# ONNX Face Recognition Flask App

This is a simple face recognition application built using ONNX models.

## Stack

- Flask for the web app
- OpenCV for camera access and ONNX inference wrappers
- YuNet ONNX model for face detection
- SFace ONNX model for face recognition

## Flow

1. Start the live camera in the browser.
2. Register a user using the live camera frame.
3. Start detection using the same live camera.
4. When a watchlist or unauthorized user is detected, the system raises an alert and captures up to 3 images locally.
5. Door state is written to Firebase Realtime Database under `DOORLOCK/DOOR`.

## Run

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Open `http://127.0.0.1:5000` by default.

## Notes

- The application automatically downloads the required ONNX models into `models/` on first run.
- User embeddings are stored in `data/registry.json`.
- Registered snapshots are stored in `data/faces/`.
- Registration uses the live browser camera.
- Detection also uses the same live browser camera by sending frames to the Flask backend for ONNX inference.
- Put your Firebase service account in `key.json`.
- Realtime Database paths: `DOORLOCK/registered_users`, `DOORLOCK/detections`, `DOORLOCK/DOOR`.
- Local alert captures are stored in `data/alert_captures/` and shown via `/media/...`.
