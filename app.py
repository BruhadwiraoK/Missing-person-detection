import hashlib
import os
import base64
import urllib.request
from urllib.parse import urlparse, urlunparse
from pathlib import Path
import uuid
from datetime import datetime
import time

from flask import Flask, jsonify, render_template, request, send_from_directory
from werkzeug.exceptions import HTTPException

from services.face_service import FaceRecognitionService
from services.firebase_service import FirebaseSyncService
from services.storage import (
    EventStore,
    FaceRegistry,
    WatchlistRegistry,
    BASE_DIR,
    REGISTRY_FILE,
    WATCHLIST_FILE,
    EVENTS_FILE,
)


def create_app() -> Flask:
    app = Flask(__name__)
    app.config["PROPAGATE_EXCEPTIONS"] = False
    # Prevent stale JS/CSS in browsers while you iterate.
    app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 0

    registry = FaceRegistry()
    watchlist = WatchlistRegistry()
    event_store = EventStore()
    firebase_service = FirebaseSyncService(registry)
    face_service = FaceRecognitionService(registry)
    static_v = str(int(time.time()))

    @app.context_processor
    def inject_static_version():
        return {"static_v": static_v}

    # In-memory capture limiter: (kind, identity) -> count (max 3)
    capture_counts = {}
    active_events = {}

    @app.errorhandler(HTTPException)
    def handle_http_exception(exc: HTTPException):
        if request.path.startswith("/api/"):
            return jsonify({"success": False, "message": exc.description}), exc.code
        return exc

    @app.errorhandler(Exception)
    def handle_unexpected_exception(exc: Exception):
        if request.path.startswith("/api/"):
            app.logger.exception("Unhandled API error", exc_info=exc)
            return jsonify({"success": False, "message": "Internal server error."}), 500
        raise exc

    @app.get("/")
    def index():
        return render_template("detect.html")

    @app.get("/register")
    def register_page():
        return render_template("register.html")

    @app.get("/detect")
    def detect_page():
        return render_template("detect.html")

    @app.get("/alerts")
    def alerts_page():
        return render_template("alerts.html", initial_events=event_store.list(limit=200))

    @app.get("/watchlist")
    def watchlist_page():
        return render_template("watchlist.html", initial_watchlist=watchlist.list())

    @app.get("/missing")
    def missing_page():
        return render_template("watchlist.html", initial_watchlist=watchlist.list())

    @app.get("/api/debug")
    def debug():
        return jsonify(
            {
                "base_dir": str(BASE_DIR),
                "cwd": os.getcwd(),
                "files": {
                    "registry": str(REGISTRY_FILE),
                    "watchlist": str(WATCHLIST_FILE),
                    "events": str(EVENTS_FILE),
                },
                "counts": {
                    "registered_users": len(registry.list_users()),
                    "watchlist": len(watchlist.list()),
                    "events": len(event_store.list(limit=1000000)),
                },
                "firebase": firebase_service.status,
            }
        )

    @app.get("/media/<path:relpath>")
    def media(relpath: str):
        # Serve only from project data dir to allow local display of stored captures.
        base = (BASE_DIR / "data").resolve()
        target = (BASE_DIR / "data" / relpath).resolve()
        if base not in target.parents and target != base:
            return jsonify({"success": False, "message": "Invalid media path."}), 400
        if not target.exists():
            return jsonify({"success": False, "message": "Media not found."}), 404
        # `send_from_directory` expects POSIX separators in the relative path.
        return send_from_directory(str(base), target.relative_to(base).as_posix())

    @app.get("/api/users")
    def users():
        return jsonify({"users": registry.list_users()})

    @app.post("/api/ip-camera/frame")
    def ip_camera_frame():
        payload = request.get_json(silent=True) or {}
        camera_url = (payload.get("url") or "").strip()
        if not camera_url:
            return jsonify({"success": False, "message": "IP camera URL is required."}), 400

        if not camera_url.startswith(("http://", "https://", "rtsp://")):
            camera_url = f"http://{camera_url}"

        import cv2
        import numpy as np

        def extract_jpeg(raw: bytes) -> bytes:
            # Works for both direct JPEG responses and MJPEG chunks.
            start = raw.find(b"\xff\xd8")
            if start < 0:
                return b""
            end = raw.find(b"\xff\xd9", start + 2)
            if end < 0:
                return b""
            return raw[start : end + 2]

        def candidate_urls(url_value: str):
            parsed = urlparse(url_value)
            path = parsed.path or "/"
            urls = [url_value]
            if parsed.scheme in ("http", "https") and path in ("", "/"):
                urls.append(urlunparse(parsed._replace(path="/capture", query="")))
                urls.append(urlunparse(parsed._replace(path="/stream", query="")))
            return urls

        frame = None
        last_error = None

        # 1) Preferred path for ESP32/web cameras: HTTP fetch + JPEG extraction.
        for url_try in candidate_urls(camera_url):
            if url_try.startswith("rtsp://"):
                continue
            try:
                req = urllib.request.Request(url_try, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=5) as response:
                    raw = response.read(2 * 1024 * 1024)
                jpeg = extract_jpeg(raw)
                if not jpeg:
                    continue
                frame = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
                if frame is not None:
                    break
            except Exception as exc:
                last_error = exc

        # 2) Fallback for RTSP/other stream types supported by OpenCV backends.
        if frame is None:
            camera = cv2.VideoCapture(camera_url)
            if camera.isOpened():
                ok, grabbed = camera.read()
                if ok and grabbed is not None:
                    frame = grabbed
            camera.release()

        if frame is None:
            detail = f" ({type(last_error).__name__})" if last_error is not None else ""
            return jsonify({"success": False, "message": f"Failed to read frame from IP camera{detail}."}), 400

        ok, buffer = cv2.imencode(".jpg", frame)
        if not ok:
            return jsonify({"success": False, "message": "Failed to encode IP camera frame."}), 500

        encoded = base64.b64encode(buffer.tobytes()).decode("ascii")
        return jsonify({"success": True, "image": f"data:image/jpeg;base64,{encoded}"})

    @app.delete("/api/users/<path:name>")
    def delete_user(name: str):
        removed = registry.delete_user(name)
        if removed is None:
            return jsonify({"success": False, "message": "User not found."}), 404

        firebase_service.delete_user(removed["name"])
        return jsonify({"success": True, "message": f'{removed["name"]} deleted successfully.'})

    @app.get("/api/watchlist")
    def watchlist_list():
        return jsonify({"watchlist": watchlist.list()})

    @app.get("/api/missing")
    def missing_list():
        return jsonify({"missing_persons": watchlist.list()})

    @app.post("/api/watchlist/register")
    def watchlist_register():
        payload = request.get_json(silent=True) or {}
        name = (payload.get("name") or "").strip()
        image_frames = payload.get("images") or []
        age_raw = payload.get("age")
        gender = (payload.get("gender") or "").strip()
        missing_location = (payload.get("missing_location") or "").strip()
        notes = (payload.get("notes") or "").strip()
        if not name:
            return jsonify({"success": False, "message": "Name is required."}), 400
        if not image_frames:
            return jsonify({"success": False, "message": "At least one face image is required."}), 400

        age = None
        if age_raw not in (None, ""):
            try:
                age = int(age_raw)
                if age <= 0 or age > 120:
                    return jsonify({"success": False, "message": "Age must be between 1 and 120."}), 400
            except ValueError:
                return jsonify({"success": False, "message": "Age must be a valid number."}), 400

        try:
            import cv2
            import numpy as np

            embeddings = []
            final_frame = None
            for image_data in image_frames:
                try:
                    frame = face_service.decode_image(image_data)
                    embeddings.append(face_service._extract_primary_embedding(frame))
                    final_frame = frame
                except ValueError:
                    continue
            if not embeddings:
                raise ValueError("No clear face found in the provided images.")
            embedding = np.mean(np.vstack(embeddings), axis=0)
            embedding = cv2.normalize(embedding.reshape(1, -1), None).flatten().astype(float).tolist()
            if final_frame is None:
                raise ValueError("No valid frames for enrollment.")
            user = watchlist.upsert(
                name=name,
                embedding=embedding,
                frame=final_frame,
                age=age,
                gender=gender,
                missing_location=missing_location,
                notes=notes,
                samples_used=len(embeddings),
            )
        except ValueError as exc:
            return jsonify({"success": False, "message": str(exc)}), 400
        except RuntimeError as exc:
            return jsonify({"success": False, "message": str(exc)}), 500

        firebase_service.sync_watchlist_user(user)
        return jsonify({"success": True, "message": f"{name} added to missing person registry.", "user": user})

    @app.post("/api/missing/register")
    def missing_register():
        return watchlist_register()

    @app.delete("/api/watchlist/<path:name>")
    def watchlist_delete(name: str):
        removed = watchlist.delete(name)
        if removed is None:
            return jsonify({"success": False, "message": "Watchlist user not found."}), 404
        firebase_service.delete_watchlist_user(removed["name"])

        removed_events = event_store.delete_where(
            lambda e: e.get("kind") == "missing_person" and e.get("identity") == removed["name"]
        )
        for event in removed_events:
            if event.get("id"):
                firebase_service.delete_alert_event(event["id"])
            for item in event.get("images", []):
                local_path = item.get("local_path")
                if local_path:
                    try:
                        from services.storage import BASE_DIR

                        (BASE_DIR / local_path).unlink()
                    except Exception:
                        pass

        return jsonify({"success": True, "message": f'{removed["name"]} removed from watchlist.'})

    @app.get("/api/events")
    def events():
        limit = int(request.args.get("limit", "200"))
        return jsonify({"events": event_store.list(limit=limit)})

    @app.delete("/api/events/<event_id>")
    def delete_event(event_id: str):
        removed = event_store.delete(event_id)
        if removed is None:
            return jsonify({"success": False, "message": "Event not found."}), 404
        firebase_service.delete_alert_event(event_id)
        for item in removed.get("images", []):
            local_path = item.get("local_path")
            if local_path:
                try:
                    from services.storage import BASE_DIR

                    (BASE_DIR / local_path).unlink()
                except Exception:
                    pass
        return jsonify({"success": True, "message": "Event deleted."})

    @app.get("/api/status")
    def status():
        return jsonify(
            {
                "matches": [],
                "last_updated": None,
                "firebase": firebase_service.status,
                "storage": {"mode": "local"},
            }
        )

    @app.post("/api/register")
    def register():
        payload = request.get_json(silent=True) or {}
        name = (payload.get("name") or "").strip()
        image_data = payload.get("image")
        image_frames = payload.get("images") or []

        if not name:
            return jsonify({"success": False, "message": "Name is required."}), 400
        if not image_data and not image_frames:
            return jsonify({"success": False, "message": "Face image is required."}), 400

        try:
            if image_frames:
                result = face_service.register_user_from_frames(name, image_frames)
            else:
                result = face_service.register_user(name, image_data)
        except ValueError as exc:
            return jsonify({"success": False, "message": str(exc)}), 400
        except RuntimeError as exc:
            return jsonify({"success": False, "message": str(exc)}), 500

        firebase_service.sync_user(result["user"])

        return jsonify({"success": True, **result})

    @app.post("/api/detect")
    def detect():
        payload = request.get_json(silent=True) or {}
        image_data = payload.get("image")
        location = (payload.get("location") or "").strip()
        if not image_data:
            return jsonify({"success": False, "message": "Live camera frame is required."}), 400

        try:
            frame = face_service.decode_image(image_data)
            extracted = face_service.extract_face_embeddings(frame)

            watchlist_candidates = watchlist.embeddings()

            faces_out = []
            alert_faces = []

            for face in extracted:
                embedding = face["embedding"]
                wl_name, wl_score = face_service.best_match_from_embeddings(embedding, watchlist_candidates)

                kind = "unknown"
                name = None
                score = 0.0
                if wl_name is not None:
                    kind = "missing_person"
                    name = wl_name
                    score = wl_score

                if kind == "unknown":
                    import numpy as np

                    # Stabilize identity across frames so we can enforce the 3-image cap.
                    quant = np.round(embedding.astype("float32"), 2)
                    identity = hashlib.sha1(quant.tobytes()).hexdigest()[:10]
                    name = f"unknown_{identity}"
                    score = 0.0

                face_row = {
                    "kind": kind,
                    "name": name,
                    "score": round(float(score), 3),
                    "box": face["box"],
                }
                faces_out.append(face_row)
                if kind == "missing_person":
                    alert_faces.append(face_row)
        except ValueError as exc:
            return jsonify({"success": False, "message": str(exc)}), 400
        except RuntimeError as exc:
            return jsonify({"success": False, "message": str(exc)}), 500

        timestamp = datetime.now().isoformat(timespec="seconds")
        detected_missing = [
            {"name": f["name"], "score": f["score"]}
            for f in faces_out
            if f["kind"] == "missing_person"
        ]
        firebase_service.sync_live_status([], timestamp)
        firebase_service.record_detections(detected_missing, timestamp)

        alert = None
        captured = []
        if alert_faces:
            primary = alert_faces[0]
            alert = "MISSING PERSON DETECTED"
            kind = primary["kind"]
            identity = primary["name"]

            key = (kind, identity)
            count = int(capture_counts.get(key, 0))
            if count < 3:
                from services.storage import ALERT_CAPTURES_DIR, BASE_DIR
                import cv2

                ALERT_CAPTURES_DIR.mkdir(parents=True, exist_ok=True)
                safe_identity = "".join(ch.lower() if ch.isalnum() else "_" for ch in identity).strip("_")
                filename = f"{kind}_{safe_identity}_{timestamp.replace(':', '').replace('-', '')}_{count+1}.jpg"
                frame = face_service.decode_image(image_data)
                path = ALERT_CAPTURES_DIR / filename
                cv2.imwrite(str(path), frame)
                rel = str(path.relative_to(BASE_DIR)).replace("\\", "/")
                captured = [{"local_path": rel}]
                capture_counts[key] = count + 1

            event_key = (kind, identity)
            event_id = active_events.get(event_key)
            if event_id is None:
                event_id = str(uuid.uuid4())
                active_events[event_key] = event_id
                event = {
                    "id": event_id,
                    "kind": kind,
                    "identity": identity,
                    "first_seen": timestamp,
                    "last_seen": timestamp,
                    "location": location,
                    "images": captured,
                }
                event_store.add(event)
                firebase_service.record_alert_event(event)
            else:
                patch = {"last_seen": timestamp}
                if location:
                    patch["location"] = location
                if captured:
                    current = event_store.get(event_id) or {}
                    images = list(current.get("images", [])) + captured
                    patch["images"] = images[:3]
                updated = event_store.update(event_id, patch) or {}
                if updated:
                    firebase_service.record_alert_event(updated)

        return jsonify(
            {
                "success": True,
                "faces": faces_out,
                "detected_missing": detected_missing,
                "last_updated": timestamp,
                "firebase": firebase_service.status,
                "storage": {"mode": "local"},
                "alert": alert,
                "captured": captured,
            }
        )

    return app


app = create_app()


if __name__ == "__main__":
    app.run(
        host=os.environ.get("HOST", "127.0.0.1"),
        port=int(os.environ.get("PORT", "5000")),
        debug=False,
    )
