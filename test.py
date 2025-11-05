import base64
import binascii
from datetime import datetime
from typing import Dict, Tuple

import cv2
import numpy as np
from deepface import DeepFace
from flask import Flask, jsonify, render_template, request
from werkzeug.exceptions import HTTPException


app = Flask(__name__)
app.config['JSON_SORT_KEYS'] = False
@app.errorhandler(Exception)
def handle_exception(error):
    if request.path.startswith('/api/'):
        status = 500
        message = str(error)
        if isinstance(error, HTTPException):
            status = error.code
            message = error.description
        return jsonify({'error': message}), status
    if isinstance(error, HTTPException):
        return error
    return render_template('index.html', error=f"Đã xảy ra lỗi: {error}", current_year=datetime.now().year), 500


def _analyze_emotion(image_bytes: bytes) -> Tuple[str, Dict[str, float]]:
    """Phân tích cảm xúc chính và điểm số cho ảnh đầu vào."""
    np_array = np.frombuffer(image_bytes, dtype=np.uint8)
    frame = cv2.imdecode(np_array, cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("Ảnh không hợp lệ.")

    result = DeepFace.analyze(frame, actions=['emotion'], enforce_detection=False)
    payload = result[0] if isinstance(result, list) else result
    dominant = payload.get('dominant_emotion', 'unknown')
    face_confidence = float(payload.get('face_confidence', 0.0) or 0.0)
    region = payload.get('region') or {}
    width = float(region.get('w') or 0.0)
    height = float(region.get('h') or 0.0)
    if face_confidence < 0.5 or width * height < 2000:
        raise ValueError("Không phát hiện được khuôn mặt đủ rõ.")
    scores = {
        label: float(score)
        for label, score in (payload.get('emotion', {}) or {}).items()
    }
    return dominant, scores


@app.route('/', methods=['GET', 'POST'])
def index():
    context: Dict[str, object] = {'current_year': datetime.now().year}
    if request.method == 'POST':
        file = request.files.get('image')
        if not file or not file.filename:
            context['error'] = "Vui lòng chọn một ảnh hợp lệ."
        else:
            image_bytes = file.read()
            try:
                dominant, scores = _analyze_emotion(image_bytes)
                context['dominant'] = dominant.title()
                context['scores'] = sorted(scores.items(), key=lambda item: item[1], reverse=True)
                context['image_data'] = base64.b64encode(image_bytes).decode('utf-8')
            except ValueError as exc:
                context['error'] = str(exc)
            except Exception as exc:
                context['error'] = f"Không thể phân tích cảm xúc: {exc}"
    return render_template('index.html', **context)


@app.route('/api/analyze', methods=['POST'])
def analyze_camera():
    payload = request.get_json(silent=True) or {}
    image_field = payload.get('image')
    if not image_field:
        return jsonify({'error': 'Thiếu dữ liệu ảnh.'}), 400

    _, _, encoded = image_field.partition(',')
    try:
        image_bytes = base64.b64decode(encoded)
    except (binascii.Error, ValueError):
        return jsonify({'error': 'Ảnh không hợp lệ.'}), 400

    try:
        dominant, scores = _analyze_emotion(image_bytes)
    except ValueError as exc:
        return jsonify({'error': str(exc)}), 400
    except Exception as exc:  # pragma: no cover - convert engine errors to JSON
        return jsonify({'error': f'Không thể phân tích: {exc}'}), 500

    ordered_scores = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    result = {
        'dominant': dominant.title(),
        'scores': [[label, value] for label, value in ordered_scores],
        'image': image_field,
    }
    return jsonify(result)


if __name__ == '__main__':
    app.run(debug=True)
