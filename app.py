"""
Disaster Detection - Flask backend

Endpoints
  GET  /          simple web page to upload an image
  GET  /health    check that the server and model are ready
  POST /predict   form-data field "image" -> JSON with disaster, confidence and safety tips

Single-file version: put disaster_model.keras and labels.json in a 'model' folder next to this file.

Run:  python app.py   then open http://127.0.0.1:5000
"""

import io
import json
import os

import numpy as np
from flask import Flask, jsonify, render_template, request
from PIL import Image, ImageOps, UnidentifiedImageError

# ----------------------------- Safety tips ---------------------------------
# General guidance based on common public advice (NDMA India, Ready.gov).
EMERGENCY_CONTACTS = [
    {"name": "National Emergency Number", "number": "112"},
    {"name": "NDMA Disaster Helpline", "number": "1078"},
    {"name": "Fire", "number": "101"},
]

DISCLAIMER = (
    "This is general safety guidance, not an official warning. "
    "Always follow instructions from local authorities and emergency services."
)

SAFETY_TIPS = {
    "cyclone": {
        "title": "Cyclone",
        "summary": "Very strong winds, heavy rain and storm surge along the coast.",
        "do_now": [
            "Stay indoors in the strongest room of the building, away from windows and glass.",
            "If authorities order evacuation, go to the nearest cyclone shelter immediately.",
            "Switch off electricity at the mains and close the gas supply.",
            "Keep your phone charged and follow official weather updates (IMD, local news, radio).",
            "If the wind suddenly calms, stay inside: it may be the eye of the storm, and strong winds will return from the other direction.",
        ],
        "avoid": [
            "Do not go near the sea or beaches; storm surge can flood coastal areas quickly.",
            "Do not touch or go near fallen electric poles or wires.",
            "Do not walk or drive through floodwater.",
        ],
        "after": [
            "Wait for the official all-clear before going outside.",
            "Watch out for damaged buildings, fallen trees and live wires.",
            "Drink only boiled or treated water.",
            "Check your home for gas leaks and structural damage before going back in.",
        ],
    },
    "earthquake": {
        "title": "Earthquake",
        "summary": "Sudden ground shaking that can collapse buildings; aftershocks often follow.",
        "do_now": [
            "DROP to your hands and knees, take COVER under a sturdy table or desk, and HOLD ON until the shaking stops.",
            "If there is no table, cover your head and neck with your arms next to an inside wall.",
            "Stay away from windows, glass, mirrors and tall furniture that could fall.",
            "If you are outdoors, move to an open area away from buildings, trees, walls and electric poles.",
            "If you are in a vehicle, stop in an open area and stay inside until the shaking stops.",
        ],
        "avoid": [
            "Do not run outside while the ground is still shaking.",
            "Do not use lifts (elevators).",
            "Do not stand in doorways; they do not protect you from falling objects.",
        ],
        "after": [
            "Expect aftershocks and be ready to Drop, Cover and Hold On again.",
            "Check yourself and others for injuries; give first aid if you can.",
            "Leave damaged buildings carefully, using the stairs.",
            "If you smell gas, open windows, leave immediately and do not use switches, lighters or matches.",
            "If you are trapped, cover your mouth with cloth and tap on a pipe or wall so rescuers can hear you; shout only as a last resort.",
            "If you are near the coast and the shaking was strong, move to higher ground in case of a tsunami.",
        ],
    },
    "flood": {
        "title": "Flood",
        "summary": "Rising water that can rise fast, carry debris and sweep away people and vehicles.",
        "do_now": [
            "Move to higher ground or an upper floor immediately.",
            "Follow evacuation orders without delay.",
            "Switch off electricity at the mains if you can do it safely (without standing in water).",
            "If trapped in a building, go to the highest level and signal for help; avoid closed attics where you could be trapped by rising water.",
            "Keep drinking water, medicines, a torch and your phone with you.",
        ],
        "avoid": [
            "Do not walk, swim or drive through floodwater. About 15 cm (6 inches) of moving water can knock you down, and 30 cm (1 foot) can sweep a vehicle away.",
            "Do not touch electrical equipment if you are wet or standing in water.",
            "Keep children away from floodwater and drains.",
        ],
        "after": [
            "Return home only when authorities say it is safe.",
            "Floodwater can be contaminated with sewage; wash well with clean water after contact.",
            "Drink only boiled or treated water, and throw away food that touched floodwater.",
            "Watch for snakes, damaged roads and weakened walls.",
            "Have an electrician check the wiring before turning power back on.",
        ],
    },
    "wildfire": {
        "title": "Wildfire",
        "summary": "Fast-spreading fire in forests or grassland, with dangerous smoke.",
        "do_now": [
            "If authorities tell you to evacuate, leave immediately using the recommended route.",
            "Call 101 or 112 to report the fire if it has not been reported.",
            "Cover your nose and mouth with a damp cloth or an N95 mask to reduce smoke inhalation.",
            "If you are staying indoors, close all windows, doors and vents to keep smoke out.",
            "Wear long sleeves, long trousers and sturdy shoes made of cotton or wool, not synthetic fabric.",
        ],
        "avoid": [
            "Do not wait to see if the fire reaches you; leave early.",
            "Do not drive through thick smoke or flames.",
            "Do not go back for belongings once you have left.",
        ],
        "after": [
            "Return only when officials say it is safe.",
            "Watch for hot spots, burning embers, ash pits and fallen trees.",
            "Wear an N95 mask and gloves when cleaning ash.",
            "People with asthma or heart or lung conditions should stay indoors while the air is smoky.",
        ],
    },
}

UNCERTAIN = {
    "title": "No disaster identified",
    "summary": (
        "The model could not confidently identify a cyclone, earthquake, flood or wildfire "
        "in this image. Try a clearer photo of the scene."
    ),
    "do_now": [
        "If you are in danger right now, call 112 immediately.",
        "Follow official alerts from local authorities and news.",
    ],
    "avoid": [],
    "after": [],
}


def get_tips(label: str) -> dict:
    return SAFETY_TIPS.get(label, UNCERTAIN)

# ----------------------------- Settings ------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.environ.get("MODEL_DIR", os.path.join(BASE_DIR, "model"))
MODEL_PATH = os.path.join(MODEL_DIR, "disaster_model.keras")
LABELS_PATH = os.path.join(MODEL_DIR, "labels.json")

CONF_THRESHOLD = float(os.environ.get("CONF_THRESHOLD", 0.60))
MAX_UPLOAD_MB = 10
ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "webp", "bmp", "gif"}

# ----------------------------- App -----------------------------------------
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024

model = None
CLASS_NAMES = []
IMG_SIZE = (224, 224)


def load_model():
    """Load the trained model and labels once, when the server starts."""
    global model, CLASS_NAMES, IMG_SIZE

    # Imported here so the rest of the app (and tests) don't need TensorFlow loaded
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")  # hide TensorFlow info logs
    from tensorflow import keras

    if not os.path.exists(MODEL_PATH) or not os.path.exists(LABELS_PATH):
        raise FileNotFoundError(
            f"Model files not found in '{MODEL_DIR}'. Copy disaster_model.keras and "
            f"labels.json from Google Drive into that folder."
        )

    with open(LABELS_PATH) as f:
        meta = json.load(f)
    CLASS_NAMES = meta["class_names"]
    IMG_SIZE = tuple(meta["img_size"])

    model = keras.models.load_model(MODEL_PATH)

    # Warm-up: the first prediction is slow, so do it now instead of on the first user
    model(np.zeros((1, *IMG_SIZE, 3), dtype="float32"), training=False)
    print(f"Model loaded: classes={CLASS_NAMES}, image size={IMG_SIZE}, "
          f"trained with TF {meta.get('tf_version', '?')}")


def prepare_image(file_bytes: bytes) -> np.ndarray:
    """Turn uploaded bytes into the exact input format used in training."""
    img = Image.open(io.BytesIO(file_bytes))
    img = ImageOps.exif_transpose(img)  # fix sideways phone photos
    img = img.convert("RGB").resize(IMG_SIZE, Image.BILINEAR)  # same resize method as training
    x = np.asarray(img, dtype="float32")  # pixels 0-255, NO /255 (EfficientNet scales internally)
    return x[None, ...]  # add batch dimension -> (1, 224, 224, 3)


def predict(x: np.ndarray) -> dict:
    probs = np.asarray(model(x, training=False))[0]
    top = int(np.argmax(probs))
    confidence = float(probs[top])
    label = CLASS_NAMES[top] if confidence >= CONF_THRESHOLD else "uncertain"
    return {
        "label": label,
        "confidence": round(confidence, 4),
        "probabilities": {c: round(float(p), 4) for c, p in zip(CLASS_NAMES, probs)},
    }


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


# ----------------------------- Routes --------------------------------------
@app.get("/")
def index():
    return render_template("index.html")

@app.get("/health")
def health():
    return jsonify({"status": "ok", "model_loaded": model is not None, "classes": CLASS_NAMES})


@app.post("/predict")
def predict_route():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded. Send the file in a form field named 'image'."}), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "No file selected."}), 400
    if not allowed_file(file.filename):
        return jsonify({"error": f"Unsupported file type. Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}."}), 400

    try:
        x = prepare_image(file.read())
    except (UnidentifiedImageError, OSError):
        return jsonify({"error": "Could not read the image. The file may be damaged or not a real image."}), 400

    result = predict(x)
    result["tips"] = get_tips(result["label"])
    result["emergency_contacts"] = EMERGENCY_CONTACTS
    result["disclaimer"] = DISCLAIMER
    return jsonify(result)


@app.errorhandler(413)
def too_large(_):
    return jsonify({"error": f"Image too large. Maximum size is {MAX_UPLOAD_MB} MB."}), 413





if __name__ == "__main__":
    load_model()
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)