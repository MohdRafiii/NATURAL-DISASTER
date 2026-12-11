# Disaster Check

A web app that identifies a natural disaster from a photo and shows how to stay safe.

Upload a photo → the model predicts **cyclone, earthquake, flood or wildfire** → the app shows safety steps for that disaster, along with Indian emergency numbers.

---

## How it works

```
Photo ──► Flask backend (app.py) ──► EfficientNetB0 model ──► disaster + confidence
                                                                    │
Web page ◄── safety tips + emergency numbers ◄──────────────────────┘
```

- **Model:** EfficientNetB0 pretrained on ImageNet and fine-tuned on disaster images (transfer learning).
- **Backend:** Flask. It loads the model once, receives the uploaded photo, predicts, and returns JSON.
- **Frontend:** HTML, CSS and JavaScript served by Flask.

---

## Project structure

```
Disaster/
├── app.py                          Flask server, prediction logic and safety tips
├── requirements.txt                Python packages
├── Disaster_Model_Training.ipynb   Training notebook (run in Google Colab)
├── model/
│   ├── disaster_model.keras        Trained model
│   └── labels.json                 Class names, image size, TensorFlow version
├── templates/
│   └── index.html                  Web page
└── static/
    ├── style.css                   Styling
    └── script.js                   Upload and result logic
```

---

## 1. Train the model (Google Colab)

1. Open `Disaster_Model_Training.ipynb` in Google Colab.
2. Select **Runtime → Change runtime type → T4 GPU**.
3. Run all cells. You'll need your Kaggle username and API key to download the dataset.
4. The save cell uploads `disaster_model.keras` and `labels.json` to Google Drive.

**Dataset:** [Disaster Images Dataset](https://www.kaggle.com/datasets/mikolajbabula/disaster-images-dataset-cnn-model) on Kaggle

| Split | Cyclone | Earthquake | Flood | Wildfire | Total |
|---|---|---|---|---|---|
| Train | 400 | 400 | 400 | 400 | 1,600 |
| Validation | 100 | 100 | 100 | 100 | 400 |
| Test | 100 | 100 | 100 | 100 | 400 |

**Training steps:**
1. Augmentation: random flip, rotation, zoom, shift and contrast.
2. Phase 1: train only the new classification layer, with EfficientNet frozen (learning rate 1e-3).
3. Phase 2: fine-tune the last 40 EfficientNet layers, with BatchNorm kept frozen (learning rate 1e-5).
4. Early stopping restores the best weights. Label smoothing is 0.1.

---

## 2. Run the web app (your computer)

### Requirements
- Python 3.10–3.13
- The TensorFlow version must match `tf_version` in `model/labels.json`

### Setup

1. Download `disaster_model.keras` and `labels.json` from Google Drive into the `model/` folder.

2. Check `requirements.txt` and make sure the TensorFlow version matches `labels.json`:
   ```
   flask>=3.0
   pillow>=10.0
   numpy
   tensorflow==2.21.0
   ```

3. Create a virtual environment and install the packages:

   **Windows (PowerShell)**
   ```
   python -m venv venv
   venv\Scripts\activate
   pip install -r requirements.txt
   ```

   **macOS / Linux**
   ```
   python3 -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```

4. Start the server:
   ```
   python app.py
   ```
   When you see `Model loaded: classes=[...]`, the server is ready.

5. Open **http://127.0.0.1:5000** in your browser.

**On your phone:** connect to the same Wi-Fi and open the `http://192.168.x.x:5000` address printed in the terminal. Allow Python through Windows Firewall if asked.

---

## API

### `POST /predict`

Send the image as form-data in a field named `image`.

```
curl -X POST -F "image=@flood.jpg" http://127.0.0.1:5000/predict
```

**Response**
```json
{
  "label": "flood",
  "confidence": 0.9412,
  "probabilities": {
    "cyclone": 0.031,
    "earthquake": 0.012,
    "flood": 0.9412,
    "wildfire": 0.0158
  },
  "tips": {
    "title": "Flood",
    "summary": "...",
    "do_now": ["..."],
    "avoid": ["..."],
    "after": ["..."]
  },
  "emergency_contacts": [
    {"name": "National Emergency Number", "number": "112"},
    {"name": "NDMA Disaster Helpline", "number": "1078"},
    {"name": "Fire", "number": "101"}
  ],
  "disclaimer": "..."
}
```

If the top confidence is below **0.60**, `label` is `"uncertain"` and the app says no disaster was identified. To change the threshold, set the `CONF_THRESHOLD` environment variable.

### `GET /health`

```json
{"status": "ok", "model_loaded": true, "classes": ["cyclone", "earthquake", "flood", "wildfire"]}
```

### Errors

| Status | When |
|---|---|
| 400 | No file sent, unsupported file type, or unreadable image |
| 413 | Image larger than 10 MB |

---

## Important: image preprocessing

The backend must prepare images **exactly** as in training:

- Resize to **224×224** with **bilinear** resizing
- Convert to **RGB**
- Keep pixel values at **0–255**. Do **not** divide by 255, because EfficientNet scales pixels internally.

If preprocessing differs, the model gives wrong predictions even though it scored well in the notebook.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `No matching distribution found for tensorflow==...` | That version isn't available for your Python. Use the version in `labels.json`, or switch Python versions (for example, `conda create -n disaster python=3.12`) |
| `Model files not found in '...'` | Put `disaster_model.keras` and `labels.json` in `model/`. Check the names exactly; Windows may hide extensions (`labels.json.txt`) or add `(1)` to duplicates |
| `NameError: name 'INDEX_HTML' is not defined` | In `app.py`, use `render_template("index.html")` and import `render_template` |
| `TemplateNotFound: index.html` | The file must be at `templates/index.html` |
| Page loads without styling | `style.css` and `script.js` must be in `static/` |
| "Can't reach the server" on the page | Make sure `python app.py` is still running |
| `NameError: name '__file__' is not defined` | Run `python app.py` in a terminal, not inside a notebook |
| Slow install or "file in use" errors | The project is inside OneDrive. Move it to a folder like `C:\Projects\Disaster` |

These messages are harmless and can be ignored: `oneDNN custom operations are on`, `GPU support is not available on native Windows`, `This is a development server`, `favicon.ico 404`.

---

## Known limitations

- **Only 4 classes.** A photo of something else (a selfie, a sunset) is still forced into one of the four classes. The 0.60 confidence threshold catches most of these, but not all.
- **Floods in towns can be confused with earthquakes**, because both show buildings and debris. More training images of urban floods would help.
- **Small dataset** (400 training images per class). Adding more data, such as the PyImageSearch disaster dataset or MEDIC, should improve accuracy.
- **HEIC photos** from iPhones aren't supported. Save them as JPG first.

### Ideas for improvement
- Add a 5th class, **`normal`**, trained on non-disaster photos so the app can say "no disaster detected" reliably.
- Add more disaster types, such as landslides.
- Deploy with a production server (for example `waitress` on Windows or `gunicorn` on Linux).

---

## Disclaimer

The safety tips are general guidance based on common public advice (NDMA India, Ready.gov). They are not official warnings. Always follow instructions from local authorities and emergency services.

**In an emergency in India, call 112.**
