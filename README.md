# ESP32-S3 SmartBin Vision — Edge-to-Cloud Waste Classification & Live IoT Telemetry

![Python 3.13](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.168-009688?logo=fastapi&logoColor=white)
![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-1.32-005CED?logo=onnx&logoColor=white)
![ESP32-S3-CAM](https://img.shields.io/badge/ESP32--S3--CAM-OV3660-E7352C?logo=espressif&logoColor=white)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An end-to-end Embedded AI & IoT computer vision system connecting an **ESP32-S3-N16R8 CAM (OV3660)** edge camera node to a **FastAPI + ONNX Runtime** inference backend, **SQLite** telemetry store, and real-time web monitor dashboard for 4-class recyclable waste sorting (`cardboard`, `metal`, `paper`, `plastic`).

> **Academic & Coursework Context**  
> Built as an organic independent extension of undergraduate Computer Engineering (*S1 Teknik Komputer*, **FILKOM Universitas Brawijaya**) coursework:
> - **CCE62311 — *Sistem Cerdas* (Intelligent Systems):** Supervised transfer learning (`MobileNetV2`), domain-shift augmentation for low-cost camera robustness, ONNX FP32 / INT8 quantization benchmarking, and confusion-matrix / Macro-F1 evaluation.
> - **CCE61311 — *Internet of Things* (IoT):** Non-blocking embedded state machine (`IDLE → CAPTURE → UPLOAD → SHOW_STATUS → ERROR_BACKOFF`), Wi-Fi HTTP multipart streaming, hardware debounce & dual-action GPIO input, and RESTful telemetry persistence.

---

## System Architecture

```mermaid
flowchart LR
    subgraph Edge["Edge Node: ESP32-S3-N16R8 CAM (OV3660, 8MB OPI PSRAM)"]
        BTN["BOOT GPIO 0 (<800ms Predict / >=800ms 1.5s Auto) & Serial CLI"]
        SM["IoT State Machine: IDLE -> CAPTURE -> UPLOAD -> SHOW_STATUS -> ERROR_BACKOFF"]
        CAM["OV3660 320x240 JPEG Capture (Wire SCCB)"]
        BTN --> SM
        SM --> CAM
    end

    subgraph Server["Local Inference Server: FastAPI + ONNX Runtime (CPU)"]
        API["REST API (POST /predict, /capture, GET /latest, /logs, /stats, DELETE /logs)"]
        PREP["Preprocess: RGB 224x224, ImageNet Norm, NCHW float32"]
        ORT["ONNX Runtime: smartbin_mobilenetv2.onnx ('input' -> 'logits')"]
        API --> PREP --> ORT
    end

    subgraph Storage["Persistence & Live Visualization"]
        DB[("SQLite: smartbin.db (predictions)")]
        CAP["captures/log_{id}.jpg + atomic latest.jpg"]
        UI["Live Monitor Dashboard (GET /) — 1s Poll, 4-Class Bars, Snapshots"]
        API --> DB
        API --> CAP
        UI <--> API
    end

    CAM -- "HTTP POST multipart/form-data (file, device_id)" --> API
```

### End-to-End Request Flow
1. **Trigger & Capture (Edge):** A short `BOOT` button press (`< 800 ms`), a long press (`>= 800 ms` toggling `1500 ms` live auto-capture), or Serial command `c` transitions the ESP32-S3 from `STATE_IDLE` to `STATE_CAPTURE`, grabbing a `320x240` QVGA JPEG from the `OV3660` sensor into 8 MB OPI PSRAM.
2. **Upload & Inference (Backend):** The MCU streams `multipart/form-data` (`file` + `device_id=esp32s3-cam-01`) over LAN Wi-Fi to `POST /predict`. FastAPI validates and preprocesses the JPEG (`224x224` RGB, ImageNet mean/std, `NCHW float32`) and executes `smartbin_mobilenetv2.onnx` on CPU (`input` → `logits` → softmax).
3. **Persistence & Live Dashboard:** Each prediction is logged to SQLite (`smartbin.db`), its JPEG is saved to `captures/log_{id}.jpg` with an atomic `latest.jpg` swap, and the standalone dashboard (`GET /`) polls `/health`, `/stats`, `/logs`, and `/latest` every `1000 ms` with live 4-class confidence bars, Flip 180°, annotated PNG export, and single/bulk history deletion.

---

## Live Hardware Showcase & Model Evaluation

### Live Monitor Web Dashboard (`GET /`)
Real-time FastAPI web monitor polling `/health`, `/stats`, `/logs`, and `/latest` every `1000 ms` with live OV3660 camera preview, 4-class confidence bars, SQL `GROUP BY` analytics, clickable capture thumbnails, Flip 180°, and annotated PNG export (`assets/live_dashboard.png`):

![Live Monitor Dashboard](assets/live_dashboard.png)

### Real ESP32-S3-CAM OV3660 2×2 Showcase
Captured directly from the physical ESP32-S3-N16R8 + OV3660 camera node and classified live by the FastAPI ONNX backend (`assets/live_demo_showcase.png`):

![ESP32-S3-CAM Live Demo 2x2 Showcase](assets/live_demo_showcase.png)

### Domain-Shift Confusion Matrix & Embedded AI Benchmark

| Confusion Matrix (Augmented MobileNetV2, Test `n=284`) | Runtime Benchmark (PyTorch FP32 vs ONNX FP32 vs ONNX INT8) |
| :---: | :---: |
| ![Augmented Confusion Matrix](assets/confusion_matrix_augmented.png) | ![Benchmark Comparison](assets/benchmark_comparison.png) |

---

## Quantitative Results

### 1. TrashNet Offline Evaluation (`n=284` Test Split)
Dataset: `garythung/trashnet` filtered to 4 sorted classes `["cardboard", "metal", "paper", "plastic"]` with a stratified `70 / 15 / 15` split (`train=1322`, `val=283`, `test=284`, `seed=42`), trained on Colab Pro L4 GPU (`notebooks/01_train_eval_onnx.ipynb`).

| Model Variant | Best Val Macro-F1 | Test Accuracy | Test Macro-F1 | Exported |
| :--- | :---: | :---: | :---: | :---: |
| **Baseline MobileNetV2** | `0.9750` | `95.07%` (`0.950704`) | `0.9516` (`0.951605`) | — |
| **Domain-Shift Augmented MobileNetV2** | `0.9566` | `94.72%` (`0.947183`) | `0.9472` (`0.947178`) | **Yes (`selected_variant`)** |

**Why Domain-Shift Augmented was selected over Baseline:** Although the clean TrashNet baseline scored `+0.35%` higher on curated studio test images, the augmented model was trained with `ColorJitter`, `GaussianBlur`, `RandomResizedCrop`, `RandomRotation`, and **simulated JPEG quality `40–85` compression** specifically to survive real `OV2640/OV3660` QVGA sensor noise, white-balance shifts, and compression artifacts (`metal` and `paper` test recall reached `100.0%` with `cardboard` & `plastic` precision at `100.0%`).

### 2. Embedded AI CPU Benchmark (Batch=1, 50 Runs)

| Runtime | Test Accuracy | Test Macro-F1 | Model Size (MB) | Mean CPU Latency (ms) |
| :--- | :---: | :---: | :---: | :---: |
| **PyTorch FP32** | `94.72%` | `0.9472` | `8.74 MB` (`8.7377`) | `20.00 ± 2.47 ms` |
| **ONNX FP32** (`smartbin_mobilenetv2.onnx`) | `94.72%` | `0.9472` | `8.48 MB` (`8.4770`) | `2.46 ± 0.41 ms` |
| **ONNX INT8** (`smartbin_mobilenetv2_int8.onnx`) | `92.61%` | `0.9243` | `2.48 MB` (`2.4836`) | `1.87 ± 0.20 ms` |

### 3. Live ESP32-S3-CAM Field Evaluation (`n=27` Curated OV3660 `320×240` Captures)
Evaluated across 27 real-world hardware captures persisted in `smartbin.db` and `captures/log_*.jpg`:

| Class | Captures (`n`) | Avg Confidence | Peak Confidence (Sample) | Avg Recorded Latency |
| :--- | :---: | :---: | :---: | :---: |
| `cardboard` | `6` | `73.33%` | `97.75%` (`log_58.jpg`) | `15.59 ms` |
| `metal` | `7` | `83.13%` | `99.87%` (`log_33.jpg`) | `19.87 ms` |
| `paper` | `5` | `83.05%` | `98.63%` (`log_5.jpg`) | `15.79 ms` |
| `plastic` | `9` | `95.20%` | `99.96%` (`log_41.jpg`) | `21.33 ms` |
| **Overall (`n=27`)** | **`27`** | **`84.96%`** | **`99.96%`** | **`18.65 ms`** |

- **ONNX FP32 vs ONNX INT8 Hardware Agreement:** `23 / 27 (85.19%)` on real OV3660 captures (all 4 disagreements occurred on borderline low-confidence frames between `0.44–0.65`).
- **Local Host CPU Speedup (`.venv` ORT `1.32.0`, 5×27 sweeps):** ONNX INT8 ran at `39.75 ms` vs ONNX FP32 `79.38 ms` (**`2.00×` speedup**; `1.80×` on ORT `1.31.1` at `32.54 ms` vs `58.63 ms`).

---

## Hardware & Firmware Details

### Verified Board & Pinout (`GENERIC_ESP32S3_N16R8`)
- **MCU / Memory:** ESP32-S3-N16R8 (`16 MB` QIO Flash, `8 MB` OPI PSRAM — `8,388,608` bytes verified via `ESP.getPsramSize()`)
- **Camera Sensor:** `OV3660` (`PID = 0x3660`) capturing `FRAMESIZE_QVGA` (`320×240` JPEG, ~`2.5–3.4 KB` per frame)
- **Arduino-ESP32 Core `3.3.13` Compatibility Fix (`sccb_wire.cpp`):** The default `sccb-ng` driver failed on OV3660 software reset and 16-bit register writes under Core `3.3.13`. A custom Wire-backed `sccb_wire.cpp` adds 100 ms post-reset settling, `100 kHz` I²C bus recovery, and reliable 16-bit `SCCB_Read16`/`SCCB_Write16` transactions.
- **FQBN:** `esp32:esp32:esp32s3:FlashSize=16M,FlashMode=qio,PartitionScheme=app3M_fat9M_16MB,PSRAM=opi,CDCOnBoot=default`

| Signal | GPIO | Signal | GPIO |
| :--- | :---: | :--- | :---: |
| `PWDN` / `RESET` | `-1` / `-1` | `VSYNC` / `HREF` / `PCLK` | `6` / `7` / `13` |
| `XCLK` | `15` | `Y9` / `Y8` / `Y7` / `Y6` | `16` / `17` / `18` / `12` |
| `SIOD` / `SIOC` | `4` / `5` | `Y5` / `Y4` / `Y3` / `Y2` | `10` / `8` / `9` / `11` |

### Controls & IoT State Machine (`firmware/esp32s3_cam_client/esp32s3_cam_client.ino`)
States: `STATE_IDLE` → `STATE_CAPTURE` → `STATE_UPLOAD` → `STATE_SHOW_STATUS` → `STATE_ERROR_BACKOFF` (exponential `2 s` → `16 s` retry backoff).

- **Physical `BOOT` Button (`GPIO 0`, active-low, `50 ms` debounce):**
  - **Short press (`< 800 ms`):** Single JPEG capture → `POST /predict`.
  - **Long press (`>= 800 ms`):** Toggle `1500 ms` (`AUTO_CAPTURE_MS = 1500UL`) live auto-capture loop ON/OFF.
- **USB Serial Console (`115200` baud):**
  - `c` — Capture JPEG and `POST /predict`
  - `auto` — Toggle `1.5 s` continuous capture loop
  - `save <cardboard|metal|paper|plastic>` — Capture labeled sample to `POST /capture?label=<class>`
  - `status` — Print Wi-Fi, IP, state machine, and server target
  - `help` — Print command menu

---

## REST API Reference

| Method & Path | Purpose | Key Request / Response Details |
| :--- | :--- | :--- |
| `GET /` | Live Monitor Dashboard | Standalone HTML UI polling every `1000 ms` (Pause/Resume, Flip 180°, PNG snapshot/download, delete controls) |
| `GET /health` | Service & Model Health | `{"status": "ok", "model_loaded": bool, "model_version": str, "classes": [...]}` |
| `POST /predict` | Classify & Persist JPEG | Multipart `file` + optional `device_id` (query/form, default `"esp32s3-cam-01"`); returns prediction + `log_id` + `image_url`; `400` on invalid image |
| `POST /capture?label=<class>` | Collect Labeled Frame | Multipart `file` saved to `esp32_test_set/<label>/`; `400` if label invalid or image corrupt |
| `GET /latest` | Latest Prediction | Newest SQLite row with `probabilities` dict & `image_url`, or `{"available": false}` |
| `GET /latest-image` | Live Preview JPEG | Serves `captures/latest.jpg` (`image/jpeg`, `Cache-Control: no-store`, `404` if none) |
| `GET /images/{log_id}` | Historical JPEG | Serves `captures/log_{log_id}.jpg` (`image/jpeg`, `Cache-Control: no-store`, `404` if missing) |
| `GET /logs?limit=20` | Recent Prediction Logs | SQLite rows newest-first enriched with `image_url` |
| `GET /stats` | SQL Analytics | SQL `GROUP BY predicted_class` (`total_predictions`, `avg_inference_ms`, `by_class`) |
| `POST /save-doc-snapshot` | Save Annotated PNG | Renders `latest.jpg` + dark prediction banner to `assets/live_demo_<class>_<ts>.png` |
| `DELETE /logs/{log_id}` | Delete Single Log | Deletes SQLite row + `log_{log_id}.jpg` and atomically re-syncs `latest.jpg` (`404` if missing) |
| `DELETE /logs` | Clear All History | Truncates `predictions`, resets `sqlite_sequence`, and clears `captures/` JPEGs (`assets/` untouched) |

---

## Quick Start

### 1. Backend Setup & Run
```powershell
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt

# Run automated test suite (13 tests including real ONNX smoke test)
.\.venv\Scripts\pytest.exe -v

# Start FastAPI server on LAN
.\.venv\Scripts\python.exe -m uvicorn backend.app:app --host 0.0.0.0 --port 8000
```
Open `http://127.0.0.1:8000/` in a browser for the Live Monitor Dashboard.

> **Windows Firewall Note:** Ensure inbound TCP port `8000` is allowed on your active network profile (and no explicit Python `Block` rule overrides it) so LAN requests from the ESP32-S3 reach the server.

### 2. ESP32-S3-CAM Firmware Setup
1. Copy `firmware/esp32s3_cam_client/secrets.example.h` to `firmware/esp32s3_cam_client/secrets.h` (gitignored).
2. Set `WIFI_SSID`, `WIFI_PASS`, `SERVER_BASE_URL` (e.g., `http://<PC_LAN_IP>:8000`), and `DEVICE_ID`.
3. Flash `firmware/cam_diag/cam_diag.ino` first to confirm PSRAM & OV3660 initialization, then flash `firmware/esp32s3_cam_client/esp32s3_cam_client.ino` using Arduino CLI or Arduino IDE with the FQBN above.

---

## Repository Structure

```text
esp32s3-smartbin-vision/
├── assets/                          # Confusion matrices, benchmark chart, 2x2 showcase, demo snapshots
├── backend/
│   ├── __init__.py
│   ├── app.py                       # FastAPI endpoints, image persistence, live HTML dashboard
│   ├── database.py                  # Parameterized SQLite helpers & GROUP BY analytics
│   └── inference.py                 # ImageNet preprocessing & ONNX Runtime classifier
├── firmware/
│   ├── cam_diag/                    # Step A PSRAM + OV3660 pinout & JPEG diagnostic sketch
│   └── esp32s3_cam_client/          # Step B Wi-Fi IoT State Machine client + secrets.example.h
├── models/
│   ├── smartbin_mobilenetv2.onnx        # FP32 ONNX model (8.48 MB, opset 17)
│   ├── smartbin_mobilenetv2_int8.onnx   # Static INT8 quantized ONNX model (2.48 MB)
│   └── smartbin_mobilenetv2_metadata.json
├── notebooks/
│   └── 01_train_eval_onnx.ipynb     # Colab Pro L4 training, ONNX export & benchmark notebook
├── tests/
│   ├── conftest.py
│   └── test_api.py                  # 13 unit & integration tests (incl. real ONNX smoke test)
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Limitations & Future Work
- **Lighting & Background Domain Shift:** Real-world `QVGA (320×240)` captures under warm indoor lighting and cluttered backgrounds exhibit lower confidence (`84.96%` avg) than TrashNet's uniform studio white backgrounds (`94.72%` test accuracy), especially on translucent plastics and creased paper. Collecting more in-bin frames via `POST /capture?label=<class>` and running the notebook's Phase 2 fine-tuning cell can close this gap.
- **Transport Security:** The ESP32 client currently uses plain `HTTP` (`WiFiClient`) on a trusted local hotspot/LAN; production deployment outside a local subnet requires `WiFiClientSecure` with TLS certificate pinning and API token authentication.
- **On-Device Edge Inference:** While current inference runs on the local FastAPI host (`~18.7 ms` recorded end-to-end inference, `2.46 ms` FP32 / `1.87 ms` INT8 isolated CPU), the `2.48 MB` `smartbin_mobilenetv2_int8.onnx` artifact fits comfortably inside the ESP32-S3's `8 MB` OPI PSRAM, paving a direct roadmap to pure on-device inference via **ESP-DL** or **TensorFlow Lite Micro (INT8)** with zero Wi-Fi dependency.
