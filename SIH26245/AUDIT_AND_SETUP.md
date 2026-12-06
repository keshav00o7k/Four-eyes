# SIH26245 — corrected project package

## What was changed
1. Applied Patch 01 observation packager compatibility (`create_payload`, sample/tamper kinds, optional evidence, backward-compatible wrapper).
2. Applied Patch 02 persistent camera reference enrollment and fail-closed pipeline gate.
3. Changed object detector NMS to class-aware NMS so overlapping detections from different classes do not suppress one another.
4. Corrected COCO class ID 62 label from `monitor` to `tv`. COCO class 62 is a TV; it is not a dedicated computer-monitor class.
5. Replaced the project `.gitignore` with UTF-8 text and excluded virtual environments, Git history, SQLite observations, logs and raw runtime frames from this distribution.
6. Added isolated unit tests for the observation packager and retained the tamper-reference tests.

## Clean installation (Windows PowerShell)
Run from the project root:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements/requirements.txt
python -m unittest discover -s tests -v
python -m compileall -q ai
```

Python 3.11 is recommended for a predictable environment; install the requirements in a fresh virtual environment. Use a fresh environment; do not copy the old `.venv`.

## Camera enrollment
Open the pipeline/camera in a trusted, correctly positioned classroom. After `pipeline.open()`, call `pipeline.register_camera_reference()` once, then start normal observations. The reference is saved under `ai/data/camera_reference.npz`. Protect this file with Windows filesystem permissions. Re-enroll only after an authorized physical camera repositioning.

## Important unresolved limitations
- The supplied ONNX file is YOLOv8n COCO, not a custom SIH26245 model. It cannot reliably identify the requested custom classes `seat`, `pc`, and `machine`. COCO ID 62 is `tv`; class remapping does not train new capabilities. The supplied dataset has no usable labels, so custom model training/validation is not complete.
- The backend implementation was not included in the supplied ZIP. Backend HMAC verification, replay protection, authorization, TLS enforcement and server-side schema validation therefore remain unverified and must be implemented/tested in the actual backend.
- The mock backend is for local testing only. Do not expose it to a network or deploy it.
- Camera reference ORB comparison is heuristic, not cryptographic camera attestation or replay-proof liveness detection. Physical camera testing is required.
- Face blurring is not formally verified anonymization. Do not transmit evidence until a dedicated privacy QA gate and test set are implemented.
- Monitor/seat/slot analytics, tracking, operability and automatic network outbox delivery are not fully integrated into the main pipeline in this package.
- No claim is made that this package is production-secure. A full backend, physical-camera and adversarial security assessment remains necessary.

## Test scope
The included tests cover packager payload behavior and tamper reference persistence/validation with synthetic frames. They do not exercise ONNX inference, the physical camera, the real backend, HMAC verification at the server, face anonymization quality or production deployment.
