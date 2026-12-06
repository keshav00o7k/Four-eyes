# SIH26245 Multi-camera setup

## What this package adds
- A `CameraManager` that starts one capture worker per enabled camera.
- USB camera index and RTSP/RTSPS/HTTP/HTTPS stream inputs through OpenCV.
- Per-camera IDs/status/reconnect counters and exponential reconnect backoff.
- A bounded latest-frame pattern in the preview runner (one latest frame per camera).
- Environment-variable expansion for stream URLs; embedded URL credentials are rejected.
- Optional `allowed_hosts` allowlist to reduce accidental connections to unintended hosts.

## Important compatibility boundaries
- Android/iPhone cameras: use a reputable phone streaming application or a controlled gateway that exposes an RTSP/RTSPS stream. Native WebRTC ingestion is **not** implemented in this package.
- ONVIF: ONVIF discovery/profile negotiation is **not** implemented yet. For now, configure the camera's RTSP stream URL manually. ONVIF support can be added as a separate adapter after the camera vendor/model is known.
- Not every CCTV supports RTSP/ONVIF. Confirm the device supports a compatible stream and that the edge computer can reach it on the LAN.
- OpenCV capture is best-effort. Concurrent stream capacity depends on CPU, network, camera codec and resolution. Start with 1-2 cameras and measure FPS/latency before scaling.
- This is a camera-ingestion and preview layer. It does not yet run each frame through `EdgePipeline`: that pipeline currently owns one `CameraCapture` and does not expose a public `process_frame(frame, camera_id)` interface. Do not claim multi-camera AI inference is integrated until that refactor is completed.

## Windows setup
Run from the `SIH26245` project root in PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements/requirements.txt
Copy-Item config/cameras.example.json config/cameras.json
```

Edit `config/cameras.json`. For USB, set `source` to `0`, `1`, etc. For network cameras, set `source` to `${CCTV_001_RTSP_URL}` and define that environment variable in the same PowerShell session:

```powershell
$env:CCTV_001_RTSP_URL = 'rtsp://CAMERA_IP:554/STREAM_PATH'
python -m ai.scripts.run_multi_camera --config config/cameras.json
```

Do not put actual passwords in JSON, source control, logs or screenshots. Prefer a protected OS secret store; environment variables are a development convenience, not a complete production secret-management solution.

## Phone camera
Connect the phone and edge computer to the same trusted LAN. Configure a phone camera streaming app to expose an RTSP stream, then add it as a camera entry with a unique `device_id`. Use a strong stream password and network segmentation. Do not expose camera streams directly to the public internet.

## Security notes
- Restrict `allowed_hosts` to the camera IPs expected on your network.
- Use a dedicated camera VLAN or firewall rules to limit stream access.
- Use RTSPS/HTTPS if the camera supports it; ordinary RTSP is generally unencrypted.
- Keep camera credentials out of Git and rotate them if exposed.
- The manager accepts only RTSP/RTSPS/HTTP/HTTPS URLs (or integer USB indexes); it rejects embedded URL usernames/passwords.
- The manager does not perform ONVIF discovery, device identity attestation, stream encryption upgrades or production-grade secret storage.
- Stop the manager cleanly before shutdown. Camera reconnection does not replace backend device authentication or HMAC request signing.

## Current project integration next step
Refactor `EdgePipeline` so model initialization is shared and frame processing is exposed as a method such as `process_frame(frame, camera_context)`. Maintain per-camera tamper reference, instructor polygon, outbox identity and health state. Then call that method from the `CameraManager` callback. Do not share a single tamper reference or instructor zone across cameras unless their configurations are identical.
