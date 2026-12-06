"""Preview multiple configured cameras. Run from project root:
python -m ai.scripts.run_multi_camera --config config/cameras.json
"""
import argparse, signal, threading, time
from collections import deque
import cv2
from ai.src.camera.camera_manager import CameraManager

frames = {}
lock = threading.Lock()
stop_event = threading.Event()

def on_frame(config, frame, timestamp):
    # Keep only the newest frame per camera to avoid unbounded queues/latency.
    with lock: frames[config.device_id] = (config.name, frame.copy(), timestamp)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='config/cameras.json')
    args = parser.parse_args()
    manager = CameraManager.from_json(args.config, on_frame)
    manager.start()
    print('Multi-camera preview started. Press q to quit.')
    try:
        while not stop_event.is_set():
            with lock: snapshot = list(frames.items())
            for device_id, (name, frame, _) in snapshot:
                cv2.imshow(f'{device_id} - {name}', frame)
            if cv2.waitKey(1) & 0xFF == ord('q'): break
            time.sleep(0.01)
    except KeyboardInterrupt: pass
    finally:
        manager.stop(); cv2.destroyAllWindows()
        print('Camera workers stopped.')
        print(manager.statuses())

if __name__ == '__main__': main()
