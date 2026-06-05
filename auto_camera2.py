#!/usr/bin/env python3
"""
Arducam / USB camera streamer met manual en auto camera-instellingen.

Geen YOLO, geen CUDA, geen Torch.

Voorbeelden:

Manual mode:
    python camera_auto_settings.py --mode manual --exposure 700 --gain 200 --red-gain 1.2 --blue-gain 0.9

Auto mode:
    python camera_auto_settings.py --mode auto --auto-every 15 --target-brightness 90

Auto mode met adaptive target brightness:
    python camera_auto_settings.py --mode auto --target-mode adaptive --target-brightness 110

Met stream naar QGroundControl/controller:
    python camera_auto_settings.py --mode auto --stream --stream-ip 192.168.144.20 --stream-port 5600

Als het beeld zwart-wit is met een Arducam:
    python camera_auto_settings.py --arducam-convert --mode manual --show

Als de camera MJPG ondersteunt:
    python camera_auto_settings.py --pixelformat MJPG --mode manual --show

Opmerking:
    Sommige Jetson/Arducam properties werken beter via v4l2-ctl dan via cv2.CAP_PROP_*.
    Daarom ondersteunt deze code beide. Gebruik --use-v4l2 als je v4l2-controls wilt proberen.
"""

import argparse
import subprocess
import sys
import time
from dataclasses import dataclass
from typing import Optional
import os
from datetime import datetime
import cv2
import numpy as np


@dataclass
class CameraConfig:
    device: str
    pixelformat: Optional[str]
    width: int
    height: int
    fps: int
    mode: str
    arducam_convert: bool
    arducam_utils_path: Optional[str]
    use_v4l2: bool
    exposure_control: str
    gain_control: str
    auto_exposure_control: Optional[str]
    auto_exposure_off_value: Optional[int]
    print_camera_sets: bool
    show: bool
    stream: bool
    stream_ip: str
    stream_port: int
    stream_bitrate: int
    exposure: Optional[int]
    gain: Optional[int]
    brightness: Optional[int]
    contrast: Optional[int]
    red_gain: float
    green_gain: float
    blue_gain: float
    auto_every: int
    target_mode: str
    target_brightness: float
    min_target_brightness: float
    max_target_brightness: float
    target_roi_scale: float
    brightness_deadband: float
    min_exposure: int
    max_exposure: int
    min_gain: int
    max_gain: int
    exposure_step: int
    gain_step: int
    debug_overlay: bool
    marker_summary_path: Optional[str]
    marker_summary_max_age: float
    nucleus_status_path: Optional[str]
    nucleus_status_max_age: float
    rotate_debug_overlay: str
    controller_canvas: bool


def run_v4l2_set(device: str, control: str, value) -> bool:
    command = [
        "v4l2-ctl",
        "-d",
        device,
        f"--set-ctrl={control}={value}",
    ]
    try:
        subprocess.run(command, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return True
    except (FileNotFoundError, subprocess.CalledProcessError):
        return False


def run_v4l2_get(device: str, control: str):
    command = [
        "v4l2-ctl",
        "-d",
        device,
        f"--get-ctrl={control}",
    ]
    try:
        completed = subprocess.run(command, check=True, capture_output=True, text=True)
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None

    # Output is usually: "exposure: 700"
    text = completed.stdout.strip()
    if ":" not in text:
        return None

    _, value_text = text.split(":", 1)
    value_text = value_text.strip()
    try:
        if "." in value_text:
            return float(value_text)
        return int(value_text)
    except ValueError:
        return value_text


def set_camera_control(cap, cfg: CameraConfig, control_name: str, cv2_prop: Optional[int], value) -> bool:
    if value is None:
        return False

    ok = False
    if cfg.use_v4l2:
        ok = run_v4l2_set(cfg.device, control_name, value)

    if not ok and cv2_prop is not None:
        ok = bool(cap.set(cv2_prop, value))

    if cfg.print_camera_sets:
        print(f"set {control_name}={value} -> {'ok' if ok else 'failed'}")

    return ok


def get_camera_control(cap, cfg: CameraConfig, control_name: str, cv2_prop: Optional[int], fallback):
    if cfg.use_v4l2:
        value = run_v4l2_get(cfg.device, control_name)
        if value is not None:
            return value

    if cv2_prop is not None:
        value = cap.get(cv2_prop)
        if value != -1:
            return value

    return fallback


def clamp(value, minimum, maximum):
    return max(minimum, min(maximum, value))


def fourcc_from_string(value: str) -> int:
    if len(value) != 4:
        raise ValueError("pixelformat moet 4 tekens zijn, bijvoorbeeld MJPG, YUYV of GREY.")
    return cv2.VideoWriter_fourcc(value[0], value[1], value[2], value[3])


def create_arducam_utils(cfg: CameraConfig):
    if not cfg.arducam_convert:
        return None

    if cfg.arducam_utils_path:
        sys.path.insert(0, cfg.arducam_utils_path)

    try:
        from utils import ArducamUtils
    except ImportError as exc:
        raise RuntimeError(
            "Kon ArducamUtils niet importeren. Zet dit script naast de Arducam 'utils.py' "
            "of gebruik --arducam-utils-path /pad/naar/arducam/map."
        ) from exc

    device_number = int(cfg.device.replace("/dev/video", "")) if cfg.device.startswith("/dev/video") else int(cfg.device)
    return ArducamUtils(device_number)


def prepare_camera_frame(cap, frame, arducam_utils):
    if arducam_utils is not None:
        if arducam_utils.convert2rgb == 0:
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            frame = frame.reshape(height, width)
        return arducam_utils.convert(frame)

    # Zonder ArducamUtils maken we grayscale frames wel 3-kanaals,
    # zodat overlays/streaming werken. Echte kleur uit Bayer/raw vraagt ArducamUtils.
    if frame.ndim == 2:
        return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    if frame.ndim == 3 and frame.shape[2] == 1:
        return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    return frame


def apply_manual_settings(cap, cfg: CameraConfig):
    # Names for v4l2 controls can differ per camera.
    # Check supported names on Jetson with:
    #     v4l2-ctl -d /dev/video0 --list-ctrls
    if cfg.auto_exposure_control and cfg.auto_exposure_off_value is not None:
        set_camera_control(cap, cfg, cfg.auto_exposure_control, None, cfg.auto_exposure_off_value)

    if cfg.use_v4l2:
        set_camera_control(cap, cfg, "frame_rate", None, cfg.fps)

    set_camera_control(cap, cfg, cfg.exposure_control, cv2.CAP_PROP_EXPOSURE, cfg.exposure)
    set_camera_control(cap, cfg, cfg.gain_control, cv2.CAP_PROP_GAIN, cfg.gain)
    set_camera_control(cap, cfg, "brightness", cv2.CAP_PROP_BRIGHTNESS, cfg.brightness)
    set_camera_control(cap, cfg, "contrast", cv2.CAP_PROP_CONTRAST, cfg.contrast)


def apply_color_gains(frame, cfg: CameraConfig):
    if frame.ndim == 2:
        frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)

    b, g, r = cv2.split(frame)
    b = cv2.multiply(b, cfg.blue_gain)
    g = cv2.multiply(g, cfg.green_gain)
    r = cv2.multiply(r, cfg.red_gain)
    return cv2.merge([b, g, r])


def measure_brightness(frame) -> float:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return float(np.mean(gray))


def center_crop(frame, scale: float):
    scale = max(0.1, min(1.0, scale))
    height, width = frame.shape[:2]
    crop_width = int(width * scale)
    crop_height = int(height * scale)
    x1 = (width - crop_width) // 2
    y1 = (height - crop_height) // 2
    return frame[y1:y1 + crop_height, x1:x1 + crop_width]


def calculate_target_brightness(frame, cfg: CameraConfig) -> float:
    if cfg.target_mode == "fixed":
        return cfg.target_brightness

    roi = center_crop(frame, cfg.target_roi_scale)
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

    mean = float(np.mean(gray))
    std = float(np.std(gray))
    p95 = float(np.percentile(gray, 95))
    p99 = float(np.percentile(gray, 99))

    target = cfg.target_brightness

    # Washed-out highlights: aim darker so ArUco black/white edges remain visible.
    if p99 > 245:
        target -= 30
    elif p95 > 235:
        target -= 20

    # Murky or low-contrast image: brighten a little, but stay inside limits.
    if std < 18:
        target += 20
    elif std < 28:
        target += 10

    # If the center is already bright, avoid chasing an even brighter target.
    if mean > 155:
        target -= 15
    elif mean < 65:
        target += 15

    return float(clamp(target, cfg.min_target_brightness, cfg.max_target_brightness))


def auto_adjust_camera(cap, cfg: CameraConfig, frame, state):
    current_brightness = measure_brightness(frame)
    target = calculate_target_brightness(frame, cfg)
    error = target - current_brightness

    if abs(error) <= cfg.brightness_deadband:
        state["last_action"] = "hold"
        return state

    exposure = int(get_camera_control(cap, cfg, cfg.exposure_control, cv2.CAP_PROP_EXPOSURE, state["exposure"]))
    gain = int(get_camera_control(cap, cfg, cfg.gain_control, cv2.CAP_PROP_GAIN, state["gain"]))

    if current_brightness < target:
        # Eerst exposure verhogen. Als die op max zit, gain verhogen.
        if exposure < cfg.max_exposure:
            exposure = clamp(exposure + cfg.exposure_step, cfg.min_exposure, cfg.max_exposure)
            set_camera_control(cap, cfg, cfg.exposure_control, cv2.CAP_PROP_EXPOSURE, exposure)
            state["last_action"] = f"exposure up -> {exposure}"
        elif gain < cfg.max_gain:
            gain = clamp(gain + cfg.gain_step, cfg.min_gain, cfg.max_gain)
            set_camera_control(cap, cfg, cfg.gain_control, cv2.CAP_PROP_GAIN, gain)
            state["last_action"] = f"gain up -> {gain}"
        else:
            state["last_action"] = "too dark, limits reached"
    else:
        # Eerst gain verlagen voor minder ruis. Daarna exposure verlagen.
        if gain > cfg.min_gain:
            gain = clamp(gain - cfg.gain_step, cfg.min_gain, cfg.max_gain)
            set_camera_control(cap, cfg, cfg.gain_control, cv2.CAP_PROP_GAIN, gain)
            state["last_action"] = f"gain down -> {gain}"
        elif exposure > cfg.min_exposure:
            exposure = clamp(exposure - cfg.exposure_step, cfg.min_exposure, cfg.max_exposure)
            set_camera_control(cap, cfg, cfg.exposure_control, cv2.CAP_PROP_EXPOSURE, exposure)
            state["last_action"] = f"exposure down -> {exposure}"
        else:
            state["last_action"] = "too bright, limits reached"

    state["brightness"] = current_brightness
    state["target_brightness"] = target
    state["exposure"] = exposure
    state["gain"] = gain
    return state


def build_gstreamer_writer(cfg: CameraConfig):
    if cfg.controller_canvas:
        output_size = (cfg.width, cfg.height)
        flip = ""
    else:
        output_size = (cfg.width, cfg.height)
        flip = "videoflip method=counterclockwise ! "

    gst = (
        f"appsrc ! videoconvert ! {flip}"
        f"x264enc tune=zerolatency bitrate={cfg.stream_bitrate} speed-preset=ultrafast ! "
        "rtph264pay config-interval=1 pt=96 ! "
        f"udpsink host={cfg.stream_ip} port={cfg.stream_port}"
    )
    return cv2.VideoWriter(gst, cv2.CAP_GSTREAMER, 0, cfg.fps, output_size, True)


def read_marker_summary_label(cfg: CameraConfig):
    if not cfg.marker_summary_path:
        return None

    path = os.path.expanduser(cfg.marker_summary_path)
    try:
        age = time.time() - os.path.getmtime(path)
        if cfg.marker_summary_max_age > 0 and age > cfg.marker_summary_max_age:
            return "NO RECENT MARKER"

        with open(path, "r", encoding="utf-8") as file:
            rows = [line.strip().split("\t") for line in file if line.strip()]
    except OSError:
        return "NO_MARKER_SUMMARY_FILE"

    if len(rows) < 2:
        return "NO_MARKER_SUMMARY"

    header = rows[0]
    latest = rows[-1]
    columns = {name: index for index, name in enumerate(header)}

    def get_column(name, default=""):
        index = columns.get(name)
        if index is None or index >= len(latest):
            return default
        return latest[index]

    signal = get_column("signal", "UNKNOWN")
    marker_id = get_column("marker_id")
    score = get_column("combined_score")

    if marker_id:
        label = f"{signal}: ID {marker_id}"
    else:
        label = signal

    if score:
        label += f" score {score}"

    return label


def read_nucleus_status_label(cfg: CameraConfig):
    if not cfg.nucleus_status_path:
        return None

    path = os.path.expanduser(cfg.nucleus_status_path)
    try:
        age = time.time() - os.path.getmtime(path)
        if cfg.nucleus_status_max_age > 0 and age > cfg.nucleus_status_max_age:
            return "NO RECENT NUCLEUS"

        values = {}
        with open(path, "r", encoding="utf-8") as file:
            for line in file:
                if "=" not in line:
                    continue
                key, value = line.strip().split("=", 1)
                values[key] = value
    except OSError:
        return "NO NUCLEUS FILE"

    x = values.get("x", "?")
    y = values.get("y", "?")
    z = values.get("z", "?")
    return f"x:{x} y:{y} z:{z}"


def draw_debug_overlay(frame, cfg: CameraConfig, fps_value: float, brightness: float, state):
    if not cfg.debug_overlay:
        return frame

    marker_label = read_marker_summary_label(cfg)
    nucleus_label = read_nucleus_status_label(cfg)
    lines = [
        f"mode: {cfg.mode}",
        f"fps: {fps_value:.1f}",
        f"brightness: {brightness:.1f} target {state.get('target_brightness', cfg.target_brightness):.1f} ({cfg.target_mode})",
        f"exposure: {state.get('exposure')}",
        f"gain: {state.get('gain')}",
        f"last: {state.get('last_action', 'none')}",
        f"rgb gains: R {cfg.red_gain:.2f} G {cfg.green_gain:.2f} B {cfg.blue_gain:.2f}",
    ]
    if marker_label:
        lines.append(f"marker: {marker_label}")
    if nucleus_label:
        lines.append(f"nucleus: {nucleus_label}")

    x = 12
    y = 28
    for line in lines:
        cv2.putText(frame, line, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
        cv2.putText(frame, line, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        y += 24

    return frame


def rotate_frame_for_debug_overlay(frame, cfg: CameraConfig):
    if cfg.rotate_debug_overlay == "counterclockwise":
        return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return frame


def open_capture(cfg: CameraConfig):
    device = int(cfg.device) if cfg.device.isdigit() else cfg.device
    cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
    if not cap.isOpened():
        raise RuntimeError(f"Camera kon niet geopend worden: {cfg.device}")

    if cfg.pixelformat:
        cap.set(cv2.CAP_PROP_FOURCC, fourcc_from_string(cfg.pixelformat))

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.height)
    cap.set(cv2.CAP_PROP_FPS, cfg.fps)
    return cap

def make_controller_canvas(frame, cfg: CameraConfig, marker_label=None, nucleus_label=None, state=None, fps_value=0.0, brightness=0.0):
    canvas_w = cfg.width
    canvas_h = cfg.height
    canvas = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)

    # Rotate camera footage counterclockwise, then fit it inside the original stream size.
    rotated = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
    video_h, video_w = rotated.shape[:2]

    min_side_bar_width = 260
    max_video_w = max(1, canvas_w - min_side_bar_width * 2)
    scale = min(canvas_h / video_h, max_video_w / video_w)
    fitted_w = max(1, int(video_w * scale))
    fitted_h = max(1, int(video_h * scale))
    fitted = cv2.resize(rotated, (fitted_w, fitted_h))

    x_offset = (canvas_w - fitted_w) // 2
    y_offset = (canvas_h - fitted_h) // 2
    canvas[y_offset:y_offset + fitted_h, x_offset:x_offset + fitted_w] = fitted

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.65
    thickness = 2

    def draw_lines(lines, x, y, color=(255, 255, 255)):
        for line in lines:
            cv2.putText(canvas, line, (x, y), font, font_scale, color, thickness, cv2.LINE_AA)
            y += 32

    left_lines = [
        f"FPS: {fps_value:.1f}",
        f"BRIGHT: {brightness:.1f}",
        f"TARGET: {state.get('target_brightness', '') if state else ''}",
        f"EXP: {state.get('exposure') if state else ''}",
        f"GAIN: {state.get('gain') if state else ''}",
        f"MODE: {state.get('last_action', '') if state else ''}",
    ]

    right_lines = [
        "MARKER",
        marker_label or "NO DATA",
        "",
        "NUCLEUS",
        nucleus_label or "NO DATA",
    ]

    text_start_y = 50
    draw_lines(left_lines, 80, text_start_y)
    draw_lines(right_lines, x_offset + fitted_w + 15, text_start_y, color=(0, 255, 0))

    return canvas

def run(cfg: CameraConfig):
    cap = open_capture(cfg)
    arducam_utils = create_arducam_utils(cfg)
    if arducam_utils is not None and arducam_utils.convert2rgb == 0:
        cap.set(cv2.CAP_PROP_CONVERT_RGB, arducam_utils.convert2rgb)

    apply_manual_settings(cap, cfg)

    out = None
    if cfg.stream:
        out = build_gstreamer_writer(cfg)
        if not out.isOpened():
            print("Waarschuwing: GStreamer writer kon niet geopend worden.")
            out = None

    state = {
        "exposure": cfg.exposure if cfg.exposure is not None else cfg.min_exposure,
        "gain": cfg.gain if cfg.gain is not None else cfg.min_gain,
        "brightness": 0.0,
        "target_brightness": cfg.target_brightness,
        "last_action": "start",
    }
    
    # --- NIEUW: SETUP VOOR OPSLAAN FOTO'S ---
    save_path = os.path.expanduser("~/Vision_robosub/data/test_arucos/")
    last_photo_time = time.time()  # Houdt de tijd van de laatste foto bij
    # ----------------------------------------

    frame_counter = 0
    fps_counter = 0
    fps_value = 0.0
    fps_start = time.time()

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Geen frame ontvangen van camera.")
                break

            frame_counter += 1
            fps_counter += 1

            frame = prepare_camera_frame(cap, frame, arducam_utils)
            frame = cv2.resize(frame, (cfg.width, cfg.height))
            frame = apply_color_gains(frame, cfg)

            brightness = measure_brightness(frame)
            state["brightness"] = brightness

            if cfg.mode == "auto" and frame_counter % cfg.auto_every == 0:
                state = auto_adjust_camera(cap, cfg, frame, state)

            now = time.time()
            if now - fps_start >= 1.0:
                fps_value = fps_counter / (now - fps_start)
                fps_counter = 0
                fps_start = now
                print(
                    f"fps={fps_value:.1f} brightness={brightness:.1f} "
                    f"exposure={state.get('exposure')} gain={state.get('gain')} "
                    f"action={state.get('last_action')}",
                    end="\r",
                )
            
        
            #frame = draw_debug_overlay(frame, cfg, fps_value, brightness, state)
            
            marker_label = read_marker_summary_label(cfg)
            nucleus_label = read_nucleus_status_label(cfg)

            if cfg.controller_canvas:
                output_frame = make_controller_canvas(
                    frame,
                    cfg,
                    marker_label=marker_label,
                    nucleus_label=nucleus_label,
                    state=state,
                    fps_value=fps_value,
                    brightness=brightness,
                )
            else:
                output_frame = draw_debug_overlay(frame, cfg, fps_value, brightness, state)

            
            # --- NIEUW: ELKE 3 SECONDEN OPSLAAN ---
            current_time = time.time()
            if current_time - last_photo_time >= 3.0:
                # Genereer bestandsnaam op basis van datum en tijd
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = os.path.join(save_path, f"img_{timestamp}.jpg")
            
                # Sla het huidige frame op
                cv2.imwrite(filename, frame)
                #print(f"Foto opgeslagen: {filename}")
            
                last_photo_time = current_time
            # --------------------------------------    

            if out is not None:
                out.write(output_frame)

            if cfg.show:
                cv2.imshow("Camera auto settings", output_frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    finally:
        if out is not None:
            out.release()
        cap.release()
        cv2.destroyAllWindows()


def parse_args():
    parser = argparse.ArgumentParser(description="Camera streamer met manual/auto instellingen.")
    parser.add_argument("--device", default="/dev/video0", help="Camera device, bijvoorbeeld /dev/video0 of 0.")
    parser.add_argument("--pixelformat", default=None, help="Optioneel camera pixel format, bijvoorbeeld MJPG, YUYV of GREY.")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=800)
    parser.add_argument("--fps", type=int, default=30)

    parser.add_argument("--mode", choices=["manual", "auto"], default="manual")
    parser.add_argument("--arducam-convert", action="store_true", help="Gebruik ArducamUtils.convert voor raw/Bayer Arducam beelden.")
    parser.add_argument("--arducam-utils-path", default=None, help="Map waar Arducam utils.py staat, als import niet vanzelf werkt.")
    parser.add_argument("--use-v4l2", action="store_true", help="Gebruik v4l2-ctl voor exposure/gain/brightness/contrast.")
    parser.add_argument("--exposure-control", default="exposure", help="Naam van de v4l2 exposure control.")
    parser.add_argument("--gain-control", default="analogue_gain", help="Naam van de v4l2 gain control.")
    parser.add_argument("--auto-exposure-control", default=None, help="Naam van auto-exposure control, bijvoorbeeld exposure_auto of auto_exposure.")
    parser.add_argument("--auto-exposure-off-value", type=int, default=None, help="Waarde om auto-exposure uit te zetten, verschilt per camera.")
    parser.add_argument("--print-camera-sets", action="store_true", help="Print of elke camera control set gelukt is.")

    parser.add_argument("--show", action="store_true", help="Laat lokaal een preview window zien.")
    parser.add_argument("--debug-overlay", action="store_true", help="Toon camera-instellingen in beeld.")
    parser.add_argument(
        "--marker-summary-path",
        default="~/Vision_robosub/data/test_arucos_results/navigation_signals.txt",
        help="Pad naar navigation_signals.txt van image_batch.py voor marker label in de overlay.",
    )
    parser.add_argument(
        "--marker-summary-max-age",
        type=float,
        default=0.0,
        help="Na zoveel seconden wordt NO RECENT MARKER getoond. Gebruik 0 om altijd de laatste summary te tonen.",
    )
    parser.add_argument(
        "--nucleus-status-path",
        default="~/Vision_robosub/data/nucleus_status.txt",
        help="Pad naar statusbestand met nucleus x/y/z waarden.",
    )
    parser.add_argument(
        "--nucleus-status-max-age",
        type=float,
        default=2.0,
        help="Na zoveel seconden wordt NO RECENT NUCLEUS getoond. Gebruik 0 om altijd de laatste status te tonen.",
    )
    parser.add_argument(
        "--rotate-debug-overlay",
        choices=["none", "counterclockwise"],
        default="none",
        help="Roteer de lokale debug preview. De UDP stream draait al via GStreamer videoflip.",
    )
    parser.add_argument(
        "--controller-canvas",
        action="store_true",
        help="Maak een breed canvas met zwarte zijbalken voor controller-info.",
    )

    parser.add_argument("--stream", action="store_true", help="Stream via UDP/H264 naar controller.")
    parser.add_argument("--stream-ip", default="192.168.144.70")
    parser.add_argument("--stream-port", type=int, default=5600)
    parser.add_argument("--stream-bitrate", type=int, default=5000)

    parser.add_argument("--exposure", type=int, default=700)
    parser.add_argument("--gain", type=int, default=100)
    parser.add_argument("--brightness", type=int, default=None)
    parser.add_argument("--contrast", type=int, default=None)

    parser.add_argument("--red-gain", type=float, default=1.0)
    parser.add_argument("--green-gain", type=float, default=1.0)
    parser.add_argument("--blue-gain", type=float, default=1.0)

    parser.add_argument("--auto-every", type=int, default=15, help="Pas auto-instellingen elke N frames aan.")
    parser.add_argument("--target-mode", choices=["fixed", "adaptive"], default="fixed", help="Fixed gebruikt --target-brightness; adaptive past target aan op basis van het beeld.")
    parser.add_argument("--target-brightness", type=float, default=90.0)
    parser.add_argument("--min-target-brightness", type=float, default=75.0)
    parser.add_argument("--max-target-brightness", type=float, default=150.0)
    parser.add_argument("--target-roi-scale", type=float, default=0.5, help="Deel van het middenbeeld voor adaptive target, 0.1 tot 1.0.")
    parser.add_argument("--brightness-deadband", type=float, default=8.0)

    parser.add_argument("--min-exposure", type=int, default=2)
    parser.add_argument("--max-exposure", type=int, default=65535)
    parser.add_argument("--min-gain", type=int, default=100)
    parser.add_argument("--max-gain", type=int, default=1200)
    parser.add_argument("--exposure-step", type=int, default=500)
    parser.add_argument("--gain-step", type=int, default=25)

    args = parser.parse_args()
    return CameraConfig(**vars(args))


if __name__ == "__main__":
    config = parse_args()
    run(config)


