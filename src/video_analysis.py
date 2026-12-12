"""Headless traffic video processing used by the benchmark and integration tests."""
from contextlib import closing, contextmanager, nullcontext
from math import ceil, isfinite
from functools import lru_cache
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from subprocess import DEVNULL, PIPE, Popen, TimeoutExpired, run
import os
from tempfile import TemporaryDirectory
from time import monotonic
from collections import Counter
from threading import RLock
import json

import pandas as pd

from src.flow_candles import counts_by_elapsed, flow_candles, video_time
from src.traffic_analytics import TrafficAnalytics, validate_profile
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CLASSES = {'xe_may': 'motorbike', 'xe_hoi': 'car', 'xe_tai': 'truck', 'bus': 'bus'}
EVENT_FIELDS = ['timestamp', 'track_id', 'class_name', 'direction']
HIDE_CONSOLE = 0x08000000 if os.name == 'nt' else 0


def camera_profile(size, calibrated=False):
    if calibrated:
        return validate_profile(json.loads((ROOT/'results/pilot_camera_density/zones.json').read_text()))
    w, h = map(int, size)
    return {'frame_size': [w, h], 'zones': {'visible_area': [[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]]}}


def draw_analytics(frame, engine, measurement):
    for name, poly in engine.polygons['zones'].items():
        cv2.polylines(frame, [poly.astype(np.int32)], True, (0, 210, 255), 2)
        xy = tuple(poly[0].astype(int))
        count = next(z['total'] for z in measurement['zones'] if z['zone'] == name)
        cv2.putText(frame, f'{name}: {count}', xy, cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 210, 255), 2)
    for kind, color in [('entry_gates', (80, 240, 80)), ('exit_gates', (255, 120, 80))]:
        for name, poly in engine.polygons[kind].items():
            cv2.polylines(frame, [poly.astype(np.int32)], True, color, 2)
    active = {a['track_id'] for a in engine.alerts if measurement['zones'][0]['time_s']-a['time_s'] <= 3}
    for row in measurement['tracks']:
        if row['parked'] or row['track_id'] in active:
            label = 'PARKING' if row['parked'] else 'CHECK'
            cv2.putText(frame, f"{label} #{row['track_id']}", (int(row['x']), int(row['y'])),
                        cv2.FONT_HERSHEY_SIMPLEX, .8, (0, 0, 255), 2)
    return frame


def zone_forecast(zones):
    return zones[zones.time_s >= zones.time_s.max() - 60].groupby('zone').total.mean()


def inference_device():
    import torch
    return 'cuda:0' if torch.cuda.is_available() else 'cpu'


def detector_resource(model_path):
    import numpy as np
    from ultralytics import YOLO
    model = YOLO(model_path)
    device = inference_device()
    model.predict(np.zeros((384, 640, 3), dtype=np.uint8), imgsz=(384, 640),
                  device=device, quantize=16 if device != 'cpu' else None, verbose=False)
    return model, RLock()


def video_info(video):
    import cv2

    with closing_capture(video, cv2) as capture:
        fps = capture.get(cv2.CAP_PROP_FPS)
        total_frames = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        if not capture.isOpened() or not isfinite(fps) or fps <= 0 or not isfinite(total_frames) or total_frames <= 0:
            raise ValueError('Không đọc được thông tin video.')
        size = (capture.get(cv2.CAP_PROP_FRAME_WIDTH), capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    return fps, total_frames, size


@lru_cache(maxsize=1)
def nvenc_available(ffmpeg):
    """Check encoder and driver support before streaming any frames."""
    try:
        result = run(
            [ffmpeg, '-hide_banner', '-loglevel', 'error', '-f', 'lavfi', '-i',
             'color=s=320x240:r=24', '-frames:v', '1', '-c:v', 'h264_nvenc',
             '-preset', 'p1', '-f', 'null', '-'],
            stdin=DEVNULL, stdout=DEVNULL, stderr=DEVNULL, timeout=8,
            creationflags=HIDE_CONSOLE,
        )
    except (OSError, TimeoutExpired):
        return False
    return result.returncode == 0


@contextmanager
def annotated_encoder(path, size, fps, device):
    from imageio_ffmpeg import get_ffmpeg_exe

    ffmpeg = get_ffmpeg_exe()
    width, height = size
    if device.startswith('cuda') and nvenc_available(ffmpeg):
        codec = ['-c:v', 'h264_nvenc', '-preset', 'p1', '-tune', 'll', '-cq', '25', '-bf', '0']
    else:
        codec = ['-c:v', 'libx264', '-preset', 'ultrafast', '-crf', '25', '-threads', '2']
    command = [
        ffmpeg, '-nostdin', '-loglevel', 'error', '-y',
        '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{width}x{height}',
        '-r', str(fps), '-i', '-', '-an', *codec,
        '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(path),
    ]
    with Popen(command, stdin=PIPE, stdout=DEVNULL, creationflags=HIDE_CONSOLE) as encoder:
        try:
            yield encoder.stdin
        finally:
            try:
                encoder.stdin.close()
            finally:
                if encoder.wait():
                    raise RuntimeError('Không thể mã hóa video đã nhận diện.')


def run_video(package: Path, video: Path, seconds: int | None, preview, status, chart,
              *, calibrated: bool, record: bool, clock0: str, processing_height: int = 480, stride: int = 2,
              analytics_settings=None, model_loader=None):
    import cv2
    fps, total_frames, size = video_info(video)
    if calibrated and size != (1920, 1080):
        raise ValueError('Cấu hình vạch đếm yêu cầu video 1920×1080 của camera demo.')
    settings = dict(analytics_settings or {})
    profile = settings.pop('profile', None) or camera_profile(size, calibrated)
    if tuple(profile['frame_size']) != tuple(size):
        raise ValueError('Kích thước cấu hình camera phải trùng video; hãy hiệu chỉnh lại tọa độ.')
    analytics = TrafficAnalytics(profile, **settings)
    spec = spec_from_file_location('person_a_pipeline', package / 'src/traffic_pipeline.py')
    pipeline_module = module_from_spec(spec)
    spec.loader.exec_module(pipeline_module)
    duration = total_frames / fps
    limit = duration if seconds is None else min(duration, seconds)
    status.caption(f'Thời lượng video {video_time(duration)} · Đang tải mô hình')
    events, alerts = [], []
    zone_samples, motion_samples, quality_counts = [], [], Counter()
    last_sample_second = -1
    started = monotonic()
    next_preview = started
    frame_count = 0
    first_frame_at = None
    candles_drawn = 0
    visible_total = 0
    recording = None
    scale = min(1, processing_height / size[1], (processing_height * 16 / 9) / size[0])
    output_size = tuple(max(2, int(dimension * scale) // 2 * 2) for dimension in size)
    # Keep 480p playback while using a smaller detector input for the fast mode.
    inference_scale = min(1, 640 / max(output_size)) if processing_height == 480 else 1
    model_size = tuple(max(32, ceil(dimension * inference_scale / 32) * 32)
                       for dimension in reversed(output_size))
    inference_size = tuple(max(2, round(dimension * inference_scale)) for dimension in output_size)
    load_model = model_loader if model_loader is not None else detector_resource
    model, model_lock = load_model(str(package / 'models/best_v2.pt'))
    with model_lock, TemporaryDirectory(prefix='traffic_tracker_') as temp:
        pipeline = pipeline_module.TrafficPipeline(
            str(package / 'models/best_v2.pt'), clock0=clock0,
            cfg={'wrongway_enabled': calibrated, 'count_line_y': 600 if calibrated else int(size[1] * 600 / 1080),
                 'imgsz': model_size, 'inference_size': inference_size, 'device': inference_device(),
                 'half': True, 'stride': stride},
            tracker_yaml=str(Path(temp) / 'bytetrack.yaml'),
            model=model,
        )
        frame_limit = max(1, ceil(limit * fps / stride))
        movie_path = Path(temp) / 'annotated.mp4'
        encoder = annotated_encoder(movie_path, output_size, fps / stride, pipeline.device) if record else nullcontext()
        with encoder as writer:
            with closing(pipeline.run(str(video), max_frames=frame_limit, annotate=True)) as frames:
                for frame_count, result in enumerate(frames, 1):
                    measurement = analytics.update(result['time_s'], result['tracks'])
                    quality_counts.update(row['quality'] for row in measurement['tracks'])
                    if int(result['time_s']) != last_sample_second:
                        zone_samples.extend(measurement['zones'])
                        motion_samples.extend(dict(time_s=result['time_s'], **row) for row in measurement['tracks'])
                        last_sample_second = int(result['time_s'])
                    result['annotated'] = draw_analytics(result['annotated'], analytics, measurement)
                    visible_total += len(result['tracks'])
                    events.extend(result['new_events'])
                    alerts.extend(result['new_alerts'])
                    now = monotonic()
                    if first_frame_at is None:
                        first_frame_at = now
                    refresh = now >= next_preview or frame_count == frame_limit
                    if refresh or writer is not None:
                        frame = result['annotated']
                        if frame.shape[1::-1] != output_size:
                            frame = cv2.resize(frame, output_size, interpolation=cv2.INTER_AREA)
                        if writer is not None:
                            writer.write(frame.tobytes())
                        if refresh:
                            preview.image(frame, channels='BGR', width='stretch', alt='Khung hình với hộp nhận diện phương tiện')
                            status.caption(f"{pipeline.device} · {frame_count / (now - started):.1f} FPS xử lý · "
                                           f"{len(events)} lượt qua vạch · {len(alerts)+len(analytics.alerts)} cảnh báo · "
                                           + ' / '.join(f"{z['zone']}: {z['total']} xe" for z in measurement['zones']))
                            next_preview = now + 0.25
                    complete_candles = int(result['time_s'] // 10)
                    if complete_candles > candles_drawn:
                        render_demo_candles(chart, events, result['time_s'])
                        candles_drawn = complete_candles
        if record and frame_count:
            recording = movie_path.read_bytes()
    if frame_count == 0:
        raise ValueError('Video không có khung hình đã xử lý.')
    processing_seconds = monotonic() - first_frame_at
    covered = min(limit, result['time_s'] + stride / fps)
    if candles_drawn == 0 or int(covered // 10) > candles_drawn:
        render_demo_candles(chart, events, covered)
    crossings = pd.DataFrame([
        {'timestamp': row['timestamp'], 'track_id': row['track_id'],
         'class_name': CLASSES[row['loai']], 'direction': row['huong']}
        for row in events
    ], columns=EVENT_FIELDS)
    return {'crossings': crossings, 'alerts': pd.DataFrame(alerts), 'device': pipeline.device,
            'frames': frame_count, 'elapsed': monotonic() - started,
            'processing_fps': (frame_count - 1) / max(processing_seconds, 1e-9),
            'sample_fps': fps / stride, 'stride': stride,
            'last_frame': cv2.resize(result['annotated'], output_size, interpolation=cv2.INTER_AREA),
            'position': covered, 'events': events, 'duration': duration,
            'visible_average': visible_total / frame_count, 'recording': recording,
            'calibrated': calibrated, 'zone_samples': zone_samples, 'motion_samples': motion_samples,
            'analytics_alerts': analytics.alerts, 'movements': analytics.movements,
            'quality_counts': dict(quality_counts), 'profile': profile}


def render_demo_candles(container, events, covered):
    samples = counts_by_elapsed(events, covered, sample_seconds=2)
    if len(samples) < 5:
        container.info('Cần đủ 10 giây video để hiển thị nến đầu tiên.')
        return
    figure = flow_candles(samples, 5, elapsed_axis=True)
    figure.update_yaxes(title='Lượt qua vạch / 2 giây', rangemode='tozero')
    container.plotly_chart(figure, width='stretch', key=f'video_flow_{len(samples) // 5}')


@contextmanager
def closing_capture(path, cv2):
    capture = cv2.VideoCapture(str(path))
    try:
        yield capture
    finally:
        capture.release()
