"""Validation for crossing-event CSV files."""
import pandas as pd

CLASSES = {'motorbike': 'Xe máy', 'car': 'Ô tô', 'truck': 'Xe tải', 'bus': 'Xe buýt'}
DIRECTIONS = {'toward': 'Về phía camera', 'away': 'Ra xa camera'}
COLUMNS = ['timestamp', 'track_id', 'class_name', 'direction']


def read_events(source):
    events = pd.read_csv(source, dtype={'track_id': 'string'})
    if not set(COLUMNS).issubset(events.columns):
        raise ValueError('CSV cần các cột timestamp, track_id, class_name, direction.')
    events = events[COLUMNS].copy()
    if events.empty or events.isna().any().any():
        raise ValueError('CSV phải có sự kiện và đầy đủ bốn trường cho mỗi dòng.')
    events['timestamp'] = pd.to_datetime(events['timestamp'], format='mixed')
    if events.timestamp.isna().any() or events.timestamp.dt.tz is not None:
        raise ValueError('timestamp phải là ngày giờ địa phương, không kèm múi giờ.')
    events['track_id'] = events.track_id.str.strip()
    if events.track_id.eq('').any():
        raise ValueError('ID xe không được để trống.')
    if not events.class_name.isin(CLASSES).all() or not events.direction.isin(DIRECTIONS).all():
        raise ValueError('Loại xe hoặc hướng đi không thuộc danh sách hỗ trợ.')
    return events.drop_duplicates().sort_values('timestamp')
