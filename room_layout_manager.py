"""Custom House / Room Layout Manager for WHO jumping (후점핑).

Non-destructive add-on module that solves heterogeneous elderly home layouts
for visiting caregivers (방문요양보호사) without modifying existing files:

  1. Single Source of Truth JSON schema for arbitrary room shapes:
     - Polygon floor plans (rectangular, L-shape ㄱ/ㄴ, corridor, split rooms)
     - Furniture items (bed, sofa, table, wardrobe, partition)
     - Functional zones (rest_zone, danger_zone / bathroom_audio, entry)
     - 1~2 mmWave radar mounts (position, height, tilt, aim -> exact yaw_deg)
  2. Automatic algorithm wiring:
     - `layout_to_fall_config()` derives `FallConfig.rest_zones` directly from
       beds/sofas and explicit rest zones (preventing bed/sofa lying false alarms).
     - `layout_to_radar_configs()` generates `RadarSensorConfig` list ready for
       `MultiRadarFusionEngine` and `save_radar_calibration()`.
     - `layout_to_world_roi()` computes bounding world ROI + polygon checks.
  3. Built-in Korean elderly housing templates & local JSON persistence under
     `data/room_layouts/` (kept separate from existing SQLite/PostgreSQL tables).
  4. Standalone FastAPI preview server (`python room_layout_manager.py --serve`)
     serving `room_layout_studio.html` and `/api/v1/room-layouts/*` endpoints.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import re
import time
import webbrowser
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from fall_detector import FallConfig
from multi_radar_fusion import RadarSensorConfig, save_radar_calibration

ROOT_DIR = Path(__file__).resolve().parent
DEFAULT_LAYOUT_DIR = ROOT_DIR / "data" / "room_layouts"
STUDIO_HTML_PATH = ROOT_DIR / "room_layout_studio.html"

SAFE_LAYOUT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")


# =====================================================================
# 1. Polygon & Geometry Utilities (Room World Coordinates in Meters)
# =====================================================================

def polygon_signed_area(polygon: Sequence[Sequence[float]]) -> float:
    """Signed area in y-down room coordinates (> 0 means clockwise)."""
    n = len(polygon)
    if n < 3:
        return 0.0
    total = 0.0
    for i in range(n):
        x1, y1 = float(polygon[i][0]), float(polygon[i][1])
        x2, y2 = float(polygon[(i + 1) % n][0]), float(polygon[(i + 1) % n][1])
        total += (x1 * y2) - (x2 * y1)
    return 0.5 * total


def polygon_area_m2(polygon: Sequence[Sequence[float]]) -> float:
    return round(abs(polygon_signed_area(polygon)), 2)


def ensure_clockwise_polygon(polygon: Sequence[Sequence[float]]) -> List[List[float]]:
    pts = [[round(float(p[0]), 3), round(float(p[1]), 3)] for p in polygon]
    if len(pts) >= 3 and polygon_signed_area(pts) < 0:
        pts.reverse()
    return pts


def polygon_bounds(polygon: Sequence[Sequence[float]]) -> Dict[str, float]:
    if not polygon:
        return {"x_min": 0.0, "x_max": 6.0, "y_min": 0.0, "y_max": 5.0, "width": 6.0, "depth": 5.0}
    xs = [float(p[0]) for p in polygon]
    ys = [float(p[1]) for p in polygon]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    return {
        "x_min": round(x_min, 3),
        "x_max": round(x_max, 3),
        "y_min": round(y_min, 3),
        "y_max": round(y_max, 3),
        "width": round(x_max - x_min, 3),
        "depth": round(y_max - y_min, 3),
    }


def point_in_polygon(x: float, y: float, polygon: Sequence[Sequence[float]]) -> bool:
    """Ray-casting point-in-polygon test (inclusive of edges)."""
    n = len(polygon)
    if n < 3:
        return False

    # Boundary tolerance check
    eps = 1e-6
    for i in range(n):
        x1, y1 = float(polygon[i][0]), float(polygon[i][1])
        x2, y2 = float(polygon[(i + 1) % n][0]), float(polygon[(i + 1) % n][1])
        cross = abs((y - y1) * (x2 - x1) - (x - x1) * (y2 - y1))
        if cross <= eps * (abs(x2 - x1) + abs(y2 - y1) + 1.0):
            if (min(x1, x2) - eps <= x <= max(x1, x2) + eps) and (min(y1, y2) - eps <= y <= max(y1, y2) + eps):
                return True

    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = float(polygon[i][0]), float(polygon[i][1])
        xj, yj = float(polygon[j][0]), float(polygon[j][1])
        intersects = ((yi > y) != (yj > y)) and (
            x < (xj - xi) * (y - yi) / ((yj - yi) + 1e-12) + xi
        )
        if intersects:
            inside = not inside
        j = i
    return inside


# =====================================================================
# 2. Data Model & Validation
# =====================================================================

REST_FURNITURE_KINDS = {"bed", "sofa"}
OCCLUDING_FURNITURE_KINDS = {"wardrobe", "partition", "cabinet", "fridge"}


@dataclass
class RoomLayout:
    layout_id: str
    subject_id: int
    subject_name: str
    room_name: str = "주 생활공간"
    template_type: str = "studio_rect"
    floor_color: str = "#eaf0f6"
    ceiling_height_m: float = 2.4
    polygon: List[List[float]] = field(default_factory=lambda: [[0.0, 0.0], [6.0, 0.0], [6.0, 5.0], [0.0, 5.0]])
    items: List[Dict[str, Any]] = field(default_factory=list)
    zones: List[Dict[str, Any]] = field(default_factory=list)
    radars: List[Dict[str, Any]] = field(default_factory=list)
    notes: str = ""
    updated_at: str = ""

    def validate(self) -> None:
        if not SAFE_LAYOUT_ID_RE.match(self.layout_id):
            raise ValueError(f"Invalid layout_id '{self.layout_id}'. Use letters, digits, '-' or '_'.")
        if int(self.subject_id) <= 0:
            raise ValueError("subject_id must be a positive integer.")
        if len(self.polygon) < 3:
            raise ValueError("Room polygon must have at least 3 vertices.")
        if polygon_area_m2(self.polygon) < 1.5:
            raise ValueError("Room floor area is too small (minimum 1.5 m^2).")
        self.polygon = ensure_clockwise_polygon(self.polygon)
        if not self.updated_at:
            self.updated_at = time.strftime("%Y-%m-%d %H:%M:%S")

    def to_dict(self) -> Dict[str, Any]:
        self.validate()
        bounds = polygon_bounds(self.polygon)
        rest_zones = extract_rest_zones(self)
        danger_zones = extract_danger_zones(self)
        radar_configs = layout_to_radar_configs(self)
        return {
            "schema_version": "1.0",
            "layout_id": self.layout_id,
            "subject_id": int(self.subject_id),
            "subject_name": self.subject_name,
            "room_name": self.room_name,
            "template_type": self.template_type,
            "floor_color": self.floor_color,
            "ceiling_height_m": round(float(self.ceiling_height_m), 2),
            "area_m2": polygon_area_m2(self.polygon),
            "bounds": bounds,
            "polygon": self.polygon,
            "items": copy.deepcopy(self.items),
            "zones": copy.deepcopy(self.zones),
            "radars": [
                {
                    **copy.deepcopy(r),
                    "yaw_deg": cfg.yaw_deg,
                }
                for r, cfg in zip(self.radars, radar_configs)
            ],
            "fall_detector_config": {
                "rest_zones": rest_zones,
                "danger_zones": danger_zones,
                "world_roi": layout_to_world_roi(self),
            },
            "radar_calibration": {
                "radars": [
                    {
                        "source_id": cfg.source_id,
                        "sensor_height_m": cfg.sensor_height_m,
                        "sensor_tilt_deg": cfg.sensor_tilt_deg,
                        "yaw_deg": cfg.yaw_deg,
                        "offset_xy": list(cfg.offset_xy),
                        "cfg_sensor_height_m": cfg.cfg_sensor_height_m,
                        "cfg_sensor_tilt_deg": cfg.cfg_sensor_tilt_deg,
                    }
                    for cfg in radar_configs
                ]
            },
            "notes": self.notes,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RoomLayout":
        raw_poly = data.get("polygon")
        if not raw_poly:
            w = float(data.get("w", 6.0))
            d = float(data.get("d", 5.0))
            raw_poly = [[0.0, 0.0], [w, 0.0], [w, d], [0.0, d]]
        layout = cls(
            layout_id=str(data.get("layout_id", f"CARE-{int(data.get('subject_id', 1)):03d}")),
            subject_id=int(data.get("subject_id", 1)),
            subject_name=str(data.get("subject_name", "신규 어르신")),
            room_name=str(data.get("room_name", "주 생활공간")),
            template_type=str(data.get("template_type", "custom_polygon")),
            floor_color=str(data.get("floor_color", "#eaf0f6")),
            ceiling_height_m=float(data.get("ceiling_height_m", 2.4)),
            polygon=[[float(p[0]), float(p[1])] for p in raw_poly],
            items=list(data.get("items", [])),
            zones=list(data.get("zones", [])),
            radars=list(data.get("radars", [])),
            notes=str(data.get("notes", "")),
            updated_at=str(data.get("updated_at", "")),
        )
        layout.validate()
        return layout


# =====================================================================
# 3. Algorithm Integration Converters (FallConfig & RadarSensorConfig)
# =====================================================================

def extract_rest_zones(layout: RoomLayout, margin_m: float = 0.12) -> List[Dict[str, Any]]:
    """
    Derive `FallConfig.rest_zones` automatically from bed/sofa items and explicit rest zones.
    A small padding (`margin_m`) absorbs typical mmWave torso localization jitter on bed edges.
    """
    rest_zones: List[Dict[str, Any]] = []
    for item in layout.items:
        kind = str(item.get("kind", "")).lower()
        is_rest = bool(item.get("is_rest_zone", kind in REST_FURNITURE_KINDS))
        if not is_rest:
            continue
        x = float(item.get("x", 0.0))
        y = float(item.get("y", item.get("z", 0.0)))
        w = float(item.get("w", 1.0))
        d = float(item.get("d", 1.0))
        rest_zones.append({
            "label": str(item.get("label", "침대" if kind == "bed" else "소파")),
            "source_kind": kind or "rest",
            "x_min": round(x - margin_m, 3),
            "x_max": round(x + w + margin_m, 3),
            "y_min": round(y - margin_m, 3),
            "y_max": round(y + d + margin_m, 3),
        })

    for zone in layout.zones:
        ztype = str(zone.get("type", "")).lower()
        if ztype == "rest":
            x = float(zone.get("x", 0.0))
            y = float(zone.get("y", zone.get("z", 0.0)))
            w = float(zone.get("w", 1.0))
            d = float(zone.get("d", 1.0))
            rest_zones.append({
                "label": str(zone.get("label", "휴식 구역")),
                "source_kind": "zone_rest",
                "x_min": round(x, 3),
                "x_max": round(x + w, 3),
                "y_min": round(y, 3),
                "y_max": round(y + d, 3),
            })
    return rest_zones


def extract_danger_zones(layout: RoomLayout) -> List[Dict[str, Any]]:
    """Extract bathroom/entry/threshold zones where audio sensor or rapid alert priority applies."""
    out: List[Dict[str, Any]] = []
    for zone in layout.zones:
        ztype = str(zone.get("type", "")).lower()
        if ztype in ("bathroom_audio", "danger", "entry"):
            x = float(zone.get("x", 0.0))
            y = float(zone.get("y", zone.get("z", 0.0)))
            w = float(zone.get("w", 1.0))
            d = float(zone.get("d", 1.0))
            out.append({
                "label": str(zone.get("label", "위험/보조 구역")),
                "type": ztype,
                "audio_sensor": bool(zone.get("audio_sensor", ztype == "bathroom_audio")),
                "x_min": round(x, 3),
                "x_max": round(x + w, 3),
                "y_min": round(y, 3),
                "y_max": round(y + d, 3),
            })
    return out


def layout_to_world_roi(layout: RoomLayout, padding_m: float = 0.25) -> Dict[str, float]:
    bounds = polygon_bounds(layout.polygon)
    return {
        "x_min": round(bounds["x_min"] - padding_m, 3),
        "x_max": round(bounds["x_max"] + padding_m, 3),
        "y_min": round(bounds["y_min"] - padding_m, 3),
        "y_max": round(bounds["y_max"] + padding_m, 3),
        "z_min": -0.35,
        "z_max": round(min(2.6, max(2.2, float(layout.ceiling_height_m))), 2),
    }


def layout_to_fall_config(
    layout: RoomLayout,
    confirm_immobility_sec: float = 3.0,
    rest_margin_m: float = 0.12,
) -> FallConfig:
    """Build a ready-to-use `FallConfig` with `rest_zones` derived from this household layout."""
    return FallConfig(
        confirm_immobility_sec=float(confirm_immobility_sec),
        rest_zones=extract_rest_zones(layout, margin_m=rest_margin_m),
    )


def layout_to_radar_configs(layout: RoomLayout) -> List[RadarSensorConfig]:
    """
    Convert room radar placements into exact `RadarSensorConfig` objects matching
    `multi_radar_fusion.py` (`SensorCoordinateTransform` & `RadarSensorConfig.yaw_from_aim`).
    """
    configs: List[RadarSensorConfig] = []
    for idx, r in enumerate(layout.radars, start=1):
        mx = float(r.get("x", 0.2))
        my = float(r.get("y", r.get("z", 0.2)))
        if "aim_x" in r and ("aim_y" in r or "aim_z" in r):
            ax = float(r["aim_x"])
            ay = float(r.get("aim_y", r.get("aim_z", my + 2.0)))
            yaw_deg = RadarSensorConfig.yaw_from_aim((mx, my), (ax, ay))
        else:
            yaw_deg = float(r.get("yaw_deg", 0.0))

        configs.append(
            RadarSensorConfig(
                source_id=str(r.get("source_id", f"radar-{idx}")),
                sensor_height_m=float(r.get("height_m", 2.0)),
                sensor_tilt_deg=float(r.get("tilt_deg", 15.0)),
                yaw_deg=yaw_deg,
                offset_xy=(round(mx, 3), round(my, 3)),
                cfg_sensor_height_m=float(r.get("cfg_sensor_height_m", 2.0)),
                cfg_sensor_tilt_deg=float(r.get("cfg_sensor_tilt_deg", 15.0)),
            )
        )
    return configs


def classify_room_location(layout: RoomLayout, x: float, y: float) -> Dict[str, Any]:
    """Classify a detected (x, y) world position against the room polygon, rest zones, and danger zones."""
    inside_room = point_in_polygon(x, y, layout.polygon)
    for rz in extract_rest_zones(layout):
        if rz["x_min"] <= x <= rz["x_max"] and rz["y_min"] <= y <= rz["y_max"]:
            return {
                "inside_room": inside_room,
                "zone_type": "rest",
                "zone_label": rz["label"],
                "suppress_lying_false_alarm": True,
            }
    for dz in extract_danger_zones(layout):
        if dz["x_min"] <= x <= dz["x_max"] and dz["y_min"] <= y <= dz["y_max"]:
            return {
                "inside_room": inside_room,
                "zone_type": dz["type"],
                "zone_label": dz["label"],
                "audio_sensor": dz["audio_sensor"],
                "suppress_lying_false_alarm": False,
            }
    return {
        "inside_room": inside_room,
        "zone_type": "floor" if inside_room else "outside",
        "zone_label": "일반 바닥 통로" if inside_room else "실내 영역 밖",
        "suppress_lying_false_alarm": False,
    }


# =====================================================================
# 4. Built-in Templates (Korean Elderly Single-Person Housing Patterns)
# =====================================================================

def get_builtin_templates() -> List[Dict[str, Any]]:
    return [
        {
            "template_id": "studio_rect",
            "title": "원룸 직사각형 (기본형)",
            "description": "침실과 생활공간이 한 방에 있는 가장 흔한 독거노인 원룸 구조 (6.0 × 5.0m)",
            "layout": RoomLayout(
                layout_id="TPL-STUDIO",
                subject_id=101,
                subject_name="신규 어르신 (원룸형)",
                room_name="원룸 생활공간",
                template_type="studio_rect",
                floor_color="#eaf0f6",
                polygon=[[0.0, 0.0], [6.0, 0.0], [6.0, 5.0], [0.0, 5.0]],
                items=[
                    {"id": "bed-1", "kind": "bed", "label": "침대", "orient": "y", "x": 0.35, "y": 2.45, "w": 1.45, "d": 2.10, "h": 0.50, "is_rest_zone": True},
                    {"id": "table-1", "kind": "table", "label": "식탁·책상", "x": 4.20, "y": 0.45, "w": 1.30, "d": 0.75, "h": 0.74, "is_rest_zone": False},
                    {"id": "wardrobe-1", "kind": "wardrobe", "label": "옷장", "x": 0.35, "y": 0.25, "w": 1.40, "d": 0.60, "h": 1.85, "is_rest_zone": False},
                ],
                zones=[
                    {"id": "z-entry", "type": "entry", "label": "현관 출입구", "x": 4.70, "y": 4.00, "w": 1.15, "d": 0.90},
                ],
                radars=[
                    {"source_id": "radar-1", "name": "Radar #1", "x": 0.20, "y": 0.20, "aim_x": 4.80, "aim_y": 4.20, "height_m": 2.0, "tilt_deg": 15.0},
                    {"source_id": "radar-2", "name": "Radar #2", "x": 5.80, "y": 4.80, "aim_x": 1.00, "aim_y": 1.00, "height_m": 2.0, "tilt_deg": 15.0},
                ],
            ).to_dict(),
        },
        {
            "template_id": "l_shape_kr",
            "title": "ㄱ자형 (복도·꺾임 구조)",
            "description": "벽이 꺾여 단일 레이더 사각지대가 크게 발생하는 ㄱ자 다각형 주거 구조",
            "layout": RoomLayout(
                layout_id="TPL-LSHAPE",
                subject_id=102,
                subject_name="신규 어르신 (ㄱ자형)",
                room_name="안방·거실 꺾임 공간",
                template_type="l_shape_kr",
                floor_color="#eef3f1",
                polygon=[[0.0, 0.0], [6.4, 0.0], [6.4, 5.4], [3.0, 5.4], [3.0, 2.7], [0.0, 2.7]],
                items=[
                    {"id": "bed-1", "kind": "bed", "label": "안방 침대", "orient": "x", "x": 0.30, "y": 0.35, "w": 2.00, "d": 1.40, "h": 0.50, "is_rest_zone": True},
                    {"id": "sofa-1", "kind": "sofa", "label": "거실 소파", "x": 4.70, "y": 2.95, "w": 1.35, "d": 1.85, "h": 0.65, "is_rest_zone": True},
                    {"id": "table-1", "kind": "table", "label": "거실 탁자", "x": 3.45, "y": 3.45, "w": 0.90, "d": 0.95, "h": 0.42, "is_rest_zone": False},
                ],
                zones=[
                    {"id": "z-bath", "type": "bathroom_audio", "label": "욕실 입구 (음향 연계)", "x": 4.95, "y": 0.15, "w": 1.30, "d": 1.25, "audio_sensor": True},
                ],
                radars=[
                    {"source_id": "radar-1", "name": "Radar #1", "x": 6.20, "y": 0.20, "aim_x": 0.80, "aim_y": 1.40, "height_m": 2.0, "tilt_deg": 15.0},
                    {"source_id": "radar-2", "name": "Radar #2", "x": 3.20, "y": 5.20, "aim_x": 5.60, "aim_y": 1.20, "height_m": 2.0, "tilt_deg": 15.0},
                ],
            ).to_dict(),
        },
        {
            "template_id": "split_living_bed",
            "title": "거실·안방 분리형 (가벽 포함)",
            "description": "중간 가벽/파티션으로 침실과 거실이 나뉘어 교차 2대 레이더가 효과적인 구조",
            "layout": RoomLayout(
                layout_id="TPL-SPLIT",
                subject_id=103,
                subject_name="신규 어르신 (분리형)",
                room_name="안방 + 거실",
                template_type="split_living_bed",
                floor_color="#ebf2ef",
                polygon=[[0.0, 0.0], [6.8, 0.0], [6.8, 4.4], [0.0, 4.4]],
                items=[
                    {"id": "bed-1", "kind": "bed", "label": "안방 침대", "orient": "x", "x": 0.35, "y": 0.45, "w": 1.95, "d": 1.40, "h": 0.48, "is_rest_zone": True},
                    {"id": "part-1", "kind": "partition", "label": "분리 가벽", "x": 3.15, "y": 0.00, "w": 0.16, "d": 2.15, "h": 1.90, "is_rest_zone": False},
                    {"id": "sofa-1", "kind": "sofa", "label": "거실 소파", "x": 4.20, "y": 0.45, "w": 1.85, "d": 0.80, "h": 0.65, "is_rest_zone": True},
                    {"id": "table-1", "kind": "table", "label": "거실 테이블", "x": 4.55, "y": 1.80, "w": 1.10, "d": 0.60, "h": 0.40, "is_rest_zone": False},
                ],
                zones=[
                    {"id": "z-entry", "type": "entry", "label": "현관", "x": 5.55, "y": 3.45, "w": 1.10, "d": 0.85},
                ],
                radars=[
                    {"source_id": "radar-1", "name": "Radar #1", "x": 0.20, "y": 4.20, "aim_x": 3.20, "aim_y": 0.80, "height_m": 2.0, "tilt_deg": 15.0},
                    {"source_id": "radar-2", "name": "Radar #2", "x": 6.60, "y": 4.20, "aim_x": 3.80, "aim_y": 0.80, "height_m": 2.0, "tilt_deg": 15.0},
                ],
            ).to_dict(),
        },
        {
            "template_id": "bath_adjacent",
            "title": "침실·욕실 인접형 (낙상 고위험)",
            "description": "침대에서 욕실로 이동하는 야간 동선에 낙상 위험 구역과 음향 센서를 연계한 구조",
            "layout": RoomLayout(
                layout_id="TPL-BATH",
                subject_id=104,
                subject_name="신규 어르신 (욕실 인접형)",
                room_name="침실·욕실 통로",
                template_type="bath_adjacent",
                floor_color="#eef1f6",
                polygon=[[0.0, 0.0], [6.2, 0.0], [6.2, 4.8], [0.0, 4.8]],
                items=[
                    {"id": "bed-1", "kind": "bed", "label": "침대", "orient": "y", "x": 0.35, "y": 2.20, "w": 1.45, "d": 2.05, "h": 0.48, "is_rest_zone": True},
                    {"id": "part-1", "kind": "partition", "label": "욕실 벽", "x": 4.45, "y": 0.00, "w": 0.16, "d": 1.20, "h": 1.90, "is_rest_zone": False},
                    {"id": "wardrobe-1", "kind": "wardrobe", "label": "서랍장", "x": 2.25, "y": 0.30, "w": 1.35, "d": 0.55, "h": 1.15, "is_rest_zone": False},
                ],
                zones=[
                    {"id": "z-bath", "type": "bathroom_audio", "label": "욕실 (음향·음성 감시)", "x": 4.62, "y": 0.05, "w": 1.52, "d": 1.85, "audio_sensor": True},
                    {"id": "z-danger", "type": "danger", "label": "욕실 문턱 낙상주의", "x": 3.55, "y": 1.30, "w": 1.05, "d": 1.00},
                ],
                radars=[
                    {"source_id": "radar-1", "name": "Radar #1", "x": 0.20, "y": 4.60, "aim_x": 4.20, "aim_y": 1.20, "height_m": 2.0, "tilt_deg": 15.0},
                    {"source_id": "radar-2", "name": "Radar #2", "x": 6.00, "y": 4.60, "aim_x": 1.20, "aim_y": 1.80, "height_m": 2.0, "tilt_deg": 15.0},
                ],
            ).to_dict(),
        },
        {
            "template_id": "compact_home",
            "title": "소형 단독·다세대 (ㄴ자 돌출형)",
            "description": "좁은 침실과 돌출된 현관/주방 통로가 붙어 있는 소형 단독·빌라 구조",
            "layout": RoomLayout(
                layout_id="TPL-COMPACT",
                subject_id=105,
                subject_name="신규 어르신 (소형 ㄴ자)",
                room_name="소형 침실·현관",
                template_type="compact_home",
                floor_color="#f3f1eb",
                polygon=[[0.0, 0.0], [4.6, 0.0], [4.6, 2.8], [5.8, 2.8], [5.8, 4.4], [0.0, 4.4]],
                items=[
                    {"id": "bed-1", "kind": "bed", "label": "침대", "orient": "y", "x": 2.85, "y": 0.35, "w": 1.45, "d": 1.95, "h": 0.48, "is_rest_zone": True},
                    {"id": "table-1", "kind": "table", "label": "주방 싱크·식탁", "x": 0.30, "y": 0.30, "w": 1.50, "d": 0.65, "h": 0.80, "is_rest_zone": False},
                ],
                zones=[
                    {"id": "z-entry", "type": "entry", "label": "현관 복도", "x": 4.60, "y": 2.90, "w": 1.15, "d": 1.40},
                ],
                radars=[
                    {"source_id": "radar-1", "name": "Radar #1", "x": 0.20, "y": 4.20, "aim_x": 4.00, "aim_y": 1.00, "height_m": 2.0, "tilt_deg": 15.0},
                ],
            ).to_dict(),
        },
    ]


# =====================================================================
# 5. Local JSON Persistence Store (Zero Impact on Existing DB)
# =====================================================================

class RoomLayoutStore:
    """Stores per-household room layouts as JSON files in `data/room_layouts/`."""

    def __init__(self, base_dir: str | Path = DEFAULT_LAYOUT_DIR):
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def _path_for(self, layout_id: str) -> Path:
        if not SAFE_LAYOUT_ID_RE.match(layout_id):
            raise ValueError(f"Invalid layout_id '{layout_id}'")
        return self.base_dir / f"{layout_id}.json"

    def list_layouts(self) -> List[Dict[str, Any]]:
        results: List[Dict[str, Any]] = []
        for fp in sorted(self.base_dir.glob("*.json")):
            try:
                data = json.loads(fp.read_text(encoding="utf-8"))
                results.append(RoomLayout.from_dict(data).to_dict())
            except Exception:
                continue
        return results

    def get_layout(self, layout_id: str) -> Optional[Dict[str, Any]]:
        fp = self._path_for(layout_id)
        if not fp.is_file():
            return None
        data = json.loads(fp.read_text(encoding="utf-8"))
        return RoomLayout.from_dict(data).to_dict()

    def get_layout_by_subject(self, subject_id: int) -> Optional[Dict[str, Any]]:
        for item in self.list_layouts():
            if int(item.get("subject_id", -1)) == int(subject_id):
                return item
        return None

    def save_layout(self, payload: Dict[str, Any], export_calibration_path: Optional[str | Path] = None) -> Dict[str, Any]:
        layout = RoomLayout.from_dict(payload)
        layout.updated_at = time.strftime("%Y-%m-%d %H:%M:%S")
        normalized = layout.to_dict()
        fp = self._path_for(layout.layout_id)
        fp.write_text(json.dumps(normalized, ensure_ascii=False, indent=2), encoding="utf-8")

        if export_calibration_path is not None:
            configs = layout_to_radar_configs(layout)
            if configs:
                save_radar_calibration(export_calibration_path, configs)
        return normalized

    def delete_layout(self, layout_id: str) -> bool:
        fp = self._path_for(layout_id)
        if fp.is_file():
            fp.unlink()
            return True
        return False


# =====================================================================
# 6. Optional Standalone FastAPI Studio Server (Port 8010 by default)
# =====================================================================

def create_studio_app(store_dir: str | Path = DEFAULT_LAYOUT_DIR):
    from fastapi import FastAPI, HTTPException
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import FileResponse, JSONResponse

    store = RoomLayoutStore(store_dir)
    app = FastAPI(title="후점핑 공간 배치 스튜디오 API", version="1.0.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
        allow_headers=["*"],
    )

    @app.get("/", include_in_schema=False)
    def serve_studio():
        if not STUDIO_HTML_PATH.is_file():
            raise HTTPException(status_code=404, detail="room_layout_studio.html not found")
        return FileResponse(STUDIO_HTML_PATH, media_type="text/html; charset=utf-8")

    @app.get("/api/v1/room-templates")
    def list_templates():
        return {"templates": get_builtin_templates()}

    @app.get("/api/v1/room-layouts")
    def list_layouts():
        return {"layouts": store.list_layouts()}

    @app.get("/api/v1/room-layouts/{layout_id}")
    def get_layout(layout_id: str):
        try:
            item = store.get_layout(layout_id)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from None
        if item is None:
            raise HTTPException(status_code=404, detail="Layout not found")
        return item

    @app.put("/api/v1/room-layouts/{layout_id}")
    def put_layout(layout_id: str, payload: Dict[str, Any]):
        merged = dict(payload)
        merged["layout_id"] = layout_id
        try:
            saved = store.save_layout(merged)
            return JSONResponse(status_code=200, content=saved)
        except (ValueError, TypeError, KeyError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from None

    @app.delete("/api/v1/room-layouts/{layout_id}")
    def delete_layout(layout_id: str):
        try:
            deleted = store.delete_layout(layout_id)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from None
        if not deleted:
            raise HTTPException(status_code=404, detail="Layout not found")
        return {"deleted": True, "layout_id": layout_id}

    return app


def main() -> int:
    parser = argparse.ArgumentParser(description="후점핑 가구별 2D/3D 공간 배치 스튜디오 서버")
    parser.add_argument("--serve", action="store_true", help="공간 배치 스튜디오 웹 서버 실행")
    parser.add_argument("--host", default="127.0.0.1", help="호스트 (기본: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8010, help="포트 (기본: 8010, 기존 8000 포트와 충돌 없음)")
    parser.add_argument("--open-browser", action="store_true", help="브라우저 자동 열기")
    args = parser.parse_args()

    if args.serve:
        import uvicorn

        url = f"http://{args.host}:{args.port}/"
        print("=" * 68)
        print(f"🏠 [후점핑] 가구별 2D/3D 공간 배치 스튜디오 시작: {url}")
        print(f"   • 레이아웃 JSON 저장 경로: {DEFAULT_LAYOUT_DIR}")
        print("   • 기존 care_dashboard.html (포트 8000)과 완전히 분리되어 동작합니다.")
        print("=" * 68)
        if args.open_browser:
            webbrowser.open(url)
        uvicorn.run(create_studio_app(), host=args.host, port=args.port, log_level="warning")
        return 0

    print("기본 템플릿 목록:")
    for tpl in get_builtin_templates():
        lay = tpl["layout"]
        print(
            f"  - {tpl['template_id']:18s} | {tpl['title']} "
            f"({lay['area_m2']} m², rest_zones={len(lay['fall_detector_config']['rest_zones'])}, "
            f"radars={len(lay['radars'])})"
        )
    print("\n실행 예시: python room_layout_manager.py --serve --open-browser")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
