"""Multi-condition 3D Fall Detection & Sensor-to-Floor Coordinate Calibration.

Designed for TI IWR6843ISK 60GHz mmWave radar (and extensible to multi-radar world coordinates).

Multi-condition fall criteria (WHO jumping / 후점핑):
  1. Height drop       : Upper-body 90th-percentile world Z drops sharply (fast fall)
                         or steadily (slow fall / sliding against wall) from rolling baseline,
                         including drop-into-floor-occlusion when a horizontal desk/wall radar's
                         lower elevation beam loses dynamic returns as the person hits the floor.
  2. Descent velocity  : Vertical downward speed distinguishes abrupt fall from gentle sitting.
  3. Low floor posture : Post-drop upper-body height and centroid drop into floor zone (or floor occlusion).
  4. Post-fall stillness & strict recovery guard:
                         - While fallen/suspected on the floor, 0~2 dynamic radar points (motionless body)
                           NEVER causes false "standing recovery"; height stays latched at floor level
                           and counts toward post-fall immobility confirmation.
                         - Recovery back to NORMAL requires real multi-point upright radar returns
                           (>= min_recovery_points at >= recover_height_m sustained for recover_hold_sec)
                           or explicit caregiver reset.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np


# =====================================================================
# 1. Sensor-to-World(Floor) Coordinate Transform (1대 & 향후 2대 정합 공용)
# =====================================================================

class SensorCoordinateTransform:
    """
    Transform TI radar sensor-local (x_s, y_s, z_s) coordinates into room/floor world coordinates.
    """

    def __init__(
        self,
        sensor_height_m: float = 1.0,
        sensor_tilt_deg: float = 0.0,
        yaw_deg: float = 0.0,
        offset_xy: Tuple[float, float] = (0.0, 0.0),
    ):
        self.sensor_height_m = float(sensor_height_m)
        self.sensor_tilt_deg = float(sensor_tilt_deg)
        self.yaw_deg = float(yaw_deg)
        self.offset_x = float(offset_xy[0])
        self.offset_y = float(offset_xy[1])

        tilt_rad = math.radians(self.sensor_tilt_deg)
        self._cos_t = math.cos(tilt_rad)
        self._sin_t = math.sin(tilt_rad)

        yaw_rad = math.radians(self.yaw_deg)
        self._cos_y = math.cos(yaw_rad)
        self._sin_y = math.sin(yaw_rad)

    def sensor_to_world_xyz(self, xyz: np.ndarray | Tuple[float, float, float]) -> np.ndarray:
        x_s, y_s, z_s = float(xyz[0]), float(xyz[1]), float(xyz[2])
        y_level = y_s * self._cos_t + z_s * self._sin_t
        z_world = self.sensor_height_m - y_s * self._sin_t + z_s * self._cos_t
        x_world = x_s * self._cos_y - y_level * self._sin_y + self.offset_x
        y_world = x_s * self._sin_y + y_level * self._cos_y + self.offset_y
        return np.array([x_world, y_world, z_world], dtype=float)

    def sensor_to_world_points(self, points: Optional[np.ndarray]) -> np.ndarray:
        if points is None or len(points) == 0:
            return np.empty((0, 5), dtype=float)
        arr = np.asarray(points, dtype=float)
        if arr.ndim != 2 or arr.shape[1] < 3:
            return np.empty((0, 5), dtype=float)
        out = arr.copy()
        x_s = arr[:, 0]
        y_s = arr[:, 1]
        z_s = arr[:, 2]
        y_level = y_s * self._cos_t + z_s * self._sin_t
        z_world = self.sensor_height_m - y_s * self._sin_t + z_s * self._cos_t
        out[:, 0] = x_s * self._cos_y - y_level * self._sin_y + self.offset_x
        out[:, 1] = x_s * self._sin_y + y_level * self._cos_y + self.offset_y
        out[:, 2] = z_world
        return out

    def world_to_sensor_xyz(self, world_xyz: np.ndarray | Tuple[float, float, float]) -> np.ndarray:
        """Inverse transform from room/floor world (x_w, y_w, z_w) back to sensor-local (x_s, y_s, z_s)."""
        dx = float(world_xyz[0]) - self.offset_x
        dy = float(world_xyz[1]) - self.offset_y
        z_w = float(world_xyz[2])

        # Inverse yaw rotation
        x_s = dx * self._cos_y + dy * self._sin_y
        y_level = -dx * self._sin_y + dy * self._cos_y

        # Inverse elevation tilt & sensor mount height:
        # y_level = y_s * cos_t + z_s * sin_t
        # z_w - h = -y_s * sin_t + z_s * cos_t
        dz = z_w - self.sensor_height_m
        y_s = y_level * self._cos_t - dz * self._sin_t
        z_s = y_level * self._sin_t + dz * self._cos_t
        return np.array([x_s, y_s, z_s], dtype=float)

    @staticmethod
    def cfg_track_to_sensor_xyz(
        track_xyz: np.ndarray | Tuple[float, float, float],
        cfg_sensor_height_m: float,
        cfg_sensor_tilt_deg: float,
    ) -> np.ndarray:
        """Convert TI GTRACK world coordinates (transformed by .cfg sensorPosition) back to sensor-local frame."""
        x_t, y_t, z_t = float(track_xyz[0]), float(track_xyz[1]), float(track_xyz[2])
        dz = z_t - float(cfg_sensor_height_m)
        tilt_rad = math.radians(float(cfg_sensor_tilt_deg))
        cos_t = math.cos(tilt_rad)
        sin_t = math.sin(tilt_rad)
        y_s = y_t * cos_t - dz * sin_t
        z_s = y_t * sin_t + dz * cos_t
        return np.array([x_t, y_s, z_s], dtype=float)


def parse_sensor_position_cfg(cfg_path: str) -> Tuple[float, float]:
    """Read sensorPosition <height_m> <azim_tilt> <elev_tilt_deg> from TI .cfg file."""
    try:
        with open(cfg_path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                s = line.strip()
                if s.startswith("sensorPosition"):
                    parts = s.split()
                    if len(parts) >= 4:
                        return float(parts[1]), float(parts[3])
    except Exception:
        pass
    return 2.0, 15.0


# =====================================================================
# 2. Multi-Condition Fall Detector
# =====================================================================

@dataclass
class FallConfig:
    """Tunable parameters for multi-condition fall detection."""
    window_sec: float = 4.0
    fast_drop_window_sec: float = 2.0
    fast_drop_m: float = 0.42
    fast_drop_ratio: float = 0.68
    fast_vz_threshold_mps: float = 0.72

    # Floor-beam occlusion drop (desk/wall radar loses dynamic returns as body drops below lower FOV)
    occlusion_min_baseline_m: float = 1.12
    occlusion_drop_m: float = 0.32
    occlusion_max_height_m: float = 0.92
    occlusion_min_vz_mps: float = 0.42
    occlusion_min_empty_frames: int = 3

    slow_drop_m: float = 0.48
    slow_drop_ratio: float = 0.60
    slow_min_baseline_m: float = 1.12

    floor_top_height_m: float = 0.80
    floor_centroid_z_m: float = 0.65
    unambiguous_floor_top_m: float = 0.52
    standing_height_m: float = 1.18
    sitting_height_m: float = 0.78

    immobility_speed_mps: float = 0.18
    confirm_immobility_sec: float = 3.0

    # Strict recovery criteria: must have real clustered points proving person stood/sat back up
    min_recovery_points: int = 4
    recover_height_m: float = 0.98
    recover_median_z_m: float = 0.62
    suspect_recover_hold_sec: float = 0.8
    confirm_recover_hold_sec: float = 1.5
    suspect_timeout_sec: float = 7.0

    # Optional bed/sofa zones in world (x, y) coordinates
    rest_zones: List[Dict[str, float]] = field(default_factory=list)


@dataclass
class FallDetectionResult:
    state: str = "NORMAL"               # NORMAL | FALL_SUSPECTED | FALL_CONFIRMED
    fall_type: str = "NONE"             # NONE | FAST_FALL | SLOW_FALL
    posture: str = "NONE"               # NONE | STANDING | SITTING | LYING | FALLEN
    status_level: str = "NORMAL"        # NORMAL | WARNING | EMERGENCY
    height_top_m: float = 0.0
    centroid_z_m: float = 0.0
    baseline_height_m: float = 0.0
    height_drop_m: float = 0.0
    height_ratio: float = 1.0
    vertical_speed_mps: float = 0.0     # positive = downward
    immobility_sec: float = 0.0
    confidence: float = 0.0
    reason: str = ""
    newly_confirmed: bool = False
    fallen_position: Optional[Tuple[float, float, float]] = None

    def to_payload(self) -> Dict[str, object]:
        return {
            "state": self.state,
            "fall_type": self.fall_type,
            "posture": self.posture,
            "height_top_m": round(self.height_top_m, 2),
            "centroid_z_m": round(self.centroid_z_m, 2),
            "baseline_height_m": round(self.baseline_height_m, 2),
            "height_drop_m": round(self.height_drop_m, 2),
            "vertical_speed_mps": round(self.vertical_speed_mps, 2),
            "immobility_sec": round(self.immobility_sec, 1),
            "confidence": round(self.confidence, 2),
            "reason": self.reason,
        }


class MultiConditionFallDetector:
    """
    Frame-by-frame multi-condition fall detector using world/floor 3D coordinates.
    """

    def __init__(self, config: Optional[FallConfig] = None):
        self.cfg = config or FallConfig()
        # History of (timestamp_sec, height_top_m, centroid_z_m, speed_mps, has_live_cluster)
        self._history: deque[Tuple[float, float, float, float, bool]] = deque(maxlen=280)
        self._height_smooth: deque[float] = deque(maxlen=5)

        self.state: str = "NORMAL"
        self.fall_type: str = "NONE"
        self._suspect_since: Optional[float] = None
        self._immobile_since: Optional[float] = None
        self._recover_since: Optional[float] = None
        self._suspect_baseline_m: float = 0.0
        self._suspect_peak_vz: float = 0.0
        self._latched_low_height_m: float = 0.35
        self._fallen_xy: Optional[Tuple[float, float]] = None
        self._last_valid_time: Optional[float] = None
        self._empty_cluster_streak: int = 0
        self._live_top_history: deque[Tuple[float, float, float]] = deque(maxlen=12)

    def reset(self) -> None:
        self._history.clear()
        self._height_smooth.clear()
        self.state = "NORMAL"
        self.fall_type = "NONE"
        self._suspect_since = None
        self._immobile_since = None
        self._recover_since = None
        self._suspect_baseline_m = 0.0
        self._suspect_peak_vz = 0.0
        self._latched_low_height_m = 0.35
        self._fallen_xy = None
        self._last_valid_time = None
        self._empty_cluster_streak = 0
        self._live_top_history.clear()

    def _in_rest_zone(self, x: float, y: float) -> bool:
        for zone in self.cfg.rest_zones:
            if (
                zone.get("x_min", -1e9) <= x <= zone.get("x_max", 1e9)
                and zone.get("y_min", -1e9) <= y <= zone.get("y_max", 1e9)
            ):
                return True
        return False

    def _measure_live_point_cloud_heights(
        self,
        live_world_pc: Optional[np.ndarray],
    ) -> Tuple[int, Optional[float], Optional[float]]:
        """Return (valid_z_count, p90_z, median_z) strictly from current frame's real point cloud."""
        if live_world_pc is None or len(live_world_pc) == 0:
            return 0, None, None
        arr = np.asarray(live_world_pc, dtype=float)
        if arr.ndim != 2 or arr.shape[1] < 3:
            return 0, None, None
        z_vals = arr[:, 2]
        z_vals = z_vals[(z_vals >= -0.4) & (z_vals <= 2.4)]
        n = int(len(z_vals))
        if n == 0:
            return 0, None, None
        p90 = float(np.percentile(z_vals, 90)) if n >= 3 else float(np.max(z_vals))
        med = float(np.median(z_vals))
        return n, max(0.0, min(2.3, p90)), max(0.0, min(2.3, med))

    def _classify_posture(self, height_top: float, centroid_z: float) -> str:
        if self.state == "FALL_CONFIRMED":
            return "FALLEN"
        if self.state == "FALL_SUSPECTED":
            return "LYING"
        if height_top >= self.cfg.standing_height_m:
            return "STANDING"
        if height_top >= self.cfg.sitting_height_m and centroid_z >= self.cfg.floor_centroid_z_m:
            return "SITTING"
        return "LYING"

    def _compute_vertical_speed(self, now_sec: float, current_top: float, lookback_sec: float = 0.65) -> float:
        """Return positive downward vertical velocity (m/s) measured against ~lookback_sec ago."""
        best_sample: Optional[Tuple[float, float]] = None
        best_diff = 1e9
        for ts, h_top, _, _, _ in reversed(self._history):
            dt = now_sec - ts
            if dt < 0.20:
                continue
            if dt > lookback_sec + 0.45:
                break
            diff = abs(dt - lookback_sec)
            if diff < best_diff:
                best_diff = diff
                best_sample = (dt, h_top)
        if best_sample is None:
            return 0.0
        dt, h_prev = best_sample
        return max(0.0, (h_prev - current_top) / dt)

    def _compute_recent_vertical_change_rate(self, now_sec: float, current_top: float) -> float:
        """Short-window (~0.35s) vertical change rate for post-fall immobility detection."""
        for ts, h_top, _, _, _ in reversed(self._history):
            dt = now_sec - ts
            if dt >= 0.30:
                return abs(h_top - current_top) / dt
        return 0.0

    def _rolling_baseline(self, now_sec: float, window_sec: float) -> float:
        vals = [h_top for ts, h_top, _, _, has_pc in self._history if (now_sec - ts) <= window_sec and has_pc]
        if not vals:
            vals = [h_top for ts, h_top, _, _, _ in self._history if (now_sec - ts) <= window_sec]
        if not vals:
            return 0.0
        return float(np.percentile(vals, 90))

    def _recent_lowest_live_measurement(self, now_sec: float, lookback_sec: float = 1.6) -> Optional[Tuple[float, float]]:
        """Return (timestamp, lowest_h_top) among recent live-cluster frames."""
        candidates = [
            (ts, h_top)
            for ts, h_top, _, _, has_pc in self._history
            if (now_sec - ts) <= lookback_sec and has_pc
        ]
        if not candidates:
            return None
        return min(candidates, key=lambda item: item[1])

    def update(
        self,
        now_sec: float,
        target_info_world: Dict[str, object],
        world_pc: Optional[np.ndarray] = None,
        ti_max_z_world: Optional[float] = None,
    ) -> FallDetectionResult:
        """
        Process one radar frame in world/floor coordinates and update the fall state machine.
        IMPORTANT: `world_pc` should be the CURRENT frame's real clustered point cloud (not held buffer)
        so that motionless floor occlusion (0 points) is never mistaken for standing recovery.
        """
        pc_count, pc_p90_z, pc_med_z = self._measure_live_point_cloud_heights(world_pc)
        has_live_cluster = pc_count >= 3
        target_id = target_info_world.get("id")

        # Keep fallen state latched even if Kalman tracker drops out while person lies motionless on floor!
        if target_id is None and self.state in ("FALL_SUSPECTED", "FALL_CONFIRMED") and not has_live_cluster:
            if self.state == "FALL_SUSPECTED":
                if self._immobile_since is None:
                    self._immobile_since = now_sec
                immobile_dur = now_sec - self._immobile_since
                newly_confirmed = False
                if immobile_dur >= self.cfg.confirm_immobility_sec:
                    self.state = "FALL_CONFIRMED"
                    newly_confirmed = True
                status_level = "EMERGENCY" if self.state == "FALL_CONFIRMED" else "WARNING"
                posture = "FALLEN" if self.state == "FALL_CONFIRMED" else "LYING"
                fx, fy = self._fallen_xy if self._fallen_xy is not None else (0.0, 1.2)
                reason = (
                    f"낙상 확정 ({'일반' if self.fall_type == 'FAST_FALL' else '저속'}): "
                    f"{self._suspect_baseline_m:.2f}m→바닥 무동작 {immobile_dur:.1f}초"
                    if self.state == "FALL_CONFIRMED"
                    else f"낙상 의심 감시 중 (바닥 무동작 {immobile_dur:.1f}/{self.cfg.confirm_immobility_sec:.1f}초)"
                )
                return FallDetectionResult(
                    state=self.state,
                    fall_type=self.fall_type,
                    posture=posture,
                    status_level=status_level,
                    height_top_m=self._latched_low_height_m,
                    centroid_z_m=max(0.15, self._latched_low_height_m * 0.6),
                    baseline_height_m=self._suspect_baseline_m,
                    height_drop_m=max(0.0, self._suspect_baseline_m - self._latched_low_height_m),
                    immobility_sec=immobile_dur,
                    confidence=0.92 if self.state == "FALL_CONFIRMED" else 0.72,
                    reason=reason,
                    newly_confirmed=newly_confirmed,
                    fallen_position=(fx, fy, max(0.15, self._latched_low_height_m * 0.6)),
                )
            else:
                if self._immobile_since is None:
                    self._immobile_since = now_sec
                immobile_dur = now_sec - self._immobile_since
                fx, fy = self._fallen_xy if self._fallen_xy is not None else (0.0, 1.2)
                return FallDetectionResult(
                    state="FALL_CONFIRMED",
                    fall_type=self.fall_type,
                    posture="FALLEN",
                    status_level="EMERGENCY",
                    height_top_m=self._latched_low_height_m,
                    centroid_z_m=max(0.15, self._latched_low_height_m * 0.6),
                    baseline_height_m=self._suspect_baseline_m,
                    height_drop_m=max(0.0, self._suspect_baseline_m - self._latched_low_height_m),
                    immobility_sec=immobile_dur,
                    confidence=0.95,
                    reason=f"낙상 응급 상태 지속 (바닥 무동작 {immobile_dur:.1f}초)",
                    newly_confirmed=False,
                    fallen_position=(fx, fy, max(0.15, self._latched_low_height_m * 0.6)),
                )

        if target_id is None and not has_live_cluster:
            if self._last_valid_time is not None and (now_sec - self._last_valid_time) > 8.0:
                self.reset()
            return FallDetectionResult(state="NORMAL", posture="NONE", status_level="NORMAL")

        self._last_valid_time = now_sec
        x = float(target_info_world.get("x", 0.0))
        y = float(target_info_world.get("y", 0.0))
        centroid_z = float(target_info_world.get("z", 0.0))
        speed = float(target_info_world.get("speed", 0.0))
        horiz_speed = float(target_info_world.get("horiz_speed", speed))

        # Height estimation: NEVER synthesize fake upright height from coasting centroid when fallen/suspected!
        if has_live_cluster and pc_p90_z is not None:
            self._empty_cluster_streak = 0
            raw_top = max(pc_p90_z, ti_max_z_world) if (ti_max_z_world is not None and 0.0 <= ti_max_z_world <= 2.4) else pc_p90_z
            self._height_smooth.append(raw_top)
            height_top = float(np.median(self._height_smooth))
            self._live_top_history.append((now_sec, height_top, raw_top))
        elif self.state in ("FALL_SUSPECTED", "FALL_CONFIRMED"):
            self._empty_cluster_streak += 1
            # Person is lying still on the floor with 0~2 dynamic radar reflections: hold latched floor height!
            height_top = self._latched_low_height_m
            centroid_z = min(centroid_z, max(0.18, self._latched_low_height_m * 0.65))
            speed = 0.0
        else:
            self._empty_cluster_streak += 1
            if pc_p90_z is not None:
                raw_top = pc_p90_z
            elif self._height_smooth:
                raw_top = float(self._height_smooth[-1])
            else:
                raw_top = max(0.0, min(2.3, centroid_z + 0.25))
            self._height_smooth.append(raw_top)
            height_top = float(np.median(self._height_smooth))

        # Prune stale history beyond window_sec + 1.5s
        cutoff = now_sec - (self.cfg.window_sec + 1.5)
        while self._history and self._history[0][0] < cutoff:
            self._history.popleft()

        baseline_fast = self._rolling_baseline(now_sec, self.cfg.fast_drop_window_sec)
        baseline_full = self._rolling_baseline(now_sec, self.cfg.window_sec)
        baseline = max(baseline_fast, baseline_full, self._suspect_baseline_m if self.state != "NORMAL" else 0.0)
        vz_down = self._compute_vertical_speed(now_sec, height_top, lookback_sec=0.65)
        recent_vz_abs = self._compute_recent_vertical_change_rate(now_sec, height_top)

        self._history.append((now_sec, height_top, centroid_z, speed, has_live_cluster))

        height_drop = max(0.0, baseline - height_top) if baseline > 0 else 0.0
        height_ratio = (height_top / baseline) if baseline > 0.2 else 1.0
        effective_body_z = min(centroid_z, pc_med_z) if (has_live_cluster and pc_med_z is not None) else centroid_z
        is_low_posture = (
            (
                height_top <= self.cfg.floor_top_height_m
                and (
                    effective_body_z <= self.cfg.floor_centroid_z_m
                    or height_top <= self.cfg.unambiguous_floor_top_m
                )
            )
            or (self.state in ("FALL_SUSPECTED", "FALL_CONFIRMED") and not has_live_cluster)
        )
        is_immobile = (
            (not has_live_cluster and self.state in ("FALL_SUSPECTED", "FALL_CONFIRMED"))
            or ((horiz_speed <= self.cfg.immobility_speed_mps) and (recent_vz_abs < 0.28))
        )
        in_rest = self._in_rest_zone(x, y)

        # Strict upright recovery check: requires REAL multi-point upright radar returns!
        real_upright_evidence = (
            pc_count >= self.cfg.min_recovery_points
            and pc_p90_z is not None
            and pc_p90_z >= self.cfg.recover_height_m
            and (pc_med_z is None or pc_med_z >= self.cfg.recover_median_z_m)
        )

        newly_confirmed = False
        reason = ""

        # --- State transitions ---
        if self.state == "NORMAL":
            fast_vz_req = self.cfg.fast_vz_threshold_mps * (1.35 if in_rest else 1.0)
            fast_drop_hit = (
                has_live_cluster
                and baseline_fast >= 0.95
                and (baseline_fast - height_top) >= self.cfg.fast_drop_m
                and (height_top / max(baseline_fast, 0.2)) <= self.cfg.fast_drop_ratio
                and vz_down >= fast_vz_req
                and is_low_posture
            )
            slow_drop_hit = (
                has_live_cluster
                and not in_rest
                and baseline_full >= self.cfg.slow_min_baseline_m
                and (baseline_full - height_top) >= self.cfg.slow_drop_m
                and (height_top / max(baseline_full, 0.2)) <= self.cfg.slow_drop_ratio
                and is_low_posture
            )
            occlusion_drop_hit = False
            occlusion_loss_ts: Optional[float] = None
            if (
                not has_live_cluster
                and not in_rest
                and self._empty_cluster_streak >= self.cfg.occlusion_min_empty_frames
                and baseline_full >= self.cfg.occlusion_min_baseline_m
                and len(self._live_top_history) >= 3
            ):
                last_live_ts, last_live_smooth_h, last_live_raw_h = self._live_top_history[-1]
                prev1_ts, _, prev1_raw_h = self._live_top_history[-2]
                prev2_ts, _, prev2_raw_h = self._live_top_history[-3]
                time_since_loss = now_sec - last_live_ts
                # Collect live frames within 0.70s prior to beam loss
                window_live = [
                    (ts_l, raw_h_l)
                    for ts_l, _, raw_h_l in self._live_top_history
                    if 0.0 <= (last_live_ts - ts_l) <= 0.70
                ]
                start_ts, start_raw_h = max(window_live, key=lambda item: item[1]) if window_live else (prev2_ts, prev2_raw_h)
                dt_descent = max(0.09, last_live_ts - start_ts)
                vz_raw_descent = (start_raw_h - last_live_raw_h) / dt_descent if last_live_ts > start_ts else 0.0

                # Only trigger inside active sensing zone right after a real monotonic descent into lower beam edge
                in_active_fov = (-1.35 <= x <= 1.35) and (0.35 <= y <= 2.40)
                monotonic_descent = (
                    (prev2_raw_h + 0.02 >= prev1_raw_h)
                    and (prev1_raw_h + 0.02 >= last_live_raw_h)
                    and ((start_raw_h - last_live_raw_h) >= self.cfg.occlusion_drop_m)
                )
                low_edge_h = min(last_live_smooth_h, last_live_raw_h)
                drop_before_loss = baseline_full - low_edge_h
                vz_at_loss = max(
                    vz_raw_descent,
                    self._compute_vertical_speed(last_live_ts, low_edge_h, lookback_sec=0.55),
                )
                if (
                    in_active_fov
                    and 0.15 <= time_since_loss <= 1.20
                    and monotonic_descent
                    and low_edge_h <= self.cfg.occlusion_max_height_m
                    and drop_before_loss >= self.cfg.occlusion_drop_m
                    and vz_at_loss >= self.cfg.occlusion_min_vz_mps
                ):
                    occlusion_drop_hit = True
                    occlusion_loss_ts = last_live_ts
                    height_top = min(low_edge_h, 0.45)
                    vz_down = max(vz_down, vz_at_loss)

            if fast_drop_hit or slow_drop_hit or occlusion_drop_hit:
                self.state = "FALL_SUSPECTED"
                self.fall_type = "FAST_FALL" if (fast_drop_hit or occlusion_drop_hit) else "SLOW_FALL"
                self._suspect_since = occlusion_loss_ts if occlusion_loss_ts is not None else now_sec
                self._suspect_baseline_m = baseline_fast if fast_drop_hit else baseline_full
                self._suspect_peak_vz = vz_down
                self._latched_low_height_m = min(height_top, 0.55)
                self._fallen_xy = (x, y)
                if occlusion_drop_hit and occlusion_loss_ts is not None:
                    self._immobile_since = occlusion_loss_ts
                else:
                    self._immobile_since = now_sec if is_immobile else None
                self._recover_since = None
                reason = (
                    f"{'급격' if self.fall_type == 'FAST_FALL' else '저속'} 높이 하강 감지 "
                    f"({self._suspect_baseline_m:.2f}m→{height_top:.2f}m, 하강속도 {vz_down:.2f}m/s)"
                )

        elif self.state == "FALL_SUSPECTED":
            self._suspect_peak_vz = max(self._suspect_peak_vz, vz_down)
            if has_live_cluster and height_top < self._latched_low_height_m:
                self._latched_low_height_m = max(0.20, height_top)
            if has_live_cluster and is_low_posture:
                self._fallen_xy = (x, y)

            # Strict recovery check: ONLY clears when real multi-point upright cluster returns!
            if real_upright_evidence:
                if self._recover_since is None:
                    self._recover_since = now_sec
                elif (now_sec - self._recover_since) >= self.cfg.suspect_recover_hold_sec:
                    self.state = "NORMAL"
                    self.fall_type = "NONE"
                    self._suspect_since = None
                    self._immobile_since = None
                    self._recover_since = None
                    self._suspect_baseline_m = 0.0
                    self._fallen_xy = None
                    reason = "일상 동작 기립 복귀 확인 (오탐 차단)"
            else:
                self._recover_since = None
                if is_low_posture and is_immobile:
                    if self._immobile_since is None:
                        self._immobile_since = now_sec
                    immobile_dur = now_sec - self._immobile_since
                    if immobile_dur >= self.cfg.confirm_immobility_sec:
                        self.state = "FALL_CONFIRMED"
                        newly_confirmed = True
                        reason = (
                            f"낙상 확정 ({'일반' if self.fall_type == 'FAST_FALL' else '저속'}): "
                            f"{self._suspect_baseline_m:.2f}m→{self._latched_low_height_m:.2f}m + 바닥 무동작 {immobile_dur:.1f}초"
                        )
                    else:
                        reason = f"낙상 의심 감시 중 (바닥 무동작 {immobile_dur:.1f}/{self.cfg.confirm_immobility_sec:.1f}초)"
                else:
                    self._immobile_since = None
                    if self._suspect_since is not None and (now_sec - self._suspect_since) >= self.cfg.suspect_timeout_sec:
                        self.state = "NORMAL"
                        self.fall_type = "NONE"
                        self._suspect_since = None
                        self._suspect_baseline_m = 0.0
                        self._fallen_xy = None
                        reason = "움직임 지속으로 낙상 의심 해제"
                    else:
                        reason = "낙상 의심: 자세/무동작 확인 중"

        elif self.state == "FALL_CONFIRMED":
            # Stay FALLEN indefinitely until real multi-point upright cluster proves person stood back up!
            if real_upright_evidence:
                if self._recover_since is None:
                    self._recover_since = now_sec
                elif (now_sec - self._recover_since) >= self.cfg.confirm_recover_hold_sec:
                    self.state = "NORMAL"
                    self.fall_type = "NONE"
                    self._suspect_since = None
                    self._immobile_since = None
                    self._recover_since = None
                    self._suspect_baseline_m = 0.0
                    self._fallen_xy = None
                    reason = "기립 복귀 확인 (정상 전환)"
                else:
                    hold_rem = self.cfg.confirm_recover_hold_sec - (now_sec - self._recover_since)
                    reason = f"낙상 응급 유지 중 (기립 복귀 확인 대기 {hold_rem:.1f}초)"
            else:
                self._recover_since = None
                height_top = min(height_top, self._latched_low_height_m) if not has_live_cluster else height_top
                immobile_dur = (now_sec - self._immobile_since) if self._immobile_since else self.cfg.confirm_immobility_sec
                reason = f"낙상 응급 상태 지속 (높이 {height_top:.2f}m, 무동작 {immobile_dur:.1f}초)"

        immobility_sec = (
            (now_sec - self._immobile_since)
            if (self._immobile_since is not None and self.state != "NORMAL")
            else 0.0
        )

        if self.state == "NORMAL":
            confidence = 0.0
        else:
            drop_score = min(1.0, height_drop / max(self.cfg.fast_drop_m, 0.1))
            vel_score = min(1.0, self._suspect_peak_vz / max(self.cfg.fast_vz_threshold_mps, 0.1))
            posture_score = 1.0 if is_low_posture else 0.2
            still_score = min(1.0, immobility_sec / max(self.cfg.confirm_immobility_sec, 0.1))
            confidence = 0.35 * drop_score + 0.20 * vel_score + 0.20 * posture_score + 0.25 * still_score
            if self.state == "FALL_CONFIRMED":
                confidence = max(confidence, 0.88)

        status_level = (
            "EMERGENCY"
            if self.state == "FALL_CONFIRMED"
            else ("WARNING" if self.state == "FALL_SUSPECTED" else "NORMAL")
        )
        posture = self._classify_posture(height_top, centroid_z)
        fallen_pos = (
            (
                self._fallen_xy[0] if self._fallen_xy else x,
                self._fallen_xy[1] if self._fallen_xy else y,
                max(0.15, min(centroid_z, 0.35)),
            )
            if self.state in ("FALL_SUSPECTED", "FALL_CONFIRMED")
            else None
        )

        return FallDetectionResult(
            state=self.state,
            fall_type=self.fall_type,
            posture=posture,
            status_level=status_level,
            height_top_m=height_top,
            centroid_z_m=centroid_z,
            baseline_height_m=baseline,
            height_drop_m=height_drop,
            height_ratio=height_ratio,
            vertical_speed_mps=vz_down,
            immobility_sec=immobility_sec,
            confidence=confidence,
            reason=reason,
            newly_confirmed=newly_confirmed,
            fallen_position=fallen_pos,
        )
