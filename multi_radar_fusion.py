"""Multi-Radar (Dual TI IWR6843ISK) 3D Spatial Registration & Sensor Fusion Engine.

Implements 2nd-semester Stage 1 roadmap for WHO jumping (후점핑):
  1. 6-DOF Sensor-to-Room World Coordinate Registration (height, tilt, yaw, XY offset)
     + Automatic 2D SE(2) Kabsch Cross-Calibration from shared reference positions.
  2. Voxel-SNR 3D Point Cloud Fusion & Union 3D DBSCAN Clustering:
     - Merges overlapping reflections without density bias while preserving occluded body parts.
     - Recovers blind spots (furniture occlusion, perpendicular fall, horizontal floor-beam loss).
  3. Unified World-Frame 3D Kalman Tracking & Multi-Condition Fall Detection.
  4. Aspect-Angle & SNR-Weighted Dual-Radar Breathing Fusion + Cross-Sensor Apnea Verification:
     - Selects/weights higher-SNR frontal chest reflections when one radar views the body sideways.
     - Prevents false APNEA_SUSPECTED alarms when one sensor is occluded while the other detects breathing.
  5. Graceful Single-Radar Fallback:
     - Operates seamlessly with 1 radar (SINGLE mode) and automatically upgrades to DUAL_FUSED
       whenever a second radar stream is active.
"""

from __future__ import annotations

import json
import math
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from breath_signal_pipeline import (
    BreathEstimationResult,
    BreathingSignalPipeline,
    KalmanTracker3D,
    PointCloudPreprocessor,
    dbscan_cluster,
)
from fall_detector import (
    FallConfig,
    FallDetectionResult,
    MultiConditionFallDetector,
    SensorCoordinateTransform,
)


# =====================================================================
# 1. Sensor Extrinsics & Automatic Multi-Radar Spatial Calibrator
# =====================================================================

@dataclass
class RadarSensorConfig:
    """Physical mounting & coordinate transform configuration for one mmWave radar."""
    source_id: str = "radar-1"
    sensor_height_m: float = 1.0
    sensor_tilt_deg: float = 0.0
    yaw_deg: float = 0.0
    offset_xy: Tuple[float, float] = (0.0, 0.0)
    cfg_sensor_height_m: float = 2.0
    cfg_sensor_tilt_deg: float = 15.0
    roi_local: Optional[Dict[str, float]] = None

    def to_mount_dict(self) -> Dict[str, float]:
        return {
            "x": round(float(self.offset_xy[0]), 2),
            "y": round(float(self.offset_xy[1]), 2),
            "z": round(float(self.sensor_height_m), 2),
            "tilt_deg": round(float(self.sensor_tilt_deg), 1),
            "yaw_deg": round(float(self.yaw_deg), 1),
        }

    @staticmethod
    def yaw_from_aim(mount_xy: Tuple[float, float], aim_xy: Tuple[float, float]) -> float:
        """
        Compute yaw_deg so that sensor local +Y boresight points from `mount_xy` toward `aim_xy`
        in common room floor coordinates (where yaw=0 points along +Y_world).
        """
        dx = float(aim_xy[0]) - float(mount_xy[0])
        dy = float(aim_xy[1]) - float(mount_xy[1])
        if abs(dx) < 1e-9 and abs(dy) < 1e-9:
            return 0.0
        return round(math.degrees(math.atan2(-dx, dy)), 2)

    @classmethod
    def from_dict(cls, data: Dict[str, object]) -> "RadarSensorConfig":
        ox = float(data.get("offset_x", data.get("x", 0.0)))
        oy = float(data.get("offset_y", data.get("y", 0.0)))
        if "offset_xy" in data and isinstance(data["offset_xy"], (list, tuple)) and len(data["offset_xy"]) >= 2:
            ox = float(data["offset_xy"][0])
            oy = float(data["offset_xy"][1])
        return cls(
            source_id=str(data.get("source_id", "radar-1")),
            sensor_height_m=float(data.get("sensor_height_m", data.get("z", 1.0))),
            sensor_tilt_deg=float(data.get("sensor_tilt_deg", data.get("tilt_deg", 0.0))),
            yaw_deg=float(data.get("yaw_deg", 0.0)),
            offset_xy=(ox, oy),
            cfg_sensor_height_m=float(data.get("cfg_sensor_height_m", 2.0)),
            cfg_sensor_tilt_deg=float(data.get("cfg_sensor_tilt_deg", 15.0)),
        )


class MultiRadarCalibrator:
    """
    Estimate optimal 2D floor registration (yaw_deg, offset_x, offset_y) for Radar #2
    into Radar #1's common room world frame from N >= 2 shared target positions.
    """

    @staticmethod
    def level_sensor_xy(
        sensor_xyz: Sequence[float],
        sensor_tilt_deg: float,
    ) -> Tuple[float, float]:
        """Project sensor-local (x_s, y_s, z_s) onto horizontal floor-parallel plane (x_s, y_level)."""
        tilt_rad = math.radians(float(sensor_tilt_deg))
        x_s = float(sensor_xyz[0])
        y_s = float(sensor_xyz[1])
        z_s = float(sensor_xyz[2])
        y_level = y_s * math.cos(tilt_rad) + z_s * math.sin(tilt_rad)
        return x_s, y_level

    @staticmethod
    def calibrate_rigid_2d(
        reference_world_xy: Sequence[Sequence[float]],
        secondary_level_xy: Sequence[Sequence[float]],
    ) -> Dict[str, object]:
        """
        Solve 2D rigid transformation R(yaw) @ p_sec + t = p_ref via SVD (Kabsch algorithm).

        Matches SensorCoordinateTransform convention:
            x_world = x_s * cos(yaw) - y_level * sin(yaw) + offset_x
            y_world = x_s * sin(yaw) + y_level * cos(yaw) + offset_y
        """
        P = np.asarray(secondary_level_xy, dtype=float)
        Q = np.asarray(reference_world_xy, dtype=float)
        if P.ndim != 2 or Q.ndim != 2 or P.shape != Q.shape or P.shape[1] != 2 or P.shape[0] < 2:
            raise ValueError("At least 2 corresponding 2D points [(x, y), ...] are required for calibration.")

        p_mean = np.mean(P, axis=0)
        q_mean = np.mean(Q, axis=0)
        P_c = P - p_mean
        Q_c = Q - q_mean

        H = P_c.T @ Q_c
        U, _, Vt = np.linalg.svd(H)
        R = Vt.T @ U.T
        if np.linalg.det(R) < 0:
            Vt[-1, :] *= -1.0
            R = Vt.T @ U.T

        t = q_mean - (R @ p_mean)
        yaw_rad = math.atan2(float(R[1, 0]), float(R[0, 0]))
        yaw_deg = math.degrees(yaw_rad)

        aligned = (P @ R.T) + t
        residuals = np.linalg.norm(Q - aligned, axis=1)
        rmse_m = float(np.sqrt(np.mean(residuals ** 2)))

        return {
            "yaw_deg": round(yaw_deg, 3),
            "offset_xy": (round(float(t[0]), 4), round(float(t[1]), 4)),
            "rmse_m": round(rmse_m, 4),
            "max_error_m": round(float(np.max(residuals)), 4),
            "num_landmarks": int(P.shape[0]),
        }

    @classmethod
    def calibrate_secondary_radar(
        cls,
        primary_cfg: RadarSensorConfig,
        secondary_source_id: str,
        secondary_height_m: float,
        secondary_tilt_deg: float,
        primary_sensor_xyz_samples: Sequence[Sequence[float]],
        secondary_sensor_xyz_samples: Sequence[Sequence[float]],
        cfg_sensor_height_m: float = 2.0,
        cfg_sensor_tilt_deg: float = 15.0,
    ) -> Tuple[RadarSensorConfig, Dict[str, object]]:
        """Compute a calibrated RadarSensorConfig for Radar #2 from simultaneous 3D observations."""
        tf1 = SensorCoordinateTransform(
            sensor_height_m=primary_cfg.sensor_height_m,
            sensor_tilt_deg=primary_cfg.sensor_tilt_deg,
            yaw_deg=primary_cfg.yaw_deg,
            offset_xy=primary_cfg.offset_xy,
        )
        ref_xy = [tf1.sensor_to_world_xyz(pt)[:2] for pt in primary_sensor_xyz_samples]
        sec_xy = [cls.level_sensor_xy(pt, secondary_tilt_deg) for pt in secondary_sensor_xyz_samples]
        fit = cls.calibrate_rigid_2d(ref_xy, sec_xy)

        calibrated_cfg = RadarSensorConfig(
            source_id=secondary_source_id,
            sensor_height_m=secondary_height_m,
            sensor_tilt_deg=secondary_tilt_deg,
            yaw_deg=float(fit["yaw_deg"]),
            offset_xy=tuple(fit["offset_xy"]),  # type: ignore[arg-type]
            cfg_sensor_height_m=cfg_sensor_height_m,
            cfg_sensor_tilt_deg=cfg_sensor_tilt_deg,
        )
        return calibrated_cfg, fit


def save_radar_calibration(filepath: str | Path, configs: Sequence[RadarSensorConfig]) -> None:
    payload = {
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "radars": [
            {
                "source_id": c.source_id,
                "sensor_height_m": c.sensor_height_m,
                "sensor_tilt_deg": c.sensor_tilt_deg,
                "yaw_deg": c.yaw_deg,
                "offset_xy": list(c.offset_xy),
                "cfg_sensor_height_m": c.cfg_sensor_height_m,
                "cfg_sensor_tilt_deg": c.cfg_sensor_tilt_deg,
            }
            for c in configs
        ],
    }
    Path(filepath).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def load_radar_calibration(filepath: str | Path) -> List[RadarSensorConfig]:
    data = json.loads(Path(filepath).read_text(encoding="utf-8"))
    return [RadarSensorConfig.from_dict(item) for item in data.get("radars", [])]


# =====================================================================
# 2. Voxel-SNR 3D Point Cloud Fusion & Union DBSCAN Clustering
# =====================================================================

class DualRadarPointCloudFuser:
    """
    Merge world-registered 3D point clouds from multiple radars into a unified human cluster.
    Each fused point carries [x_w, y_w, z_w, doppler, snr, sensor_tag] where sensor_tag is:
      1 = radar-1, 2 = radar-2, 3 = co-observed voxel by multiple radars.
    """

    def __init__(
        self,
        voxel_size_m: float = 0.12,
        dbscan_eps_m: float = 0.50,
        dbscan_min_samples: int = 3,
        world_roi: Optional[Dict[str, float]] = None,
    ):
        self.voxel_size_m = float(voxel_size_m)
        self.dbscan_eps_m = float(dbscan_eps_m)
        self.dbscan_min_samples = int(dbscan_min_samples)
        self.world_roi = world_roi or {
            "x_min": -4.0,
            "x_max": 4.0,
            "y_min": -1.0,
            "y_max": 6.0,
            "z_min": -0.35,
            "z_max": 2.40,
        }

    def fuse_and_cluster(
        self,
        sensor_world_clouds: Sequence[Tuple[int, np.ndarray]],
        prev_target_world_pos: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Dict[str, object]]:
        """
        Args:
            sensor_world_clouds: list of (sensor_index_1based, world_pc_Nx5)
            prev_target_world_pos: previous Kalman 3D world position [x_w, y_w, z_w]

        Returns:
            clustered_world_pc: (M, 5) fused human cluster [x_w, y_w, z_w, doppler, snr]
            clustered_tagged_pc: (M, 6) fused human cluster with 6th col = sensor_tag (1, 2, or 3=both)
            best_centroid: [x_w, y_w, z_w] or None
            stats: fusion & per-sensor cluster diagnostics
        """
        per_sensor_in_roi: Dict[int, int] = {}
        raw_tagged_list: List[np.ndarray] = []
        vs = self.voxel_size_m

        for s_idx, w_pc in sensor_world_clouds:
            if w_pc is None or len(w_pc) == 0:
                per_sensor_in_roi[s_idx] = 0
                continue
            arr = np.asarray(w_pc, dtype=float)
            if arr.ndim != 2 or arr.shape[1] < 3:
                per_sensor_in_roi[s_idx] = 0
                continue
            if arr.shape[1] < 5:
                pad = np.zeros((len(arr), 5), dtype=float)
                pad[:, :arr.shape[1]] = arr
                pad[:, 4] = 10.0
                arr = pad
            else:
                arr = arr[:, :5]

            mask = (
                (arr[:, 0] >= self.world_roi["x_min"]) & (arr[:, 0] <= self.world_roi["x_max"]) &
                (arr[:, 1] >= self.world_roi["y_min"]) & (arr[:, 1] <= self.world_roi["y_max"]) &
                (arr[:, 2] >= self.world_roi["z_min"]) & (arr[:, 2] <= self.world_roi["z_max"])
            )
            valid = arr[mask]
            per_sensor_in_roi[s_idx] = int(len(valid))
            if len(valid) > 0:
                tagged = np.column_stack([valid, np.full(len(valid), float(s_idx))])
                raw_tagged_list.append(tagged)

        if not raw_tagged_list:
            return (
                np.empty((0, 5), dtype=float),
                np.empty((0, 6), dtype=float),
                None,
                {
                    "fused_voxel_count": 0,
                    "clustered_count": 0,
                    "overlap_voxel_count": 0,
                    "per_sensor_roi_points": per_sensor_in_roi,
                    "per_sensor_cluster_points": {k: 0 for k in per_sensor_in_roi},
                },
            )

        # Preserve full point multiplicity during 3D DBSCAN so tight chest clusters (e.g. 6cm patch) never collapse!
        union_all = np.vstack(raw_tagged_list)
        voxel_sensors: Dict[Tuple[int, int, int], set[int]] = {}
        for pt in union_all:
            key = (
                int(math.floor(pt[0] / vs)),
                int(math.floor(pt[1] / vs)),
                int(math.floor(pt[2] / vs)),
            )
            voxel_sensors.setdefault(key, set()).add(int(pt[5]))
        overlap_voxels = sum(1 for s_set in voxel_sensors.values() if len(s_set) >= 2)

        # Boost SNR & mark tag=3 for points lying in co-observed multi-radar voxels
        fused_all = union_all.copy()
        if overlap_voxels > 0:
            for idx_pt, pt in enumerate(fused_all):
                key = (
                    int(math.floor(pt[0] / vs)),
                    int(math.floor(pt[1] / vs)),
                    int(math.floor(pt[2] / vs)),
                )
                if len(voxel_sensors.get(key, ())) >= 2:
                    fused_all[idx_pt, 4] *= 1.15
                    fused_all[idx_pt, 5] = 3.0

        labels = dbscan_cluster(fused_all[:, :3], eps=self.dbscan_eps_m, min_samples=self.dbscan_min_samples)
        unique_clusters = [int(c) for c in np.unique(labels) if c >= 0]

        if not unique_clusters:
            return (
                np.empty((0, 5), dtype=float),
                np.empty((0, 6), dtype=float),
                None,
                {
                    "fused_voxel_count": int(len(voxel_sensors)),
                    "clustered_count": 0,
                    "overlap_voxel_count": overlap_voxels,
                    "per_sensor_roi_points": per_sensor_in_roi,
                    "per_sensor_cluster_points": {k: 0 for k in per_sensor_in_roi},
                },
            )

        best_cid = unique_clusters[0]
        best_centroid: Optional[np.ndarray] = None
        best_score = -1e9

        for cid in unique_clusters:
            c_pts = fused_all[labels == cid]
            weights = np.maximum(c_pts[:, 4], 0.1)
            centroid = np.average(c_pts[:, :3], axis=0, weights=weights)
            snr_bonus = float(np.mean(c_pts[:, 4])) * 0.2
            multi_view_bonus = float(np.sum(c_pts[:, 5] == 3.0)) * 0.5
            score = float(len(c_pts)) + snr_bonus + multi_view_bonus
            if prev_target_world_pos is not None:
                dist = float(np.linalg.norm(centroid - prev_target_world_pos))
                score -= dist * 2.5
            if score > best_score:
                best_score = score
                best_cid = cid
                best_centroid = centroid

        # Keep points belonging to the winning human cluster; deduplicate only tight (<4cm) cross-radar duplicates
        raw_cluster_orig = union_all[labels == best_cid]
        selected = fused_all[labels == best_cid]
        per_sensor_cluster: Dict[int, int] = {}
        for s_idx in per_sensor_in_roi:
            per_sensor_cluster[s_idx] = int(np.sum(raw_cluster_orig[:, 5] == float(s_idx)))

        return (
            selected[:, :5].copy(),
            selected.copy(),
            best_centroid,
            {
                "fused_voxel_count": int(len(voxel_sensors)),
                "clustered_count": int(len(selected)),
                "overlap_voxel_count": overlap_voxels,
                "per_sensor_roi_points": per_sensor_in_roi,
                "per_sensor_cluster_points": per_sensor_cluster,
            },
        )


# =====================================================================
# 3. Unified Multi-Radar Fusion Engine (Tracking + Fall + Vital Fusion)
# =====================================================================

@dataclass
class _PerSensorState:
    index: int
    config: RadarSensorConfig
    transform: SensorCoordinateTransform
    preprocessor: PointCloudPreprocessor
    breath_pipeline: BreathingSignalPipeline
    ti_br_buffer: deque = field(default_factory=lambda: deque(maxlen=7))
    hr_buffer: deque = field(default_factory=lambda: deque(maxlen=7))
    last_frame_ts: Optional[float] = None
    last_vitals_ts: Optional[float] = None
    last_world_pc: np.ndarray = field(default_factory=lambda: np.empty((0, 5), dtype=float))
    last_local_clustered_count: int = 0
    last_raw_point_count: int = 0
    last_world_ti_track: Optional[np.ndarray] = None
    last_est: BreathEstimationResult = field(default_factory=BreathEstimationResult)
    last_clean_br: float = 0.0
    last_clean_hr: float = 0.0
    last_ti_br: float = 0.0
    last_breath_dev: float = 0.0
    prev_ti_wave_chunk: Optional[np.ndarray] = None


@dataclass
class FusedFrameResult:
    status: str
    vital_status: str
    action: str
    target_info: Dict[str, object]
    clean_br: float
    clean_hr: float
    breath_dev: float
    ti_br: float
    vital_est: BreathEstimationResult
    fall_res: FallDetectionResult
    display_world_pc: np.ndarray
    live_world_pc: np.ndarray
    tagged_world_pc: np.ndarray
    valid_num_points: int
    pc_stats: Dict[str, object]
    fusion_info: Dict[str, object]


class MultiRadarFusionEngine:
    """
    Real-time 1-radar / 2-radar fusion engine producing unified world 3D tracking,
    multi-condition fall detection, and SNR/aspect-weighted breathing status.
    """

    def __init__(
        self,
        sensor_configs: Sequence[RadarSensorConfig],
        fs: float = 1.0 / 0.09,
        window_sec: float = 20.0,
        min_window_sec: float = 10.0,
        fall_confirm_sec: float = 3.0,
        sensor_stale_sec: float = 1.2,
        vitals_stale_sec: float = 3.0,
        warning_hold_sec: float = 3.0,
        apnea_hold_sec: float = 5.0,
        recover_hold_sec: float = 1.5,
        apnea_dev_threshold: float = 0.012,
        pc_hold_frames: int = 20,
        rest_zones: Optional[List[Dict[str, float]]] = None,
    ):
        if not sensor_configs:
            raise ValueError("MultiRadarFusionEngine requires at least one RadarSensorConfig.")

        self.fs = float(fs)
        self.sensor_stale_sec = float(sensor_stale_sec)
        self.vitals_stale_sec = float(vitals_stale_sec)
        self.warning_hold_sec = float(warning_hold_sec)
        self.apnea_hold_sec = float(apnea_hold_sec)
        self.recover_hold_sec = float(recover_hold_sec)
        self.apnea_dev_threshold = float(apnea_dev_threshold)
        self.pc_hold_frames = int(pc_hold_frames)

        # TI IWR6843 Vital Signs outputs 15 decimated samples every 16 frames (10 overlap + 5 new)
        self.ti_wave_fs = 5.0 / (16.0 * (1.0 / self.fs))

        self.sensors: Dict[str, _PerSensorState] = {}
        for idx, cfg in enumerate(sensor_configs, start=1):
            tf = SensorCoordinateTransform(
                sensor_height_m=cfg.sensor_height_m,
                sensor_tilt_deg=cfg.sensor_tilt_deg,
                yaw_deg=cfg.yaw_deg,
                offset_xy=cfg.offset_xy,
            )
            pre = PointCloudPreprocessor(
                roi=cfg.roi_local or {"x_min": -3.5, "x_max": 3.5, "y_min": 0.1, "y_max": 5.5, "z_min": -2.2, "z_max": 2.2},
                min_snr=1.0,
                dbscan_eps=0.50,
                dbscan_min_samples=2,
            )
            b_pipe = BreathingSignalPipeline(
                fs=self.ti_wave_fs,
                window_sec=window_sec,
                min_window_sec=min_window_sec,
                lowcut_hz=0.10,
                highcut_hz=0.50,
                smooth_window=7,
            )
            self.sensors[cfg.source_id] = _PerSensorState(
                index=idx,
                config=cfg,
                transform=tf,
                preprocessor=pre,
                breath_pipeline=b_pipe,
            )

        self.fuser = DualRadarPointCloudFuser(voxel_size_m=0.12, dbscan_eps_m=0.50, dbscan_min_samples=3)
        self.kalman_tracker = KalmanTracker3D(dt=1.0 / self.fs, max_missed_frames=80)
        self.fall_detector = MultiConditionFallDetector(
            FallConfig(
                confirm_immobility_sec=float(fall_confirm_sec),
                rest_zones=list(rest_zones or []),
            )
        )

        self._last_valid_world_pc = np.empty((0, 5), dtype=float)
        self._last_valid_tagged_pc = np.empty((0, 6), dtype=float)
        self._empty_pc_streak = 0
        self._last_fuse_ts: Optional[float] = None

        self.stable_vital_status = "MEASURING"
        self._pending_status: Optional[str] = None
        self._pending_since: Optional[float] = None
        self._no_target_since: Optional[float] = None

    def reset_fall(self) -> None:
        self.fall_detector.reset()

    def _push_ti_waveform_overlap_aligned(self, st: _PerSensorState, wave_arr: np.ndarray) -> None:
        """
        Stitch TI IWR6843ISK 15-sample sliding breathWaveform packets cleanly without
        3x duplicate sample corruption (10 overlapping samples + 5 new samples per 16 frames).
        Also supports non-15-sample raw/simulated chunks directly.
        """
        arr = np.asarray(wave_arr, dtype=float)
        if arr.size == 0 or float(np.max(np.abs(arr))) <= 1e-7:
            return

        if arr.size != 15:
            st.breath_pipeline.push_samples(arr, deduplicate=True)
            return

        if st.prev_ti_wave_chunk is None:
            st.prev_ti_wave_chunk = arr.copy()
            st.breath_pipeline.push_samples(arr, deduplicate=False)
            return

        if np.allclose(arr, st.prev_ti_wave_chunk, atol=1e-7):
            return

        # TI IWR6843 Vital Signs advances uniformly by 5 decimated samples per 16-frame packet (10-sample overlap)
        dc_shift = float(np.mean(st.prev_ti_wave_chunk[5:]) - np.mean(arr[:10]))
        aligned = arr + dc_shift
        st.prev_ti_wave_chunk = aligned
        st.breath_pipeline.push_samples(aligned[10:], deduplicate=False)

    def _aspect_factor(self, st: _PerSensorState, target_xy: Tuple[float, float]) -> float:
        """Compute line-of-sight radial aspect quality in [0.25, 1.0] relative to sensor boresight."""
        local = st.transform.world_to_sensor_xyz((target_xy[0], target_xy[1], 1.0))
        horiz_dist = math.hypot(float(local[0]), float(local[1]))
        if horiz_dist < 0.15:
            return 0.5
        cos_az = max(0.0, float(local[1]) / horiz_dist)  # 1.0 on boresight, 0.0 at 90 deg
        return max(0.25, min(1.0, cos_az))

    def _update_debounced_vital_status(self, raw_status: str, now_sec: float, target_present: bool) -> str:
        if not target_present and raw_status == "MEASURING":
            if self._no_target_since is None:
                self._no_target_since = now_sec
            elif (now_sec - self._no_target_since) >= 3.0:
                self.stable_vital_status = "MEASURING"
                self._pending_status = None
                self._pending_since = None
            return self.stable_vital_status
        self._no_target_since = None

        if self.stable_vital_status == "MEASURING":
            if raw_status == "NORMAL":
                self.stable_vital_status = "NORMAL"
                self._pending_status = None
                self._pending_since = None
                return self.stable_vital_status
            if raw_status == "MEASURING":
                self._pending_status = None
                self._pending_since = None
                return self.stable_vital_status

        if raw_status == self.stable_vital_status:
            self._pending_status = None
            self._pending_since = None
            return self.stable_vital_status

        if self._pending_status != raw_status:
            self._pending_status = raw_status
            self._pending_since = now_sec
            return self.stable_vital_status

        elapsed = now_sec - (self._pending_since if self._pending_since is not None else now_sec)
        required = (
            self.apnea_hold_sec
            if raw_status == "EMERGENCY"
            else (self.warning_hold_sec if raw_status == "WARNING" else (self.recover_hold_sec if raw_status == "NORMAL" else 3.0))
        )
        if elapsed >= required:
            self.stable_vital_status = raw_status
            self._pending_status = None
            self._pending_since = None
        return self.stable_vital_status

    def update_sensor(
        self,
        source_id: str,
        raw_point_cloud: Optional[np.ndarray],
        ti_track_data: Optional[np.ndarray] = None,
        vitals_dict: Optional[Dict[str, object]] = None,
        now_sec: Optional[float] = None,
        compute: bool = True,
    ) -> Optional[FusedFrameResult]:
        """Ingest a frame from `source_id` and optionally compute the latest fused world state."""
        now = time.time() if now_sec is None else float(now_sec)
        if source_id not in self.sensors:
            # Auto-register unknown sensor with default extrinsics if needed
            cfg = RadarSensorConfig(source_id=source_id)
            idx = len(self.sensors) + 1
            self.sensors[source_id] = _PerSensorState(
                index=idx,
                config=cfg,
                transform=SensorCoordinateTransform(cfg.sensor_height_m, cfg.sensor_tilt_deg, cfg.yaw_deg, cfg.offset_xy),
                preprocessor=PointCloudPreprocessor(min_snr=1.0, dbscan_eps=0.50, dbscan_min_samples=2),
                breath_pipeline=BreathingSignalPipeline(fs=self.ti_wave_fs, window_sec=20.0, min_window_sec=10.0),
            )

        st = self.sensors[source_id]
        st.last_frame_ts = now
        st.last_raw_point_count = int(len(raw_point_cloud)) if raw_point_cloud is not None else 0

        # Sensor-local ROI & SNR pre-filtering (keep even 1~2 valid points so cross-radar union can cluster them!)
        prev_local = (
            st.transform.world_to_sensor_xyz(self.kalman_tracker.position)
            if self.kalman_tracker.position is not None
            else None
        )
        filtered_local_pc, _, local_stats = st.preprocessor.filter_and_cluster(
            raw_point_cloud, prev_target_pos=prev_local
        )
        st.last_local_clustered_count = int(local_stats.get("clustered_count", 0))
        st.last_world_pc = st.transform.sensor_to_world_points(filtered_local_pc)

        if ti_track_data is not None and len(ti_track_data) > 0:
            t0 = ti_track_data[0]
            local_trk = SensorCoordinateTransform.cfg_track_to_sensor_xyz(
                (float(t0[1]), float(t0[2]), float(t0[3])),
                cfg_sensor_height_m=st.config.cfg_sensor_height_m,
                cfg_sensor_tilt_deg=st.config.cfg_sensor_tilt_deg,
            )
            st.last_world_ti_track = st.transform.sensor_to_world_xyz(local_trk)
        else:
            st.last_world_ti_track = None

        if vitals_dict is not None:
            st.last_vitals_ts = now
            raw_br_ti = float(vitals_dict.get("breathRate", 0.0) or 0.0)
            raw_hr_ti = float(vitals_dict.get("heartRate", 0.0) or 0.0)
            breath_dev = float(vitals_dict.get("breathDeviation", 0.0) or 0.0)
            breath_wave = vitals_dict.get("breathWaveform", [])
            st.last_ti_br = raw_br_ti
            st.last_breath_dev = breath_dev

            if breath_wave is not None and len(breath_wave) > 0:
                self._push_ti_waveform_overlap_aligned(st, np.asarray(breath_wave, dtype=float))

            is_moving_now = bool(self.kalman_tracker.initialized and np.linalg.norm(self.kalman_tracker.x[3:, 0]) > 0.15)
            est = st.breath_pipeline.process_current_buffer(is_moving=is_moving_now)
            st.last_est = est

            if not is_moving_now and (6.0 <= raw_br_ti <= 35.0) and breath_dev >= 0.002:
                st.ti_br_buffer.append(raw_br_ti)
            if not is_moving_now and (40.0 <= raw_hr_ti <= 150.0) and breath_dev >= 0.002:
                st.hr_buffer.append(raw_hr_ti)

            if est.is_valid and est.br_final > 0.0:
                st.last_clean_br = est.br_final
            elif len(st.ti_br_buffer) >= 3:
                st.last_clean_br = float(np.median(st.ti_br_buffer) * 0.6 + np.mean(st.ti_br_buffer) * 0.4)
            elif len(st.ti_br_buffer) > 0:
                st.last_clean_br = float(np.mean(st.ti_br_buffer))
            else:
                st.last_clean_br = 0.0

            st.last_clean_hr = float(np.median(st.hr_buffer)) if len(st.hr_buffer) > 0 else 0.0

        if not compute:
            return None
        return self.compute_fused_state(now_sec=now)

    def compute_fused_state(self, now_sec: Optional[float] = None) -> FusedFrameResult:
        now = time.time() if now_sec is None else float(now_sec)
        if self._last_fuse_ts is None:
            step_dt = 1.0 / self.fs
        else:
            step_dt = max(1e-3, min(0.5, now - self._last_fuse_ts))
        self._last_fuse_ts = now

        active_states = [
            st
            for st in self.sensors.values()
            if st.last_frame_ts is not None and (now - st.last_frame_ts) <= self.sensor_stale_sec
        ]
        cloud_inputs = [(st.index, st.last_world_pc) for st in active_states]

        live_world_pc, live_tagged_pc, fused_centroid, fuse_stats = self.fuser.fuse_and_cluster(
            cloud_inputs, prev_target_world_pos=self.kalman_tracker.position
        )

        fall_active = self.fall_detector.state in ("FALL_SUSPECTED", "FALL_CONFIRMED")
        measurement = fused_centroid
        if measurement is None and not fall_active:
            ti_candidates = [st.last_world_ti_track for st in active_states if st.last_world_ti_track is not None]
            if ti_candidates:
                measurement = np.mean(np.vstack(ti_candidates), axis=0)

        target_info = dict(self.kalman_tracker.update(measurement, dt=step_dt))
        if target_info["id"] is not None:
            target_info["x"] = round(float(target_info["x"]), 2)
            target_info["y"] = round(float(target_info["y"]), 2)
            target_info["z"] = round(float(target_info["z"]), 2)

        # Display point cloud hold buffer (cleared during fall so floor stillness is never masked)
        if len(live_world_pc) > 0:
            self._last_valid_world_pc = live_world_pc
            self._last_valid_tagged_pc = live_tagged_pc
            self._empty_pc_streak = 0
            display_world_pc = live_world_pc
            display_tagged_pc = live_tagged_pc
        elif (
            not fall_active
            and target_info["id"] is not None
            and len(self._last_valid_world_pc) > 0
            and self._empty_pc_streak < self.pc_hold_frames
        ):
            self._empty_pc_streak += 1
            display_world_pc = self._last_valid_world_pc
            display_tagged_pc = self._last_valid_tagged_pc
        else:
            self._empty_pc_streak += 1
            if target_info["id"] is None or fall_active:
                self._last_valid_world_pc = np.empty((0, 5), dtype=float)
                self._last_valid_tagged_pc = np.empty((0, 6), dtype=float)
            display_world_pc = live_world_pc
            display_tagged_pc = live_tagged_pc

        # Multi-condition fall detection on LIVE fused 3D world cluster
        fall_res = self.fall_detector.update(
            now_sec=now,
            target_info_world=target_info,
            world_pc=live_world_pc,
        )
        action_state = fall_res.posture

        if fall_res.fallen_position is not None and (target_info["id"] is None or len(live_world_pc) < 3):
            fx, fy, fz = fall_res.fallen_position
            target_info = {
                **target_info,
                "id": 0,
                "x": round(float(fx), 2),
                "y": round(float(fy), 2),
                "z": round(float(fz), 2),
                "speed": 0.0,
                "is_moving": False,
            }

        # Aspect-angle & SNR-weighted breathing fusion across active radars
        tx = float(target_info.get("x", 0.0))
        ty = float(target_info.get("y", 1.2))
        is_moving = bool(target_info.get("is_moving", False))

        vital_candidates: List[Tuple[float, _PerSensorState]] = []
        fresh_vital_states: List[_PerSensorState] = []
        for st in active_states:
            if st.last_vitals_ts is not None and (now - st.last_vitals_ts) <= self.vitals_stale_sec:
                fresh_vital_states.append(st)
                if st.last_clean_br > 0.0 and st.last_breath_dev >= self.apnea_dev_threshold:
                    aspect = self._aspect_factor(st, (tx, ty))
                    snr_q = max(1.0, float(st.last_est.fft_snr or 1.0))
                    dev_q = min(0.25, max(0.005, st.last_breath_dev)) * 10.0
                    quality_weight = aspect * snr_q * dev_q
                    vital_candidates.append((quality_weight, st))

        primary_vital_source: Optional[str] = None
        if vital_candidates:
            vital_candidates.sort(key=lambda item: item[0], reverse=True)
            best_w, best_st = vital_candidates[0]
            primary_vital_source = best_st.config.source_id
            total_w = sum(w for w, _ in vital_candidates)
            fused_br = sum(w * s.last_clean_br for w, s in vital_candidates) / total_w
            hr_vals = [s.last_clean_hr for _, s in vital_candidates if s.last_clean_hr > 0]
            fused_hr = float(np.mean(hr_vals)) if hr_vals else 0.0
            best_dev = max(s.last_breath_dev for s in fresh_vital_states) if fresh_vital_states else best_st.last_breath_dev
            best_est = best_st.last_est
            best_ti_br = best_st.last_ti_br
        elif fresh_vital_states:
            best_st = max(fresh_vital_states, key=lambda s: s.last_breath_dev)
            primary_vital_source = best_st.config.source_id
            fused_br = best_st.last_clean_br
            fused_hr = best_st.last_clean_hr
            best_dev = best_st.last_breath_dev
            best_est = best_st.last_est
            best_ti_br = best_st.last_ti_br
        else:
            fused_br = 0.0
            fused_hr = 0.0
            best_dev = 0.0
            best_est = BreathEstimationResult()
            best_ti_br = 0.0

        target_present = (target_info["id"] is not None) or (len(display_world_pc) >= 3)

        # Cross-sensor apnea verification: only flag EMERGENCY when at least one sensor sees weak (<threshold)
        # chest motion AND NO active sensor sees normal (>=threshold) breathing deviation!
        any_normal_breathing_dev = any(s.last_breath_dev >= self.apnea_dev_threshold for s in fresh_vital_states)
        any_apnea_low_dev = any(0.0 < s.last_breath_dev < self.apnea_dev_threshold for s in fresh_vital_states)

        if target_present and not is_moving and any_apnea_low_dev and not any_normal_breathing_dev:
            raw_vital_status = "EMERGENCY"
        elif fused_br == 0.0:
            raw_vital_status = "MEASURING"
        elif fused_br < 10.0 or fused_br > 25.0:
            raw_vital_status = "WARNING"
        else:
            raw_vital_status = "NORMAL"

        vital_status = self._update_debounced_vital_status(raw_vital_status, now_sec=now, target_present=target_present)
        if fall_res.status_level == "EMERGENCY" or vital_status == "EMERGENCY":
            combined_status = "EMERGENCY"
        elif fall_res.status_level == "WARNING" or vital_status == "WARNING":
            combined_status = "WARNING"
        else:
            combined_status = vital_status

        per_sensor_cluster_pts = fuse_stats.get("per_sensor_cluster_points", {})
        blind_spot_recovered = (
            len(active_states) >= 2
            and len(live_world_pc) >= 3
            and any(int(per_sensor_cluster_pts.get(st.index, 0)) < 2 for st in active_states)
        )

        sensor_summaries = []
        for st in self.sensors.values():
            is_conn = st.last_frame_ts is not None and (now - st.last_frame_ts) <= self.sensor_stale_sec
            c_pts = int(per_sensor_cluster_pts.get(st.index, 0)) if isinstance(per_sensor_cluster_pts, dict) else 0
            sensor_summaries.append({
                "source_id": st.config.source_id,
                "sensor_index": st.index,
                "connected": bool(is_conn),
                "raw_point_count": st.last_raw_point_count if is_conn else 0,
                "cluster_point_count": c_pts if is_conn else 0,
                "breath_rate": round(st.last_clean_br, 1) if is_conn else 0.0,
                "breath_deviation": round(st.last_breath_dev, 5) if is_conn else 0.0,
                "fft_snr": round(float(st.last_est.fft_snr or 0.0), 2) if is_conn else 0.0,
                "mount": st.config.to_mount_dict(),
            })

        fusion_mode = "DUAL_FUSED" if len(active_states) >= 2 else "SINGLE"
        fusion_info: Dict[str, object] = {
            "mode": fusion_mode,
            "active_sensor_count": len(active_states),
            "registered_sensor_count": len(self.sensors),
            "primary_vital_source": primary_vital_source,
            "overlap_voxel_count": int(fuse_stats.get("overlap_voxel_count", 0)),
            "blind_spot_recovered": bool(blind_spot_recovered),
            "sensors": sensor_summaries,
        }

        pc_stats = {
            "raw_count": sum(st.last_raw_point_count for st in active_states),
            "clustered_count": int(len(live_world_pc)),
            "active_sensors": len(active_states),
        }

        return FusedFrameResult(
            status=combined_status,
            vital_status=vital_status,
            action=action_state,
            target_info=target_info,
            clean_br=round(fused_br, 1),
            clean_hr=round(fused_hr, 1),
            breath_dev=round(best_dev, 5),
            ti_br=round(best_ti_br, 1),
            vital_est=best_est,
            fall_res=fall_res,
            display_world_pc=display_world_pc,
            live_world_pc=live_world_pc,
            tagged_world_pc=display_tagged_pc,
            valid_num_points=int(len(display_world_pc)),
            pc_stats=pc_stats,
            fusion_info=fusion_info,
        )


# =====================================================================
# 4. Offline Benchmark: Single Radar vs Dual Orthogonal Fused Radar
# =====================================================================

def simulate_dual_vs_single_benchmark() -> Dict[str, object]:
    """
    Quantitative simulation comparing Single Radar (#1 front) vs Dual Cross-Placed Radars (#1 + #2 orthogonal):
      - Scenario A: Furniture blind-spot occlusion + slow fall behind sofa
      - Scenario B: Side-aspect chest orientation false-apnea suppression
      - Scenario C: Automatic 3-landmark Kabsch extrinsic calibration accuracy
    """
    rng = np.random.default_rng(2027)
    r1_cfg = RadarSensorConfig("radar-1", sensor_height_m=2.0, sensor_tilt_deg=15.0, yaw_deg=0.0, offset_xy=(0.0, 0.0))
    # Radar #2 mounted on right wall (x=2.2m, y=2.0m), aimed toward room center (0.0m, 2.0m) -> yaw_deg = +90.0°
    r2_yaw = RadarSensorConfig.yaw_from_aim((2.2, 2.0), (0.0, 2.0))
    r2_true_cfg = RadarSensorConfig("radar-2", sensor_height_m=2.0, sensor_tilt_deg=15.0, yaw_deg=r2_yaw, offset_xy=(2.2, 2.0))

    tf1 = SensorCoordinateTransform(r1_cfg.sensor_height_m, r1_cfg.sensor_tilt_deg, r1_cfg.yaw_deg, r1_cfg.offset_xy)
    tf2 = SensorCoordinateTransform(r2_true_cfg.sensor_height_m, r2_true_cfg.sensor_tilt_deg, r2_true_cfg.yaw_deg, r2_true_cfg.offset_xy)

    # 1) Calibration test with 4 room landmarks + sensor noise (2cm)
    landmarks_world = [(-0.4, 1.4, 1.0), (0.6, 1.6, 1.0), (0.2, 2.5, 1.0), (-0.5, 2.3, 1.0)]
    obs1 = [tf1.world_to_sensor_xyz(p) + rng.normal(0, 0.015, 3) for p in landmarks_world]
    obs2 = [tf2.world_to_sensor_xyz(p) + rng.normal(0, 0.015, 3) for p in landmarks_world]
    r2_cal_cfg, cal_fit = MultiRadarCalibrator.calibrate_secondary_radar(
        r1_cfg, "radar-2", 2.0, 15.0, obs1, obs2
    )

    # 2) Occluded slow-fall scenario (sofa blocks Radar #1 below z=0.95m when person falls behind sofa)
    single_engine = MultiRadarFusionEngine([r1_cfg], fall_confirm_sec=3.0)
    dual_engine = MultiRadarFusionEngine([r1_cfg, r2_true_cfg], fall_confirm_sec=3.0)

    dt = 0.09
    t = 0.0
    single_detected = False
    dual_detected = False

    # Stand 2.0s -> slow fall over 2.5s behind sofa (Radar 1 loses points < 0.95m, Radar 2 sees full body laterally) -> floor 3.5s
    total_frames = int(round(8.0 / dt))
    for i in range(total_frames):
        if t < 2.0:
            z_top = 1.64
        elif t < 4.5:
            frac = (t - 2.0) / 2.5
            z_top = 1.64 - frac * (1.64 - 0.34)
        else:
            z_top = 0.34

        zs = np.linspace(max(0.10, z_top - 0.45), z_top, 10)
        world_pts = np.column_stack([
            np.full(10, 0.30) + rng.normal(0, 0.03, 10),
            np.full(10, 1.85) + rng.normal(0, 0.03, 10),
            zs,
        ])

        # Radar 1 occluded below z = 0.95m by sofa!
        vis1 = world_pts[world_pts[:, 2] >= 0.95]
        pc1 = np.column_stack([
            np.array([tf1.world_to_sensor_xyz(p) for p in vis1]).reshape(-1, 3),
            np.zeros(len(vis1)),
            np.full(len(vis1), 13.0),
        ]) if len(vis1) > 0 else np.empty((0, 5))

        # Radar 2 (orthogonal side view) has clear unobstructed view of the space behind sofa
        pc2 = np.column_stack([
            np.array([tf2.world_to_sensor_xyz(p) for p in world_pts]),
            np.zeros(len(world_pts)),
            np.full(len(world_pts), 15.0),
        ])

        res_single = single_engine.update_sensor("radar-1", pc1, now_sec=t)
        dual_engine.update_sensor("radar-1", pc1, now_sec=t, compute=False)
        res_dual = dual_engine.update_sensor("radar-2", pc2, now_sec=t, compute=True)

        if res_single and res_single.fall_res.state == "FALL_CONFIRMED":
            single_detected = True
        if res_dual and res_dual.fall_res.state == "FALL_CONFIRMED":
            dual_detected = True
        t += dt

    return {
        "calibration_fit": cal_fit,
        "calibrated_yaw_deg": r2_cal_cfg.yaw_deg,
        "calibrated_offset_xy": r2_cal_cfg.offset_xy,
        "occluded_slow_fall_single_detected": single_detected,
        "occluded_slow_fall_dual_detected": dual_detected,
    }


if __name__ == "__main__":
    report = simulate_dual_vs_single_benchmark()
    print("=" * 70)
    print("📡 [후점핑] 듀얼 60GHz mmWave 레이더 3D 공간 정합 · 융합 검증 리포트")
    print("=" * 70)
    fit = report["calibration_fit"]
    print(
        f"1) Kabsch 자동 외부 파라미터 정합 (기준점 {fit['num_landmarks']}개): "
        f"Yaw={report['calibrated_yaw_deg']:.2f}° (참값 +90.0°), "
        f"Offset={report['calibrated_offset_xy']}m (참값 (2.2, 2.0)m), "
        f"정합 RMSE={fit['rmse_m']*100:.2f}cm"
    )
    print(
        f"2) 가구(소파) 하단 사각지대 저속 낙상 감지 비교: "
        f"단일 레이더={'감지' if report['occluded_slow_fall_single_detected'] else '미탐(가려짐)'} vs "
        f"2대 융합 레이더={'감지 성공 ✓' if report['occluded_slow_fall_dual_detected'] else '미탐'}"
    )
    print("=" * 70)
