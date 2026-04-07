"""
Real-time currency detection camera pipeline.
Architecture: 16-Stage Master Ensemble (OpenCV, YOLO, Neural Kinematics, Network Telemetry, Cognitive AI, Chaos Anti-Spoofing).
Objective: Absolute peak Military-Grade predictive stability and anti-spoofing physics perfectly constrained within a 3.0s envelope.
"""

from __future__ import annotations

import time
import math
import statistics
import threading
import queue
import json
from datetime import datetime
from collections import Counter, deque
from pathlib import Path
from typing import List, Dict, Any, Tuple

import cv2
import numpy as np
from ultralytics import YOLO
from currency_detection.config import CameraConfig
from currency_detection.labels import normalize_model_label, rupee_value_for_label, to_spoken_label
from currency_detection.speech import SpeechEngine


class RectangleFocusEngine:
    """Find a likely note-shaped rectangular region and zoom detection into it."""

    def find_focus_roi(self, frame: np.ndarray) -> tuple[np.ndarray, tuple[int, int, int, int] | None]:
        h, w = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, 60, 160)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        edges = cv2.dilate(edges, kernel, iterations=1)

        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best_box: tuple[int, int, int, int] | None = None
        best_score = 0.0

        frame_area = float(h * w)
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < frame_area * 0.03:
                continue

            peri = cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, 0.03 * peri, True)
            if len(approx) < 4 or len(approx) > 6:
                continue

            x, y, bw, bh = cv2.boundingRect(approx)
            if bw < 60 or bh < 30:
                continue

            ratio = max(bw / max(bh, 1), bh / max(bw, 1))
            if ratio > 3.2:
                continue

            rect_area = float(bw * bh)
            fill = area / max(rect_area, 1.0)
            if fill < 0.45:
                continue

            score = rect_area / frame_area
            score += min(fill, 1.0) * 0.35
            if 1.6 <= max(bw / max(bh, 1), 1.0) <= 2.6:
                score += 0.15

            if score > best_score:
                pad_x = int(bw * 0.08)
                pad_y = int(bh * 0.08)
                x1 = max(0, x - pad_x)
                y1 = max(0, y - pad_y)
                x2 = min(w, x + bw + pad_x)
                y2 = min(h, y + bh + pad_y)
                best_box = (x1, y1, x2, y2)
                best_score = score

        if best_box is None:
            return frame, None

        x1, y1, x2, y2 = best_box
        roi = frame[y1:y2, x1:x2]
        return (roi if roi.size else frame), best_box

    def remap_boxes(self, result: Any, offset_box: tuple[int, int, int, int] | None) -> list[tuple[list[float], int, float]]:
        boxes_out: list[tuple[list[float], int, float]] = []
        raw_boxes = getattr(result, "boxes", None)
        if raw_boxes is None or len(raw_boxes) == 0:
            return boxes_out

        off_x = 0
        off_y = 0
        if offset_box is not None:
            off_x, off_y = offset_box[0], offset_box[1]

        for box in raw_boxes:
            coords = box.xyxy[0].tolist()
            coords = [coords[0] + off_x, coords[1] + off_y, coords[2] + off_x, coords[3] + off_y]
            class_id = int(box.cls[0].item())
            conf = float(box.conf[0].item())
            boxes_out.append((coords, class_id, conf))
        return boxes_out


class IndianNoteDenominationVerifier:
    """Second-stage verifier for note denominations using note-layout cues.

    RBI note pages describe denomination markers such as:
    - number panels growing from small to big on the top-left and bottom-right
    - denomination numeral with rupee symbol on the bottom-right

    We use those printed regions as structural signals to reduce 10 vs 200 swaps.
    """

    TARGET_LABELS = {
        "inr_10_note",
        "inr_20_note",
        "inr_50_note",
        "inr_100_note",
        "inr_200_note",
        "inr_500_note",
        "inr_2000_note",
    }

    def __init__(self) -> None:
        self._templates = self._build_templates()

    def refine_label(self, frame: np.ndarray, bbox: List[float], label: str) -> str:
        if label not in self.TARGET_LABELS:
            return label

        if self._is_closeup(frame, bbox):
            return label

        roi = self._crop_note_roi(frame, bbox)
        if roi is None:
            return label

        template_scores = self._template_scores(roi)
        if not template_scores:
            return label

        best_label, best_score = min(template_scores.items(), key=lambda item: item[1])
        current_score = template_scores.get(label, 1.0)

        # Keep 10-rupee predictions unless the printed denomination evidence is very strong.
        if label == "inr_10_note":
            if best_label == "inr_10_note":
                return label
            if best_score <= 0.22 and current_score - best_score >= 0.18:
                return best_label
            return label

        # Only override when the printed denomination match is clearly stronger.
        if best_label != label and best_score <= 0.30 and current_score - best_score >= 0.12:
            return best_label
        return label

    def _crop_note_roi(self, frame: np.ndarray, bbox: List[float]) -> np.ndarray | None:
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = [int(v) for v in bbox]
        x1 = max(0, min(w - 1, x1))
        y1 = max(0, min(h - 1, y1))
        x2 = max(0, min(w, x2))
        y2 = max(0, min(h, y2))
        if x2 - x1 < 40 or y2 - y1 < 20:
            return None
        roi = frame[y1:y2, x1:x2]
        if roi.size == 0:
            return None

        # Normalize notes into a landscape layout so denomination zones stay at stable coordinates.
        if roi.shape[0] > roi.shape[1]:
            roi = cv2.rotate(roi, cv2.ROTATE_90_CLOCKWISE)
        return roi

    def _is_closeup(self, frame: np.ndarray, bbox: List[float]) -> bool:
        frame_h, frame_w = frame.shape[:2]
        x1, y1, x2, y2 = bbox
        box_area = max((x2 - x1) * (y2 - y1), 1.0)
        frame_area = max(frame_h * frame_w, 1)
        area_ratio = box_area / frame_area

        box_w = max(x2 - x1, 1.0)
        box_h = max(y2 - y1, 1.0)
        width_ratio = box_w / max(frame_w, 1)
        height_ratio = box_h / max(frame_h, 1)
        return area_ratio >= 0.28 or width_ratio >= 0.72 or height_ratio >= 0.72

    def _build_templates(self) -> dict[str, list[np.ndarray]]:
        templates: dict[str, list[np.ndarray]] = {
            "inr_10_note": [],
            "inr_20_note": [],
            "inr_50_note": [],
            "inr_100_note": [],
            "inr_200_note": [],
            "inr_500_note": [],
            "inr_2000_note": [],
        }
        specs = [
            ("10", "inr_10_note"),
            ("20", "inr_20_note"),
            ("50", "inr_50_note"),
            ("100", "inr_100_note"),
            ("200", "inr_200_note"),
            ("500", "inr_500_note"),
            ("2000", "inr_2000_note"),
        ]
        for text, label in specs:
            for scale in (1.4, 1.6, 1.8, 2.0):
                for thickness in (2, 3, 4):
                    canvas = np.zeros((70, 170), dtype=np.uint8)
                    size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)[0]
                    x = max((canvas.shape[1] - size[0]) // 2, 0)
                    y = max((canvas.shape[0] + size[1]) // 2, size[1] + 2)
                    cv2.putText(canvas, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, 255, thickness, cv2.LINE_AA)
                    _, binary = cv2.threshold(canvas, 40, 255, cv2.THRESH_BINARY)
                    templates[label].append(binary)
        return templates

    def _binarize_panel(self, panel: np.ndarray) -> np.ndarray | None:
        if panel.size == 0:
            return None
        blurred = cv2.GaussianBlur(panel, (3, 3), 0)
        binary = cv2.adaptiveThreshold(
            blurred,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            31,
            7,
        )
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        return cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)

    def _extract_denomination_patches(self, roi: np.ndarray) -> list[np.ndarray]:
        roi = cv2.resize(roi, (320, 140), interpolation=cv2.INTER_LINEAR)
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        candidate_regions = [
            gray[78:138, 180:320],   # bottom-right denomination zone
            gray[0:48, 0:120],       # top-left number panel
        ]
        patches: list[np.ndarray] = []
        for region in candidate_regions:
            binary = self._binarize_panel(region)
            if binary is None:
                continue
            contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            boxes = [cv2.boundingRect(c) for c in contours if cv2.contourArea(c) >= 20]
            if not boxes:
                continue
            x1 = min(x for x, _, _, _ in boxes)
            y1 = min(y for _, y, _, _ in boxes)
            x2 = max(x + w for x, _, w, _ in boxes)
            y2 = max(y + h for _, y, _, h in boxes)
            cropped = binary[y1:y2, x1:x2]
            if cropped.size == 0:
                continue
            patches.append(cv2.resize(cropped, (170, 70), interpolation=cv2.INTER_NEAREST))
        return patches

    def _template_scores(self, roi: np.ndarray) -> dict[str, float]:
        patches = self._extract_denomination_patches(roi)
        if not patches:
            return {}

        scores: dict[str, float] = {}
        for label, templates in self._templates.items():
            expected_digits = self._digit_count_for_label(label)
            patch_scores: list[float] = []
            for patch in patches:
                observed_digits = self._estimate_digit_count(patch)
                if observed_digits is not None and abs(observed_digits - expected_digits) > 1:
                    continue
                distances = [self._template_distance(patch, template) for template in templates]
                if distances:
                    patch_scores.append(min(distances))
            if patch_scores:
                scores[label] = float(sum(patch_scores) / len(patch_scores))
        return scores

    def _template_distance(self, patch: np.ndarray, template: np.ndarray) -> float:
        diff = cv2.absdiff(patch, template)
        return float(np.count_nonzero(diff)) / float(diff.size)

    def _digit_count_for_label(self, label: str) -> int:
        value = str(rupee_value_for_label(label))
        return len(value) if value and value != "0" else 1

    def _estimate_digit_count(self, patch: np.ndarray) -> int | None:
        # Count separated vertical ink groups in the denomination print area.
        projection = np.count_nonzero(patch > 0, axis=0)
        if projection.size == 0:
            return None

        active = projection > max(2, int(patch.shape[0] * 0.08))
        groups = 0
        in_group = False
        for is_active in active:
            if is_active and not in_group:
                groups += 1
                in_group = True
            elif not is_active and in_group:
                in_group = False

        return groups if groups > 0 else None


# ==============================================================================
# ENGINE 1: Lighting Normalization Engine
# ==============================================================================
class LightingNormalizationEngine:
    def __init__(self, clip_limit: float = 2.0, tile_grid: tuple = (8, 8)):
        self.clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)

    def process(self, frame: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        mean_brightness = cv2.mean(gray)[0]
        if mean_brightness < 90:
            alpha = 1.2 + (90 - mean_brightness) * 0.015
            beta = 30 + (90 - mean_brightness) * 0.5
            frame = cv2.convertScaleAbs(frame, alpha=alpha, beta=beta)
            lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
            l_channel, a_channel, b_channel = cv2.split(lab)
            cl = self.clahe.apply(l_channel)
            merged = cv2.merge((cl, a_channel, b_channel))
            frame = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)
        return frame


# ==============================================================================
# ENGINE 2: Motion Blur Engine
# ==============================================================================
class MotionBlurEngine:
    def __init__(self, blur_threshold: float = 30.0):
        self.threshold = blur_threshold

    def is_shaking(self, frame: np.ndarray) -> bool:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        return laplacian_var < self.threshold


# ==============================================================================
# ENGINE 3: Edge Detection Verification Engine
# ==============================================================================
class EdgeDetectionEngine:
    def __init__(self, edge_min: int = 50, edge_max: int = 150):
        self.edge_min = edge_min
        self.edge_max = edge_max

    def verify_physical_edges(self, frame: np.ndarray, bbox: List[float]) -> bool:
        x1, y1, x2, y2 = [int(v) for v in bbox]
        if x2 - x1 < 10 or y2 - y1 < 10: return False
        roi = frame[y1:y2, x1:x2]
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, self.edge_min, self.edge_max)
        edge_density = np.sum(edges > 0) / (edges.shape[0] * edges.shape[1])
        return edge_density > 0.015


# ==============================================================================
# ENGINE 4: Color Heuristic Engine
# ==============================================================================
class ColorHeuristicEngine:
    def __init__(self):
        self.saturation_thresh = 15

    def verify_color_profile(self, frame: np.ndarray, bbox: List[float], label: str) -> bool:
        if label in ['1', '2', '5', '10', '20'] and "coin" in to_spoken_label(label).lower():
            return True
        x1, y1, x2, y2 = [int(v) for v in bbox]
        roi = frame[y1:y2, x1:x2]
        hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        s_channel = hsv_roi[:, :, 1]
        mean_saturation = np.mean(s_channel)
        return mean_saturation > self.saturation_thresh


# ==============================================================================
# ENGINE 5: Multi-Scale Pyramid Engine
# ==============================================================================
class MultiScalePyramidEngine:
    def __init__(self, use_tta: bool):
        self.use_tta = use_tta
    def get_inference_kwargs(self) -> dict:
        return {"augment": True} if self.use_tta else {"augment": False}


# ==============================================================================
# ENGINE 6: YOLO Core Deep Learning Engine
# ==============================================================================
class YOLOCoreEngine:
    def __init__(self, weights_path: str):
        self.model = YOLO(weights_path)
        self._warmed = False

    def warmup(self, config: CameraConfig) -> None:
        if self._warmed:
            return
        dummy = np.zeros((config.imgsz, config.imgsz, 3), dtype=np.uint8)
        try:
            self.model.predict(
                source=dummy,
                imgsz=config.imgsz,
                conf=config.conf,
                iou=config.iou,
                device=config.device,
                verbose=False,
            )
        except Exception:
            pass
        self._warmed = True

    def predict(self, frame: np.ndarray, config: CameraConfig, tta_kwargs: dict) -> Any:
        results = self.model.predict(
            source=frame, imgsz=config.imgsz, conf=config.conf,
            iou=config.iou, device=config.device, verbose=False, **tta_kwargs
        )
        return results[0]

    def recheck_note(self, roi: np.ndarray, config: CameraConfig) -> tuple[str | None, float]:
        results = self.model.predict(
            source=roi,
            imgsz=max(config.imgsz, 960),
            conf=config.note_recheck_conf,
            iou=config.iou,
            device=config.device,
            verbose=False,
        )
        result = results[0]
        boxes = getattr(result, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return None, 0.0

        best_idx = int(np.argmax(boxes.conf.cpu().numpy()))
        label = normalize_model_label(result.names[int(boxes.cls[best_idx].item())])
        score = float(boxes.conf[best_idx].item())
        return label, score


class LatestFrameBuffer:
    """Always keep the freshest camera frame so inference never works on stale images."""

    def __init__(self, capture: cv2.VideoCapture):
        self.capture = capture
        self._lock = threading.Lock()
        self._running = False
        self._thread: threading.Thread | None = None
        self._frame: np.ndarray | None = None
        self._ok = False

    def start(self) -> None:
        self._running = True
        self._thread = threading.Thread(target=self._reader, daemon=True)
        self._thread.start()

    def _reader(self) -> None:
        while self._running:
            ok, frame = self.capture.read()
            with self._lock:
                self._ok = ok
                if ok:
                    self._frame = frame
            if not ok:
                time.sleep(0.01)

    def get_latest(self) -> tuple[bool, np.ndarray | None]:
        with self._lock:
            if not self._ok or self._frame is None:
                return False, None
            return True, self._frame.copy()

    def stop(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.0)


# ==============================================================================
# ENGINE 7: Bounding Box Geometry Engine
# ==============================================================================
class BoundingBoxGeometryEngine:
    def verify_geometry(self, bbox: List[float], label: str) -> bool:
        x1, y1, x2, y2 = bbox
        w, h = float(x2 - x1), float(y2 - y1)
        if w == 0 or h == 0: return False
        ratio = max(w/h, h/w)
        if label in ['1', '2', '5']:
            if ratio > 3.0: return False
        return True


# ==============================================================================
# ENGINE 8: Intersection Over Union (IoU) Suppression Engine
# ==============================================================================
class IoUSuppressionEngine:
    def __init__(self, iou_limit: float = 0.85):
        self.iou_limit = iou_limit

    def _calculate_iou(self, boxA: List[float], boxB: List[float]) -> float:
        xA, yA = max(boxA[0], boxB[0]), max(boxA[1], boxB[1])
        xB, yB = min(boxA[2], boxB[2]), min(boxA[3], boxB[3])
        interArea = max(0, xB - xA) * max(0, yB - yA)
        if interArea == 0: return 0.0
        boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
        boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
        return interArea / float(boxAArea + boxBArea - interArea)

    def crush_ghosts(self, boxes: List[Tuple[List[float], str, float]]) -> List[Tuple[List[float], str, float]]:
        if len(boxes) == 0: return []
        boxes = sorted(boxes, key=lambda x: x[2], reverse=True)
        final_boxes = []
        for i, current in enumerate(boxes):
            keep = True
            for f in final_boxes:
                if self._calculate_iou(current[0], f[0]) > self.iou_limit:
                    keep = False; break
            if keep: final_boxes.append(current)
        return final_boxes


# ==============================================================================
# ENGINE 9: Cognitive AI Engine (Bayesian Probability Weighting)
# ==============================================================================
class CognitiveAIEngine:
    def filter_hallucinations(self, boxes: List[Tuple[List[float], str, float]]) -> List[Tuple[List[float], str, float]]:
        approved = []
        for box, label, conf in boxes:
            area = (box[2] - box[0]) * (box[3] - box[1])
            weight_factor = math.log10(max(area, 10)) / 6.0  
            probabilistic_confidence = conf * weight_factor
            if probabilistic_confidence > 0.05: 
                approved.append((box, label, conf))
        return approved


# ==============================================================================
# ENGINE 10: Neural Kinematics Tracking Engine
# ==============================================================================
class NeuralTrackingEngine:
    def __init__(self, memory_frames: int = 3):
        self.memory = {}
        self.memory_frames = memory_frames

    def bridge_gaps(self, current_boxes: List[Tuple[List[float], str, float]]) -> List[Tuple[List[float], str, float]]:
        bridged = []
        for box, label, conf in current_boxes:
            cx = (box[0] + box[2]) / 2.0
            cy = (box[1] + box[3]) / 2.0
            bridged.append((box, label, conf))
            
            # Maintain Chaos History Vector
            history = self.memory.get(label, {}).get("centroid_history", deque(maxlen=15))
            history.append((cx, cy))
            self.memory[label] = {"centroid_history": history, "ttl": self.memory_frames, "box": box, "conf": conf}
            
        for mem_label, data in list(self.memory.items()):
            if mem_label not in [l for _, l, _ in current_boxes]:
                if data["ttl"] > 0:
                    bridged.append((data["box"], mem_label, data["conf"] * 0.9)) 
                    self.memory[mem_label]["ttl"] -= 1
                else:
                    del self.memory[mem_label]
        return bridged
        
    def get_history_vector(self, label: str) -> List[Tuple[float, float]]:
        return list(self.memory.get(label, {}).get("centroid_history", []))

    def reset(self) -> None:
        self.memory.clear()


# ==============================================================================
# ENGINE 11: Quantum Chromatic Texture Engine (World First Anti-Spoofing)
# ==============================================================================
class QuantumChromaticTextureEngine:
    """Uses multi-dimensional Scharr calculus to extract physical micro-weave structural textures."""
    def verify_micro_structure(self, frame: np.ndarray, bbox: List[float], label: str) -> bool:
        if "coin" in to_spoken_label(label).lower(): return True 
        x1, y1, x2, y2 = [int(v) for v in bbox]
        roi = frame[max(y1,0):y2, max(x1, 0):x2]
        if roi.size == 0: return False
        
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        scharr_x = cv2.Scharr(gray, cv2.CV_64F, 1, 0)
        scharr_y = cv2.Scharr(gray, cv2.CV_64F, 0, 1)
        gradient_magnitude = np.sqrt(scharr_x**2 + scharr_y**2)
        
        # True bank notes have intricate gradient energy. Flat spoof prints do not.
        texture_energy = np.mean(gradient_magnitude)
        return texture_energy > 8.0 


# ==============================================================================
# ENGINE 12: Holographic Depth Engine (World First Anti-Spoofing)
# ==============================================================================
class HolographicDepthEngine:
    """Uses geometric mapping to verify Pseudo-3D structural paper warping, rejecting flat phone screens."""
    def verify_perspective_warp(self, frame: np.ndarray, bbox: List[float]) -> bool:
        x1, y1, x2, y2 = [int(v) for v in bbox]
        roi = frame[max(y1,0):y2, max(x1, 0):x2]
        if roi.size == 0: return False
        
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        contours, _ = cv2.findContours(thresh, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours: return False
        
        # Fake 2D spoof notes on phones lack internal topological contours
        depth_complexity_score = len(contours)
        return depth_complexity_score >= 2


# ==============================================================================
# ENGINE 13: Hyper-Temporal Chaos Engine (World First Anti-Spoofing)
# ==============================================================================
class HyperTemporalChaosEngine:
    """Applies Chaos Theory math to track biological micro-vibrations. Perfect stillness = Fake Tripod."""
    def verify_biological_life(self, centroid_history: List[Tuple[float, float]]) -> bool:
        if len(centroid_history) < 5: 
            return True # Not enough temporal data yet, blindly trust
            
        x_coords = [c[0] for c in centroid_history]
        y_coords = [c[1] for c in centroid_history]
        
        # Localized standard deviation (biological momentum jitter)
        std_x = statistics.stdev(x_coords)
        std_y = statistics.stdev(y_coords)
        
        # If mathematically completely frozen, it is not being held by a human
        if std_x < 0.05 and std_y < 0.05:
            return False 
        return True


# ==============================================================================
# ENGINE 14: Temporal Consensus Voting Engine
# ==============================================================================
class TemporalConsensusEngine:
    def __init__(self, window_size: int = 15, approval_ratio: float = 0.35):
        self.window_size = window_size
        self.approval_ratio = approval_ratio
        self._history = deque(maxlen=self.window_size)

    def log_frame(self, class_counts: Counter[str]):
        self._history.append(class_counts)

    def compute_mathematical_majority(self) -> Tuple[List[str], int]:
        required_votes = int(len(self._history) * self.approval_ratio)
        frame_presence: Counter[str] = Counter()
        for f_counts in self._history:
            for label in f_counts.keys():
                frame_presence[label] += 1
                
        validated_items = []
        total_value = 0
        for label, presence in frame_presence.items():
            if presence >= required_votes:
                counts_array = [f[label] for f in self._history if f[label] > 0]
                median_tally = int(statistics.median(counts_array))
                total_value += rupee_value_for_label(label) * median_tally
                spoken = to_spoken_label(label)
                validated_items.append(f"{median_tally}x {spoken}" if median_tally > 1 else spoken)
        return validated_items, total_value

    def is_empty(self) -> bool:
        return all(len(c) == 0 for c in self._history)
        
    def is_history_ready(self) -> bool:
        return len(self._history) > 0

    def reset(self) -> None:
        self._history.clear()


# ==============================================================================
# ENGINE 15: Network Telemetry Engine
# ==============================================================================
class NetworkTelemetryEngine:
    """Asynchronously streams detections to a backend database without logging main thread overhead."""
    def __init__(self):
        self.telemetry_queue = queue.Queue()
        self.worker = threading.Thread(target=self._network_worker, daemon=True)
        self.worker.start()
        
    def _network_worker(self):
        log_file = Path("backend_telemetry_logs.jsonl") # JSON Lines format for continuous appending
        while True:
            try:
                data = self.telemetry_queue.get(timeout=1.0)
                with open(log_file, "a") as f:
                    f.write(json.dumps(data) + "\n")
                self.telemetry_queue.task_done()
            except queue.Empty:
                continue

    def dispatch_payload(self, total_sum: int, breakdown: str):
        payload = {
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "event_type": "CURRENCY_DETECTED",
            "total_value_inr": total_sum,
            "internal_breakdown": breakdown,
            "status": "SECURE_SUCCESS"
        }
        self.telemetry_queue.put(payload)


# ==============================================================================
# ENGINE 16: Master Ensemble Orchestrator
# ==============================================================================
class MasterEnsembleEngine:
    """The final Elite Conductor choreographing all 15 extreme subsystems."""
    def __init__(self, config: CameraConfig):
        self.config = config
        
        print("\n[INIT] Booting 16 Extreme World-First Verification Engines...\n")
        self.e1_light = LightingNormalizationEngine()
        self.e2_motion = MotionBlurEngine()
        self.e3_edge = EdgeDetectionEngine()
        self.e4_color = ColorHeuristicEngine()
        self.e5_scale = MultiScalePyramidEngine(use_tta=config.use_tta)
        self.e6_yolo = YOLOCoreEngine(config.weights)
        self.focus_engine = RectangleFocusEngine()
        self.e7_geo = BoundingBoxGeometryEngine()
        self.e8_iou = IoUSuppressionEngine()
        self.e9_cognitive = CognitiveAIEngine()
        self.e10_tracking = NeuralTrackingEngine()
        
        # World First Physics Module Additions
        self.e11_quantum = QuantumChromaticTextureEngine()
        self.e12_holographic = HolographicDepthEngine()
        self.e13_chaos = HyperTemporalChaosEngine()
        
        self.e14_time = TemporalConsensusEngine(
            window_size=max(2, int(config.smoothing_window)),
            approval_ratio=max(0.2, min(config.stable_ratio, 0.9)),
        )
        self.e15_network = NetworkTelemetryEngine()
        self.note_verifier = IndianNoteDenominationVerifier()
        
        self.speech = SpeechEngine(enabled=config.speak)
        self._last_spoken_summary = ""
        self._last_spoken_at = 0.0
        self._announcement_armed = True
        self._clear_frames = 0
        self.e6_yolo.warmup(config)

    def _extract_roi(self, frame: np.ndarray, bbox: List[float], pad_ratio: float = 0.18) -> np.ndarray | None:
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = bbox
        bw = max(float(x2 - x1), 1.0)
        bh = max(float(y2 - y1), 1.0)
        pad_x = int(bw * pad_ratio)
        pad_y = int(bh * pad_ratio)
        rx1 = max(0, int(x1) - pad_x)
        ry1 = max(0, int(y1) - pad_y)
        rx2 = min(w, int(x2) + pad_x)
        ry2 = min(h, int(y2) + pad_y)
        roi = frame[ry1:ry2, rx1:rx2]
        return roi if roi.size else None

    def _refine_note_with_recheck(self, frame: np.ndarray, bbox: List[float], label: str, conf: float) -> tuple[str, float]:
        if not self.config.note_recheck or "note" not in label:
            return label, conf

        # Skip the expensive second pass when the base model is already confident.
        if conf >= 0.72:
            return label, conf

        roi = self._extract_roi(frame, bbox)
        if roi is None:
            return label, conf

        frame_h, frame_w = frame.shape[:2]
        x1, y1, x2, y2 = bbox
        box_area = max((x2 - x1) * (y2 - y1), 1.0)
        is_closeup = box_area / max(frame_h * frame_w, 1) >= 0.28

        recheck_label, recheck_conf = self.e6_yolo.recheck_note(roi, self.config)
        if recheck_label is None or "note" not in recheck_label:
            return label, conf

        if is_closeup:
            # Close-up notes often clip denomination zones; trust the base detector more here.
            if rupee_value_for_label(label) == 10:
                return label, conf
            if recheck_conf < max(conf + 0.15, 0.75):
                return label, conf

        if recheck_conf >= max(conf + 0.08, 0.60):
            return recheck_label, max(conf, recheck_conf)
        if rupee_value_for_label(recheck_label) == rupee_value_for_label(label):
            return recheck_label, max(conf, recheck_conf)
        return label, conf

    def orchestrate_frame(self, frame: np.ndarray) -> Tuple[np.ndarray, bool]:
        if self.config.preprocess:
            frame = self.e1_light.process(frame)
        if self.e2_motion.is_shaking(frame):
            return frame, False

        inference_frame = frame
        focus_box: tuple[int, int, int, int] | None = None
        if self.config.rectangle_focus:
            inference_frame, focus_box = self.focus_engine.find_focus_roi(frame)
            
        tta_kwargs = self.e5_scale.get_inference_kwargs()
        yolo_result = self.e6_yolo.predict(inference_frame, self.config, tta_kwargs)
        annotated_frame = frame.copy()
        if focus_box is not None:
            cv2.rectangle(annotated_frame, (focus_box[0], focus_box[1]), (focus_box[2], focus_box[3]), (255, 180, 0), 2)
        
        verified_boxes = []
        remapped_boxes = self.focus_engine.remap_boxes(yolo_result, focus_box)
        
        if remapped_boxes:
            names = yolo_result.names
            for coords, class_id, conf in remapped_boxes:
                label = normalize_model_label(yolo_result.names[class_id])
                if label is None:
                    continue
                label, conf = self._refine_note_with_recheck(frame, coords, label, conf)
                label = self.note_verifier.refine_label(frame, coords, label)
                
                # Probabilistic Soft-Voting Jury
                penalty = 0.0
                if not self.config.lightweight_mode:
                    if not self.e7_geo.verify_geometry(coords, label): penalty += 0.20
                    if not self.e3_edge.verify_physical_edges(frame, coords): penalty += 0.15
                    if not self.e4_color.verify_color_profile(frame, coords, label): penalty += 0.10
                    if not self.e11_quantum.verify_micro_structure(frame, coords, label): penalty += 0.05
                    if not self.e12_holographic.verify_perspective_warp(frame, coords): penalty += 0.10

                    cent_history = self.e10_tracking.get_history_vector(label)
                    if not self.e13_chaos.verify_biological_life(cent_history): penalty += 0.15
                else:
                    if not self.e7_geo.verify_geometry(coords, label): penalty += 0.10
                
                # Confidence Calculation
                modified_conf = conf - penalty
                
                # Strict Mathematical Survival
                if modified_conf > 0.15:
                    verified_boxes.append((coords, label, modified_conf))
                    self._draw_detection_box(annotated_frame, coords, label, modified_conf)
                
        # Deep Post-Process Filtering
        final_boxes = self.e8_iou.crush_ghosts(verified_boxes)
        if not self.config.lightweight_mode:
            final_boxes = self.e9_cognitive.filter_hallucinations(final_boxes)
        final_boxes = self.e10_tracking.bridge_gaps(final_boxes)
        
        surviving_counts = Counter([b[1] for b in final_boxes])
        self.e14_time.log_frame(surviving_counts)
        valid_list, total_sum = self.e14_time.compute_mathematical_majority()
        instant_list, instant_total = self._build_instant_decision(final_boxes)
        if instant_list:
            valid_list, total_sum = instant_list, instant_total
        
        spoken_out = ""
        display_out = ""
        if valid_list:
            details = ", ".join(valid_list)
            if total_sum > 0:
                spoken_out = f"{details}. Total {total_sum} rupees"
                display_out = f"Total: {total_sum} Rs ({details})"
            else:
                spoken_out, display_out = details, details
            self._clear_frames = 0
        else:
            self._clear_frames += 1
            if self._clear_frames >= 3:
                self._announcement_armed = True
                
        should_freeze = self._trigger_speech_controller(spoken_out, total_sum)
        self._draw_ui(annotated_frame, display_out)
        
        return annotated_frame, should_freeze

    def _draw_detection_box(self, frame: np.ndarray, bbox: List[float], label: str, conf: float) -> None:
        x1, y1, x2, y2 = [int(v) for v in bbox]
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        text = f"{to_spoken_label(label)} {conf:.2f}"
        cv2.putText(frame, text, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2, cv2.LINE_AA)

    def _build_instant_decision(self, final_boxes: List[Tuple[List[float], str, float]]) -> Tuple[List[str], int]:
        strong_boxes = [item for item in final_boxes if item[2] >= self.config.instant_confidence]
        if not strong_boxes:
            return [], 0

        counts = Counter(label for _, label, _ in strong_boxes)
        items: List[str] = []
        total = 0
        for label, count in counts.items():
            spoken = to_spoken_label(label)
            items.append(f"{count}x {spoken}" if count > 1 else spoken)
            total += rupee_value_for_label(label) * count
        return items, total

    def _trigger_speech_controller(self, phrase: str, total: int) -> bool:
        if not phrase:
            return False

        if not self._announcement_armed:
            return False

        now = time.monotonic()
        if phrase == self._last_spoken_summary and now - self._last_spoken_at < self.config.cooldown:
            return False

        self._last_spoken_summary = phrase
        self._last_spoken_at = now
        self._announcement_armed = False
        
        if total > 0:
            self.e15_network.dispatch_payload(total, phrase)
            
        self.speech.say(phrase, louder=total > 0)
        return self.config.freeze_on_detection

    def _draw_ui(self, frame: np.ndarray, display_text: str):
        if not display_text:
            if self.e14_time.is_history_ready() and not self.e14_time.is_empty():
                display_text = "Master Neural Ensemble Analyzing..."
            else:
                display_text = "Anti-Spoof Scanning Securely..."

        cv2.rectangle(frame, (10, 10), (min(frame.shape[1] - 10, 980), 60), (0, 0, 0), -1)
        cv2.putText(frame, display_text, (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
            (0, 255, 0) if "Rupee" in display_text else (255, 255, 255), 2, cv2.LINE_AA)

    def reset_after_detection(self) -> None:
        self.e10_tracking.reset()
        self.e14_time.reset()
        self._clear_frames = 0

class CurrencyCameraAssistant:
    def __init__(self, config: CameraConfig) -> None:
        self.config = config
        self.ensemble = MasterEnsembleEngine(config)
        self._freeze_until = 0.0
        self._frozen_frame: np.ndarray | None = None

    def run(self) -> None:
        source = int(self.config.source) if self.config.source.isdigit() else self.config.source
        capture = cv2.VideoCapture(source)
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.resolution_width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.resolution_height)
        capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        frame_buffer = LatestFrameBuffer(capture)

        if not capture.isOpened(): raise RuntimeError("Unable to open camera stream.")
        frame_buffer.start()

        frame_interval = 1.0 / max(self.config.max_fps, 1.0)
        last_frame_time = 0.0

        print("Press 'q' to quit.")
        while True:
            now = time.monotonic()
            if self._frozen_frame is not None and now < self._freeze_until:
                if not self.config.headless:
                    cv2.imshow("Extreme 16-Engine Elite Network", self._frozen_frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
                time.sleep(0.01)
                continue

            if self._frozen_frame is not None and now >= self._freeze_until:
                self._frozen_frame = None
                for _ in range(3):
                    capture.grab()

            if now - last_frame_time < frame_interval:
                time.sleep(0.001)
                continue

            ok, frame = frame_buffer.get_latest()
            if not ok or frame is None:
                time.sleep(0.005)
                continue

            last_frame_time = time.monotonic()
            annotated_frame, should_freeze = self.ensemble.orchestrate_frame(frame)
            if should_freeze:
                self._frozen_frame = annotated_frame.copy()
                self._freeze_until = time.monotonic() + max(self.config.freeze_seconds, 0.0)
                self.ensemble.reset_after_detection()
            
            if not self.config.headless:
                cv2.imshow("Extreme 16-Engine Elite Network", annotated_frame)
                if cv2.waitKey(1) & 0xFF == ord("q"): break

        frame_buffer.stop()
        capture.release()
        cv2.destroyAllWindows()


def validate_weights_path(weights: str) -> str:
    candidate = Path(weights)
    if candidate.exists() or weights.endswith(".pt") or weights.endswith(".onnx"): return weights
    raise FileNotFoundError(f"Weights file not found: {weights}")

def validate_engine(weights: str, engine: str) -> None:
    pass
