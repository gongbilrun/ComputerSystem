"""Did the camera move since calibration? (bumped, rotated on its clip)

A camera that rolls by 2-3 degrees after calibration turns every upright
frame into a "side lean" (tools/evaluate.py: 3 deg roll -> good/bad accuracy
0.95 -> 0.77). The person cannot tell this apart from leaning, but the room
behind the person can: the background is matched against the picture taken
when calibration finished, with the person's box masked out, and the
rotation/shift found there is undone on the keypoints.

Only OpenCV and numpy; ~10-30 ms per frame at 320x240.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

Box = tuple[float, float, float, float]


@dataclass
class Motion:
    roll_deg: float          # camera rotation; keypoints are rotated back by this
    dx: float                # shift in frame pixels
    dy: float
    inliers: int
    matrix: np.ndarray       # 2x3, current frame -> calibration frame (frame pixels)


class CameraMotion:
    def __init__(self, work_width: int = 320, min_inliers: int = 30,
                 max_scale_change: float = 0.05, box_margin: float = 0.12):
        self.work_width = work_width
        self.min_inliers = min_inliers
        self.max_scale_change = max_scale_change
        self.box_margin = box_margin
        self.orb = cv2.ORB_create(nfeatures=600, fastThreshold=12)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        self._ref: Optional[tuple[list, np.ndarray]] = None
        self._scale = 1.0

    @property
    def has_reference(self) -> bool:
        return self._ref is not None

    def _features(self, frame: np.ndarray, box: Optional[Box]):
        h, w = frame.shape[:2]
        self._scale = self.work_width / float(w)
        small = cv2.resize(frame, (self.work_width, int(round(h * self._scale))),
                           interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small
        mask = np.full(gray.shape, 255, np.uint8)
        if box is not None:
            x1, y1, x2, y2 = box
            mx, my = (x2 - x1) * self.box_margin, (y2 - y1) * self.box_margin
            s = self._scale
            cv2.rectangle(mask, (int((x1 - mx) * s), int((y1 - my) * s)),
                          (int((x2 + mx) * s), int((y2 + my) * s)), 0, -1)
        return self.orb.detectAndCompute(gray, mask)

    def set_reference(self, frame: np.ndarray, box: Optional[Box]) -> bool:
        kp, des = self._features(frame, box)
        if des is None or len(kp) < self.min_inliers:
            self._ref = None
            return False
        self._ref = (kp, des)
        return True

    def estimate(self, frame: np.ndarray, box: Optional[Box]) -> Optional[Motion]:
        """Rotation and shift of the camera since set_reference(), or None
        when the background has too little texture to tell."""
        if self._ref is None:
            return None
        kp, des = self._features(frame, box)
        if des is None or len(kp) < self.min_inliers:
            return None
        ref_kp, ref_des = self._ref
        matches = self.matcher.match(des, ref_des)
        if len(matches) < self.min_inliers:
            return None
        cur = np.float32([kp[m.queryIdx].pt for m in matches]) / self._scale
        ref = np.float32([ref_kp[m.trainIdx].pt for m in matches]) / self._scale
        matrix, inl = cv2.estimateAffinePartial2D(cur, ref, method=cv2.RANSAC,
                                                  ransacReprojThreshold=3.0, maxIters=2000)
        if matrix is None or inl is None:
            return None
        inliers = int(inl.sum())
        scale = math.hypot(matrix[0, 0], matrix[1, 0])
        if inliers < self.min_inliers or abs(scale - 1.0) > self.max_scale_change:
            return None
        roll = math.degrees(math.atan2(matrix[1, 0], matrix[0, 0]))
        return Motion(roll_deg=-roll, dx=-float(matrix[0, 2]), dy=-float(matrix[1, 2]),
                      inliers=inliers, matrix=matrix.astype(np.float64))
