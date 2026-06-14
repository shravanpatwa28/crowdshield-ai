"""
MODULE 2 — flow_analyser.py
============================
Deep optical flow using RAFT (Recurrent All-Pairs Field Transforms)
This is a CVPR 2020 state-of-the-art model — far better than Farneback.

Why RAFT over Farneback:
- Farneback: hand-crafted polynomial expansion, fails in occlusion
- RAFT: trained on FlyingChairs + FlyingThings3D datasets
- RAFT handles: fast motion, occlusion, low texture, crowds
- EPE (End-Point Error): RAFT=1.5px vs Farneback=8.3px on Sintel
"""

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import circstd
from typing import Optional, Tuple


class RAFTFlowAnalyser:
    """
    Uses torchvision's pretrained RAFT model for dense optical flow.
    Falls back to Farneback if RAFT is not available (no GPU / memory).
    """
    def __init__(self, use_raft: bool = True, device: str = "cpu"):
        self.device    = torch.device(device)
        self.use_raft  = use_raft
        self.prev_frame = None
        self.raft_model = None

        if use_raft:
            try:
                from torchvision.models.optical_flow import raft_small, Raft_Small_Weights
                weights = Raft_Small_Weights.DEFAULT
                self.raft_model = raft_small(weights=weights).to(self.device)
                self.raft_model.eval()
                self.transforms = weights.transforms()
                print("  [Flow] RAFT model loaded successfully.")
            except Exception as e:
                print(f"  [Flow] RAFT unavailable ({e}), using Farneback fallback.")
                self.use_raft = False

    def _raft_flow(self, frame1: np.ndarray, frame2: np.ndarray) -> np.ndarray:
        """Run RAFT optical flow between two BGR frames."""
        def to_tensor(f):
            t = torch.from_numpy(f).permute(2, 0, 1).float() / 255.0
            return t.unsqueeze(0).to(self.device)

        t1 = to_tensor(frame1)
        t2 = to_tensor(frame2)

        # RAFT expects [N, C, H, W], H and W must be divisible by 8
        _, _, h, w = t1.shape
        h8 = (h // 8) * 8
        w8 = (w // 8) * 8
        t1 = F.interpolate(t1, size=(h8, w8), mode='bilinear', align_corners=False)
        t2 = F.interpolate(t2, size=(h8, w8), mode='bilinear', align_corners=False)

        with torch.no_grad():
            flow_predictions = self.raft_model(t1, t2)
            flow = flow_predictions[-1]   # Last iteration = most refined

        flow_np = flow.squeeze(0).permute(1, 2, 0).cpu().numpy()
        # Resize back to original frame size
        flow_np = cv2.resize(flow_np, (w, h))
        return flow_np

    def _farneback_flow(self, frame1: np.ndarray, frame2: np.ndarray) -> np.ndarray:
        """Farneback dense optical flow (CPU fallback)."""
        g1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
        g2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)
        return cv2.calcOpticalFlowFarneback(
            g1, g2, None,
            pyr_scale=0.5, levels=3, winsize=15,
            iterations=3, poly_n=5, poly_sigma=1.2, flags=0
        )

    def analyse(self, frame: np.ndarray) -> dict:
        """
        Analyse crowd motion from a single frame (compares to previous).

        Returns dict with:
          chaos_score   : directional entropy (higher = more chaotic)
          mean_speed    : average pixel displacement per frame
          flow          : raw (H,W,2) flow field
          direction_std : circular std dev of motion angles
          zone_chaos    : per-zone chaos scores (for heatmap)
        """
        result = {
            "chaos_score":   0.0,
            "mean_speed":    0.0,
            "flow":          None,
            "direction_std": 0.0,
            "zone_chaos":    None,
        }

        if self.prev_frame is None:
            self.prev_frame = frame.copy()
            return result

        # Compute flow
        if self.use_raft and self.raft_model is not None:
            flow = self._raft_flow(self.prev_frame, frame)
        else:
            flow = self._farneback_flow(self.prev_frame, frame)

        self.prev_frame = frame.copy()
        result["flow"] = flow

        # Compute magnitude and angle
        magnitude, angle = cv2.cartToPolar(
            flow[..., 0], flow[..., 1], angleInDegrees=True
        )

        # Only analyse pixels with significant motion
        motion_mask = magnitude > 1.5
        result["mean_speed"] = float(np.mean(magnitude))

        if motion_mask.sum() > 50:
            moving_angles = angle[motion_mask]
            moving_mags   = magnitude[motion_mask]

            # Circular std dev — key metric for stampede detection
            # Normal crowd (marching): low std dev (all moving same way)
            # Stampede / panic:         high std dev (chaos in all directions)
            angle_rad   = np.deg2rad(moving_angles)
            sin_mean    = np.mean(np.sin(angle_rad))
            cos_mean    = np.mean(np.cos(angle_rad))
            r           = np.sqrt(sin_mean**2 + cos_mean**2)
            circ_std    = np.sqrt(-2 * np.log(np.clip(r, 1e-6, 1.0)))

            # Weight chaos by speed — fast + chaotic = dangerous
            chaos_score = float(circ_std * np.mean(moving_mags))

            result["chaos_score"]   = chaos_score
            result["direction_std"] = float(circ_std)

        # Zone-based chaos (divide frame into 3x3 grid)
        h, w = flow.shape[:2]
        zone_chaos = np.zeros((3, 3))
        for zi in range(3):
            for zj in range(3):
                y1, y2 = zi*h//3, (zi+1)*h//3
                x1, x2 = zj*w//3, (zj+1)*w//3
                zone_flow  = flow[y1:y2, x1:x2]
                zone_mag   = magnitude[y1:y2, x1:x2]
                zone_angle = angle[y1:y2, x1:x2]
                zone_mask  = zone_mag > 1.5
                if zone_mask.sum() > 20:
                    a_rad    = np.deg2rad(zone_angle[zone_mask])
                    s, c     = np.mean(np.sin(a_rad)), np.mean(np.cos(a_rad))
                    r_z      = np.sqrt(s**2 + c**2)
                    zone_chaos[zi, zj] = np.sqrt(-2*np.log(np.clip(r_z,1e-6,1))) * np.mean(zone_mag[zone_mask])
        result["zone_chaos"] = zone_chaos

        return result

    def visualise_flow(self, frame: np.ndarray, flow: Optional[np.ndarray],
                       step: int = 20) -> np.ndarray:
        """Draw flow vectors as arrows, coloured by speed."""
        if flow is None:
            return frame
        vis = frame.copy()
        h, w = frame.shape[:2]
        y_coords, x_coords = np.mgrid[step//2:h:step, step//2:w:step]
        y_flat, x_flat = y_coords.ravel(), x_coords.ravel()
        fx = flow[y_flat, x_flat, 0]
        fy = flow[y_flat, x_flat, 1]
        mags = np.sqrt(fx**2 + fy**2)

        for i in range(len(x_flat)):
            if mags[i] < 1.5:
                continue
            sx, sy = int(x_flat[i]), int(y_flat[i])
            ex = int(sx + fx[i] * 2.5)
            ey = int(sy + fy[i] * 2.5)
            ex, ey = np.clip(ex, 0, w-1), np.clip(ey, 0, h-1)
            norm  = min(mags[i] / 12.0, 1.0)
            color = (
                int(255*(1-norm)),   # B  (blue when slow)
                int(80*(1-norm)),    # G
                int(255*norm)        # R  (red when fast)
            )
            cv2.arrowedLine(vis, (sx, sy), (ex, ey), color, 1, tipLength=0.35)
        return vis

    def visualise_zone_chaos(self, frame: np.ndarray,
                              zone_chaos: Optional[np.ndarray]) -> np.ndarray:
        """Overlay per-zone chaos intensity as transparent rectangles."""
        if zone_chaos is None:
            return frame
        vis    = frame.copy()
        h, w   = frame.shape[:2]
        max_c  = zone_chaos.max() + 1e-6

        for zi in range(3):
            for zj in range(3):
                intensity = zone_chaos[zi, zj] / max_c
                y1, y2    = zi*h//3, (zi+1)*h//3
                x1, x2    = zj*w//3, (zj+1)*w//3
                overlay   = vis.copy()
                # Color: green (safe) → red (danger)
                r = int(255 * intensity)
                g = int(255 * (1 - intensity))
                cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, g, r), -1)
                cv2.addWeighted(overlay, 0.25, vis, 0.75, 0, vis)
                cv2.rectangle(vis, (x1, y1), (x2, y2), (0, g, r), 1)
                if intensity > 0.3:
                    cv2.putText(vis, f"{intensity:.2f}", (x1+5, y2-8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                                (0, g, r), 1)
        return vis
