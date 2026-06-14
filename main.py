"""
MODULE 4 — main.py (FIXED)
"""

import cv2
import numpy as np
import argparse
import time
import json
import os
from collections import deque
from datetime import datetime

from detector      import PersonDetector, CrowdDensityEstimator
from flow_analyser import RAFTFlowAnalyser
from lstm_classifier import (
    RealtimeClassifier, build_feature_vector,
    STATE_LABELS, STATE_COLORS
)


# ─────────────────────────────────────────────
#  DIRECT THRESHOLD CLASSIFIER (bypasses LSTM buffer issue)
# ─────────────────────────────────────────────
def classify_direct(chaos_score, density_ratio):
    """
    Directly classify using raw chaos and density values.
    No normalisation, no buffer delay.
    """
    if chaos_score > 25.0:
        return "DANGER", 3
    elif chaos_score > 12.0 or density_ratio > 0.22:
        return "WARNING", 2
    elif chaos_score > 5.0 or density_ratio > 0.12:
        return "DENSE", 1
    else:
        return "SAFE", 0


# ─────────────────────────────────────────────
#  ALERT SYSTEM
# ─────────────────────────────────────────────
class AlertSystem:
    def __init__(self, log_path="stampede_alerts.json", cooldown_s=30):
        self.log_path     = log_path
        self.cooldown     = cooldown_s
        self.last_alert_t = 0
        self.alert_log    = []

    def trigger(self, state_label, density, chaos, frame_idx, zone_chaos=None):
        now = time.time()
        if now - self.last_alert_t < self.cooldown:
            return False
        self.last_alert_t = now
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        event = {
            "timestamp": timestamp,
            "frame":     frame_idx,
            "state":     state_label,
            "density":   round(density * 100, 1),
            "chaos":     round(chaos, 2),
        }
        self.alert_log.append(event)
        with open(self.log_path, "w") as f:
            json.dump(self.alert_log, f, indent=2)
        print(f"\n  ALERT [{timestamp}] State={state_label} | "
              f"Density={density*100:.1f}% | Chaos={chaos:.2f}")
        return True


# ─────────────────────────────────────────────
#  HUD RENDERER
# ─────────────────────────────────────────────
STATE_COLORS = {
    "SAFE":    (0, 200, 0),
    "DENSE":   (0, 200, 230),
    "WARNING": (0, 140, 255),
    "DANGER":  (0, 0, 220),
}

class HUDRenderer:
    def __init__(self):
        self.fps_buf = deque(maxlen=30)
        self.t_prev  = time.time()

    def tick(self):
        t = time.time()
        self.fps_buf.append(1.0 / max(t - self.t_prev, 1e-5))
        self.t_prev = t
        return np.mean(self.fps_buf)

    def render(self, frame, state_label, state_idx, density, chaos,
               speed, n_persons, fps, alert_duration):
        h, w  = frame.shape[:2]
        color = STATE_COLORS.get(state_label, (200, 200, 200))

        # Top banner
        cv2.rectangle(frame, (0, 0), (w, 64), (0, 0, 0), -1)
        cv2.rectangle(frame, (0, 0), (w, 64), color, 3)
        cv2.putText(frame, f"CROWD STATE: {state_label}",
                    (14, 44), cv2.FONT_HERSHEY_SIMPLEX, 1.1, color, 2)

        # Metrics panel bottom-left
        panel_y = h - 155
        cv2.rectangle(frame, (0, panel_y), (310, h), (0, 0, 0), -1)

        metrics = [
            (f"Density  : {density*100:.1f}%",  density / 0.30),
            (f"Chaos    : {chaos:.2f}",          chaos / 80.0),
            (f"Speed    : {speed:.1f} px/f",     min(speed / 8, 1)),
            (f"Persons  : ~{n_persons}",         None),
            (f"FPS      : {fps:.1f}",            None),
        ]
        for i, (label, bar_val) in enumerate(metrics):
            y = panel_y + 22 + i * 26
            cv2.putText(frame, label, (10, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200, 200, 200), 1)
            if bar_val is not None:
                bv   = min(max(bar_val, 0), 1.0)
                bclr = (0,200,0) if bv<0.5 else (0,140,255) if bv<0.85 else (0,0,220)
                cv2.rectangle(frame, (200, y-11), (200+int(bv*100), y-2), bclr, -1)

        # DANGER flash
        if state_label == "DANGER":
            if int(time.time() * 2) % 2 == 0:
                overlay = frame.copy()
                cv2.rectangle(overlay, (0, 0), (w, h), (0, 0, 180), -1)
                cv2.addWeighted(overlay, 0.12, frame, 0.88, 0, frame)
            cv2.putText(frame,
                        f"STAMPEDE RISK — {alert_duration:.0f}s",
                        (w//2 - 170, h - 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 0, 255), 2)

        return frame


# ─────────────────────────────────────────────
#  MAIN PIPELINE
# ─────────────────────────────────────────────
def run(video_source=0, model_path=None, save_path=None,
        use_raft=True, show_window=True):

    print("\n" + "="*60)
    print("   STAMPEDE DETECTION — AI/ML SYSTEM (Advanced)")
    print("="*60)

    cap = cv2.VideoCapture(video_source)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open: {video_source}")

    W   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    FPS = cap.get(cv2.CAP_PROP_FPS) or 30

    writer = None
    if save_path:
        fourcc = cv2.VideoWriter_fourcc(*"XVID")
        writer = cv2.VideoWriter(save_path, fourcc, FPS, (W, H))

    print("\n  Loading AI models...")
    detector    = PersonDetector(model_size="n", conf_threshold=0.25)
    density_est = CrowdDensityEstimator(use_deep_model=False)
    flow_an     = RAFTFlowAnalyser(use_raft=use_raft)
    alert_sys   = AlertSystem(log_path="stampede_alerts.json")
    hud         = HUDRenderer()
    print("  All models loaded.\n")

    frame_idx     = 0
    alert_start_t = None
    history       = []

    # Smoothing buffer
    state_buf = deque(maxlen=5)

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1

        # 1. Person detection
        detections, _ = detector.detect(frame)

        # 2. Crowd density
        density_ratio, density_map = density_est.estimate_from_detections(
            frame, detections
        )

        # 3. Optical flow
        flow_result   = flow_an.analyse(frame)
        chaos_score   = flow_result["chaos_score"]
        mean_speed    = flow_result["mean_speed"]
        zone_chaos    = flow_result["zone_chaos"]

        # 4. Direct classification (raw values — no normalisation issue)
        state_label, state_idx = classify_direct(chaos_score, density_ratio)

        # Smooth over 20 frames
        state_buf.append(state_idx)
        from collections import Counter
        smoothed_idx   = Counter(state_buf).most_common(1)[0][0]
        state_label    = STATE_LABELS[smoothed_idx]
        is_alert       = smoothed_idx >= 2

        # 5. Alert
        if is_alert:
            alert_sys.trigger(state_label, density_ratio,
                              chaos_score, frame_idx, zone_chaos)
            if alert_start_t is None:
                alert_start_t = time.time()
        else:
            alert_start_t = None

        alert_dur = time.time() - alert_start_t if alert_start_t else 0.0

        # 6. Visualise
        vis = density_est.render_heatmap(frame.copy(), density_map)
        vis = flow_an.visualise_flow(vis, flow_result["flow"])
        vis = flow_an.visualise_zone_chaos(vis, zone_chaos)

        for det in detections:
            x1, y1, x2, y2 = det.bbox
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 180), 1)

        fps = hud.tick()
        vis = hud.render(vis, state_label, smoothed_idx,
                         density_ratio, chaos_score, mean_speed,
                         len(detections), fps, alert_dur)

        # 7. Log
        history.append({
            "frame":     frame_idx,
            "state":     state_label,
            "density":   density_ratio,
            "chaos":     chaos_score,
            "n_persons": len(detections)
        })

        if frame_idx % 60 == 0:
            print(f"  Frame {frame_idx:5d} | {state_label:<8} | "
                  f"Density:{density_ratio*100:5.1f}% | "
                  f"Chaos:{chaos_score:6.2f} | "
                  f"Persons:~{len(detections):3d} | FPS:{fps:.1f}")

        if writer:
            writer.write(vis)

        if show_window:
            cv2.imshow("Stampede Detection", vis)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("s"):
                cv2.imwrite(f"snapshot_{frame_idx}.jpg", vis)

    cap.release()
    if writer:
        writer.release()
    try:
        cv2.destroyAllWindows()
    except:
        pass

    with open("session_log.json", "w") as f:
        json.dump(history, f, indent=2)

    print("\n" + "="*60)
    print("  SESSION SUMMARY")
    print("="*60)
    print(f"  Frames processed : {frame_idx}")
    print(f"  Alerts triggered : {len(alert_sys.alert_log)}")
    danger_frames  = sum(1 for h in history if h["state"] == "DANGER")
    warning_frames = sum(1 for h in history if h["state"] == "WARNING")
    print(f"  DANGER frames    : {danger_frames}")
    print(f"  WARNING frames   : {warning_frames}")
    if history:
        print(f"  Peak density     : {max(h['density'] for h in history)*100:.1f}%")
        print(f"  Peak chaos       : {max(h['chaos'] for h in history):.2f}")
        print(f"  DEBUG states     : {set(h['state'] for h in history)}")
    print(f"  Log saved        : session_log.json")
    print(f"  Alerts saved     : stampede_alerts.json")
    print("="*60 + "\n")


# ─────────────────────────────────────────────
#  STREAMLIT DASHBOARD
# ─────────────────────────────────────────────
def launch_dashboard():
    import streamlit as st
    import plotly.graph_objects as go
    import plotly.express as px
    import pandas as pd

    st.set_page_config(page_title="Stampede Detection", page_icon="🚨", layout="wide")
    st.title("🚨 AI-Powered Stampede Detection System")
    st.markdown("Real-time crowd safety monitoring using YOLOv8 + RAFT Flow")

    if os.path.exists("session_log.json"):
        with open("session_log.json") as f:
            log = json.load(f)
        df = pd.DataFrame(log)

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Frames",  len(df))
        col2.metric("DANGER Frames", (df["state"] == "DANGER").sum())
        col3.metric("Peak Density",  f"{df['density'].max()*100:.1f}%")
        col4.metric("Peak Chaos",    f"{df['chaos'].max():.2f}")

        st.subheader("Crowd metrics over time")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=df["frame"], y=df["density"]*100,
                                 name="Density %", line=dict(color="#3B8BD4")))
        fig.add_trace(go.Scatter(x=df["frame"], y=df["chaos"],
                                 name="Chaos score", line=dict(color="#E24B4A"),
                                 yaxis="y2"))
        fig.update_layout(
            yaxis=dict(title="Density (%)"),
            yaxis2=dict(title="Chaos score", overlaying="y", side="right"),
            height=350, margin=dict(l=0, r=0, t=10, b=0)
        )
        st.plotly_chart(fig, use_container_width=True)

        col_a, col_b = st.columns(2)
        with col_a:
            st.subheader("State distribution")
            state_counts = df["state"].value_counts().reset_index()
            state_counts.columns = ["State", "Count"]
            color_map = {"SAFE":"#3B8BD4","DENSE":"#1D9E75",
                         "WARNING":"#EF9F27","DANGER":"#E24B4A"}
            fig2 = px.pie(state_counts, names="State", values="Count",
                          color="State", color_discrete_map=color_map)
            st.plotly_chart(fig2, use_container_width=True)

        with col_b:
            st.subheader("Alert log")
            if os.path.exists("stampede_alerts.json"):
                with open("stampede_alerts.json") as f:
                    alerts = json.load(f)
                if alerts:
                    st.dataframe(pd.DataFrame(alerts), use_container_width=True)
                else:
                    st.info("No alerts triggered.")
    else:
        st.warning("Run detection first: python main.py --video crowd.mp4")


# ─────────────────────────────────────────────
#  ENTRY POINT
# ─────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--video",     type=str,  default=None)
    parser.add_argument("--model",     type=str,  default=None)
    parser.add_argument("--save",      type=str,  default=None)
    parser.add_argument("--no-raft",   action="store_true")
    parser.add_argument("--dashboard", action="store_true")
    parser.add_argument("--headless",  action="store_true")
    args = parser.parse_args()

    if args.dashboard:
        launch_dashboard()
    else:
        source = args.video if args.video else 0
        run(
            video_source = source,
            model_path   = args.model,
            save_path    = args.save,
            use_raft     = not args.no_raft,
            show_window  = not args.headless
        )