"""
MODULE 3 — lstm_classifier.py
==============================
LSTM-based temporal crowd state classifier.

Why LSTM over if/else thresholds:
- Learns temporal patterns: panic builds over TIME, not in one frame
- Trained on sequences of (density, chaos, speed) features
- Captures: slow buildup → sudden explosion → sustained danger
- Outputs probability distribution over 4 crowd states
- Can be trained on YOUR labelled crowd videos

States:
  0 = SAFE     (normal crowd)
  1 = DENSE    (crowded but controlled)
  2 = WARNING  (early panic signals)
  3 = DANGER   (stampede in progress)
"""

import numpy as np
import torch
import torch.nn as nn
from collections import deque
from dataclasses import dataclass
from typing import Tuple, Optional


# ─────────────────────────────────────────────
#  FEATURE VECTOR (per frame)
# ─────────────────────────────────────────────
FEATURE_DIM = 8   # Number of input features per frame

def build_feature_vector(
    density_ratio: float,
    person_count:  int,
    chaos_score:   float,
    mean_speed:    float,
    direction_std: float,
    zone_chaos_max: float,
    zone_chaos_std: float,
    frame_idx:     int
) -> np.ndarray:
    """
    Build a normalized feature vector for one frame.
    These are the inputs to the LSTM at each timestep.
    """
    return np.array([
        np.clip(density_ratio, 0, 1),             # 1. Crowd density (0-1)
        np.clip(person_count / 200.0, 0, 1),      # 2. Person count (normalised to 200 max)
        np.clip(chaos_score / 100.0, 0, 1),        # 3. Global chaos (normalised)
        np.clip(mean_speed / 10.0, 0, 1),         # 4. Mean pixel speed
        np.clip(direction_std / 3.14, 0, 1),      # 5. Directional entropy (0 to pi)
        np.clip(zone_chaos_max / 15.0, 0, 1),     # 6. Worst zone chaos
        np.clip(zone_chaos_std / 5.0, 0, 1),      # 7. Spread of zone chaos
        np.sin(frame_idx * 0.1) * 0.1 + 0.5,     # 8. Temporal phase (minor)
    ], dtype=np.float32)


# ─────────────────────────────────────────────
#  LSTM MODEL ARCHITECTURE
# ─────────────────────────────────────────────
class StampedeLSTM(nn.Module):
    """
    Bidirectional LSTM for crowd state classification.

    Architecture:
      Input: sequence of T feature vectors (T=30 frames = 1 second at 30fps)
      LSTM:  2 stacked bidirectional LSTM layers (hidden=64)
      Head:  Linear → 4-class softmax

    Training data needed:
      - Crowd videos with frame-level labels (SAFE/DENSE/WARNING/DANGER)
      - Recommended datasets: UCF-QNRF, ShanghaiTech, PETS2009
      - Can self-label your demo video using the rule-based system first,
        then fine-tune this LSTM on those pseudo-labels
    """
    def __init__(
        self,
        input_dim:   int = FEATURE_DIM,
        hidden_dim:  int = 64,
        num_layers:  int = 2,
        num_classes: int = 4,
        dropout:     float = 0.3
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0
        )

        self.attention = nn.Sequential(
            nn.Linear(hidden_dim * 2, 32),
            nn.Tanh(),
            nn.Linear(32, 1)
        )

        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes)
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        x shape: (batch, seq_len, input_dim)
        Returns: (logits, attention_weights)
        """
        lstm_out, _ = self.lstm(x)   # (batch, seq_len, hidden*2)

        # Attention over time steps — which frames matter most?
        attn_scores  = self.attention(lstm_out).squeeze(-1)      # (batch, seq_len)
        attn_weights = torch.softmax(attn_scores, dim=-1)        # (batch, seq_len)
        context      = (lstm_out * attn_weights.unsqueeze(-1)).sum(dim=1)  # (batch, hidden*2)

        logits = self.classifier(context)
        return logits, attn_weights


# ─────────────────────────────────────────────
#  TRAINING SCRIPT (run separately)
# ─────────────────────────────────────────────
def train_lstm(
    X: np.ndarray,       # shape: (N_sequences, seq_len, FEATURE_DIM)
    y: np.ndarray,       # shape: (N_sequences,) — class labels 0-3
    epochs: int = 50,
    lr: float = 1e-3,
    save_path: str = "stampede_lstm.pth"
) -> StampedeLSTM:
    """
    Train the LSTM on your labelled crowd video sequences.

    HOW TO GENERATE TRAINING DATA:
      1. Run the rule-based system (old code) on crowd videos
      2. Use its outputs as weak pseudo-labels
      3. Manually correct obvious errors in a CSV
      4. Call this function with the corrected labels

    Example:
      X, y = load_crowd_sequences("crowd_video.mp4", "labels.csv")
      model = train_lstm(X, y, epochs=100)
    """
    from torch.utils.data import TensorDataset, DataLoader

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n  Training LSTM on {device} | {len(X)} sequences | {epochs} epochs")

    # Dataset
    X_t   = torch.FloatTensor(X).to(device)
    y_t   = torch.LongTensor(y).to(device)
    ds    = TensorDataset(X_t, y_t)
    loader = DataLoader(ds, batch_size=32, shuffle=True)

    # Model
    model     = StampedeLSTM().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)

    # Class weights — DANGER class is rare, upweight it
    weights   = torch.FloatTensor([1.0, 1.2, 1.5, 2.5]).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)

    best_loss = float("inf")
    for epoch in range(epochs):
        model.train()
        total_loss, correct, total = 0, 0, 0
        for xb, yb in loader:
            optimizer.zero_grad()
            logits, _ = model(xb)
            loss      = criterion(logits, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item()
            correct    += (logits.argmax(1) == yb).sum().item()
            total      += len(yb)

        scheduler.step()
        acc = correct / total * 100
        avg_loss = total_loss / len(loader)

        if epoch % 10 == 0:
            print(f"  Epoch {epoch+1:3d}/{epochs} | Loss: {avg_loss:.4f} | Acc: {acc:.1f}%")

        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), save_path)

    print(f"\n  Best model saved → {save_path}")
    model.load_state_dict(torch.load(save_path))
    return model


# ─────────────────────────────────────────────
#  REAL-TIME CLASSIFIER WRAPPER
# ─────────────────────────────────────────────
STATE_LABELS = ["SAFE", "DENSE", "WARNING", "DANGER"]
STATE_COLORS = {
    "SAFE":    (0, 200, 0),
    "DENSE":   (0, 200, 230),
    "WARNING": (0, 140, 255),
    "DANGER":  (0, 0, 220),
}

@dataclass
class CrowdState:
    label:       str
    label_idx:   int
    confidence:  float
    probabilities: np.ndarray
    is_alert:    bool


class RealtimeClassifier:
    """
    Wraps StampedeLSTM for frame-by-frame real-time inference.

    Maintains a sliding window of the last SEQ_LEN frames,
    runs LSTM inference on each new frame, and returns
    a smoothed CrowdState prediction.
    """
    SEQ_LEN = 30   # 1 second at 30fps

    def __init__(self, model_path: Optional[str] = None):
        self.device       = torch.device("cpu")
        self.model        = StampedeLSTM().to(self.device)
        self.model.eval()
        self.feature_buf  = deque(maxlen=self.SEQ_LEN)
        self.state_buf    = deque(maxlen=15)    # Smooth over 0.5s

        # Fill buffer with zeros (neutral state)
        for _ in range(self.SEQ_LEN):
            self.feature_buf.append(np.zeros(FEATURE_DIM, dtype=np.float32))

        if model_path:
            try:
                self.model.load_state_dict(
                    torch.load(model_path, map_location=self.device)
                )
                print(f"  [Classifier] Loaded weights from {model_path}")
            except Exception as e:
                print(f"  [Classifier] No weights loaded ({e}). Using untrained model.")
                print("  [Classifier] Run train_lstm() to train on your data first.")
        else:
            print("  [Classifier] No model path given — using rule-based fallback.")
            print("  [Classifier] Train with: python lstm_classifier.py --train")

        self._use_rules = (model_path is None)

    def update(self, feature_vec: np.ndarray) -> CrowdState:
        """Push one frame's features and get current crowd state."""
        self.feature_buf.append(feature_vec)

        if self._use_rules:
            # Rule-based fallback (for hackathon demo without training)
            return self._rule_based(feature_vec)

        # LSTM inference on sliding window
        seq      = np.stack(list(self.feature_buf))   # (SEQ_LEN, FEATURE_DIM)
        x        = torch.FloatTensor(seq).unsqueeze(0).to(self.device)

        with torch.no_grad():
            logits, attn = self.model(x)
            probs        = torch.softmax(logits, dim=-1).squeeze().numpy()

        pred_idx  = int(np.argmax(probs))
        self.state_buf.append(pred_idx)

        # Smooth: use most frequent prediction in buffer
        from collections import Counter
        smoothed_idx = Counter(self.state_buf).most_common(1)[0][0]
        smoothed_conf = self.state_buf.count(smoothed_idx) / len(self.state_buf)

        label = STATE_LABELS[smoothed_idx]
        return CrowdState(
            label=label,
            label_idx=smoothed_idx,
            confidence=float(smoothed_conf * 100),
            probabilities=probs,
            is_alert=(smoothed_idx >= 2)
        )

    def _rule_based(self, fv: np.ndarray) -> CrowdState:
        """
        Fallback rule-based classifier (used when LSTM not trained yet).
        Uses the feature vector directly with thresholds.
        """
        density   = fv[0]
        chaos     = fv[2]
        speed     = fv[3]
        zone_max  = fv[5]

        if chaos > 40.0:
            idx = 3     # DANGER
        elif chaos > 10.0 or density > 0.20:
            idx = 2     # WARNING
        elif density > 0.12:
            idx = 1     # DENSE
        else:
            idx = 0     # SAFE
        
        self.state_buf.append(idx)
        from collections import Counter
        smoothed_idx = Counter(self.state_buf).most_common(1)[0][0]

        probs        = np.zeros(4, dtype=np.float32)
        probs[idx]   = 1.0
        label        = STATE_LABELS[smoothed_idx]

        return CrowdState(
            label=label,
            label_idx=smoothed_idx,
            confidence=float(self.state_buf.count(smoothed_idx)/len(self.state_buf)*100),
            probabilities=probs,
            is_alert=(smoothed_idx >= 2)
        )
