# TruthLens Prototype — Solo Build
# Core logic: per-frame deepfake scoring
# Input: any MP4 video | Output: frame-level manipulation timeline

import cv2, torch, json, os
import numpy as np
import matplotlib.pyplot as plt
from facenet_pytorch import MTCNN
from torchvision import transforms
from PIL import Image
import timm

# ── CONFIG ──────────────────────────────────────
SAMPLE_EVERY_N_FRAMES = 5     # process every 5th frame
FAKE_THRESHOLD = 0.5         # above this = flagged as fake
FACE_SIZE = (224, 224)      # EfficientNet input size

# ── STEP 1: Load models ──────────────────────────
def load_models():
  device = 'cuda' if torch.cuda.is_available() else 'cpu'
  print(f"Using device: {device}")

  # Face detector
  mtcnn = MTCNN(image_size=224, device=device, keep_all=False)

  # Deepfake detector — EfficientNet-B4
  # Using timm pretrained as base; in FYP this gets
  # replaced with model fine-tuned on FaceForensics++
  model = timm.create_model('efficientnet_b4', pretrained=True, num_classes=1)
  
  # === NEW: Load custom trained weights if they exist ===
  model_path = "truthlens_model.pth"
  if os.path.exists(model_path):
      print(f"✅ Found custom trained weights ({model_path}). Loading them...")
      model.load_state_dict(torch.load(model_path, map_location=device))
  else:
      print("⚠️ No custom weights found. Using baseline ImageNet weights.")

  model.eval()
  model = model.to(device)

  transform = transforms.Compose([
    transforms.Resize(FACE_SIZE),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
  ])
  return mtcnn, model, transform, device

# ── STEP 2: Extract frames ───────────────────────
def extract_frames(video_path):
  cap = cv2.VideoCapture(video_path)
  fps = cap.get(cv2.CAP_PROP_FPS)
  frames, meta = [], []
  idx = 0
  while cap.isOpened():
    ret, frame = cap.read()
    if not ret: break
    if idx % SAMPLE_EVERY_N_FRAMES == 0:
      rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
      frames.append(Image.fromarray(rgb))
      meta.append({"frame_idx": idx, "timestamp_sec": round(idx/fps, 2)})
    idx += 1
  cap.release()
  print(f"Extracted {len(frames)} frames from {video_path}")
  return frames, meta

# ── STEP 3: Score each frame ─────────────────────
# THIS IS THE CORE ALGORITHM SIR WANTS TO SEE
def score_frames(frames, meta, mtcnn, model, transform, device):
  results = []
  for i, (frame, m) in enumerate(zip(frames, meta)):
    # Detect face
    face_tensor = mtcnn(frame)
    if face_tensor is None:
      results.append({**m, "fake_score": None, "status": "no_face"})
      continue

    # Convert to PIL for transform
    face_pil = transforms.ToPILImage()(face_tensor.clamp(0,1))

    # Run through detector — get fake probability
    with torch.no_grad():
      inp = transform(face_pil).unsqueeze(0).to(device)
      logit = model(inp)
      prob = torch.sigmoid(logit).item()
      
      # The training script used ImageFolder which alphabetizes folders:
      # fake=0, real=1. So we invert the probability so fake approaches 1.0
      if os.path.exists("truthlens_model.pth"):
          prob = 1.0 - prob

    status = "FAKE" if prob > FAKE_THRESHOLD else "REAL"
    results.append({**m, "fake_score": round(prob, 4), "status": status})
    print(f"Frame {m['frame_idx']:4d} | {m['timestamp_sec']:6.2f}s | score: {prob:.4f} | {status}")

  return results

# ── STEP 4: Find suspicious segments ─────────────
def find_fake_segments(results, min_consecutive=3):
  """
  Core logic: find continuous runs of FAKE frames.
  This is the temporal localization algorithm.
  """
  segments, run = [], []
  for r in results:
    if r["status"] == "FAKE":
      run.append(r)
    else:
      if len(run) >= min_consecutive:
        segments.append({
          "start_sec": run[0]["timestamp_sec"],
          "end_sec": run[-1]["timestamp_sec"],
          "avg_score": round(np.mean([x["fake_score"] for x in run]), 4),
          "frame_count": len(run)
        })
      run = []
  if len(run) >= min_consecutive: # catch trailing segment
    segments.append({"start_sec": run[0]["timestamp_sec"], "end_sec": run[-1]["timestamp_sec"],
      "avg_score": round(np.mean([x["fake_score"] for x in run]),4), "frame_count": len(run)})
  return segments

# ── STEP 5: Visualize + save output ──────────────
def visualize_and_report(results, segments, video_path):
  scored = [r for r in results if r["fake_score"] is not None]
  times = [r["timestamp_sec"] for r in scored]
  scores = [r["fake_score"] for r in scored]

  fig, ax = plt.subplots(figsize=(14, 4))
  ax.fill_between(times, scores, alpha=0.35, color='#ef4444')
  ax.plot(times, scores, color='#ef4444', linewidth=1.2)
  ax.axhline(FAKE_THRESHOLD, color='#1a56db', linestyle='--', linewidth=1.5, label=f'Threshold ({FAKE_THRESHOLD})')
  for seg in segments:
    ax.axvspan(seg['start_sec'], seg['end_sec'], alpha=0.15, color='red')
  ax.set_xlabel("Time (seconds)", fontsize=11)
  ax.set_ylabel("Deepfake Probability", fontsize=11)
  ax.set_title(f"TruthLens Prototype — Frame-Level Manipulation Detection\n{os.path.basename(video_path)}", fontsize=12, fontweight='bold')
  ax.set_ylim(0, 1); ax.legend(); plt.tight_layout()
  os.makedirs("results", exist_ok=True)
  plt.savefig("results/output_chart.png", dpi=150); plt.show()

  # Console report
  print("\n" + "="*50)
  print("TRUTHLENS PROTOTYPE — RESULTS")
  print("="*50)
  if not segments:
    print("✅ No manipulation detected.")
  else:
    print(f"⚠️ {len(segments)} manipulated segment(s) detected:")
    for i, seg in enumerate(segments, 1):
      print(f" Segment {i}: {seg['start_sec']}s → {seg['end_sec']}s | avg score: {seg['avg_score']}")
  json.dump({"segments": segments, "all_frames": results}, open("results/report.json","w"), indent=2)
  print("\nReport saved: results/report.json")
  print("Chart saved: results/output_chart.png")

# ── MAIN ─────────────────────────────────────────
if __name__ == "__main__":
  import sys
  video = sys.argv[1] if len(sys.argv) > 1 else "test_video.mp4"
  print(f"\n🔍 TruthLens Prototype — Analyzing: {video}\n")
  mtcnn, model, transform, device = load_models()
  frames, meta = extract_frames(video)
  results = score_frames(frames, meta, mtcnn, model, transform, device)
  segments = find_fake_segments(results)
  visualize_and_report(results, segments, video)
