import os
import cv2
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from PIL import Image
from facenet_pytorch import MTCNN
import timm
import random
import glob

# ── CONFIG ──────────────────────────────────────
DATA_DIR = "training_data"
PROCESSED_DIR = "processed_faces"
BATCH_SIZE = 16
EPOCHS = 3
FACE_SIZE = (224, 224)
MODEL_SAVE_PATH = "truthlens_model.pth"

device = 'cuda' if torch.cuda.is_available() else 'cpu'

def extract_and_split_faces():
    """Extracts faces from MP4s and splits them into 70% train and 30% val folders."""
    print("Step 1: Extracting faces from videos...")
    mtcnn = MTCNN(image_size=224, device=device, keep_all=False)
    
    # Setup directories
    for split in ['train', 'val']:
        for cls in ['real', 'fake']:
            os.makedirs(os.path.join(PROCESSED_DIR, split, cls), exist_ok=True)
            
    for cls in ['real', 'fake']:
        video_paths = glob.glob(os.path.join(DATA_DIR, cls, "*.mp4"))
        if not video_paths:
            print(f"⚠️ No videos found in {DATA_DIR}/{cls}/")
            continue
            
        print(f"Found {len(video_paths)} {cls} videos. Processing...")
        
        # 70-30 split at the video level prevents data leakage
        random.shuffle(video_paths)
        split_idx = int(len(video_paths) * 0.7)
        # If there's very few videos, ensure at least 1 goes to val if possible
        if len(video_paths) > 1 and split_idx == len(video_paths):
             split_idx -= 1
        elif len(video_paths) == 1:
             split_idx = 0 # put it in val and train? No, if 1 video, just put it in train, val will be empty but PyTorch handles it.
             
        train_vids = video_paths[:split_idx] if split_idx > 0 else video_paths
        val_vids = video_paths[split_idx:] if split_idx > 0 else video_paths # Overlap if only 1 video
        
        for split_name, vids in [('train', train_vids), ('val', val_vids)]:
            for vid_path in vids:
                cap = cv2.VideoCapture(vid_path)
                frame_count = 0
                while cap.isOpened():
                    ret, frame = cap.read()
                    if not ret: break
                    
                    # Extract 1 frame per second to avoid saving too many identical faces
                    if frame_count % int(cap.get(cv2.CAP_PROP_FPS) or 30) == 0:
                        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        img = Image.fromarray(rgb)
                        
                        # Detect and save face
                        face_tensor = mtcnn(img)
                        if face_tensor is not None:
                            save_path = os.path.join(PROCESSED_DIR, split_name, cls, f"{os.path.basename(vid_path)}_{frame_count}.jpg")
                            face_pil = transforms.ToPILImage()(face_tensor.clamp(0,1))
                            face_pil.save(save_path)
                    frame_count += 1
                cap.release()
    print("✅ Face extraction complete.")

def train_model():
    print("\nStep 2: Training the model...")
    
    # Transforms
    transform = transforms.Compose([
        transforms.Resize(FACE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])
    
    # Datasets
    try:
        train_ds = datasets.ImageFolder(os.path.join(PROCESSED_DIR, 'train'), transform=transform)
        val_ds = datasets.ImageFolder(os.path.join(PROCESSED_DIR, 'val'), transform=transform)
    except FileNotFoundError:
        print("❌ Error: No processed faces found. Make sure you put MP4s in training_data/real and training_data/fake!")
        return
        
    if len(train_ds) == 0:
        print("❌ Error: No faces were extracted for training.")
        return

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

    # Load EfficientNet and modify for binary classification
    model = timm.create_model('efficientnet_b4', pretrained=True, num_classes=1)
    
    # Freeze the base model, only train the final classifier to make it super fast
    for param in model.parameters():
        param.requires_grad = False
    for param in model.get_classifier().parameters():
        param.requires_grad = True

    model = model.to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.get_classifier().parameters(), lr=0.001)

    # Training Loop
    for epoch in range(EPOCHS):
        model.train()
        total_loss, correct, total = 0, 0, 0
        
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.float().to(device)
            optimizer.zero_grad()
            outputs = model(inputs).squeeze()
            if outputs.dim() == 0: outputs = outputs.unsqueeze(0)
            
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            preds = torch.sigmoid(outputs) > 0.5
            correct += (preds == labels).sum().item()
            total += labels.size(0)
            
        train_acc = correct / total if total > 0 else 0
        
        # Validation
        model.eval()
        val_correct, val_total = 0, 0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.float().to(device)
                outputs = model(inputs).squeeze()
                if outputs.dim() == 0: outputs = outputs.unsqueeze(0)
                preds = torch.sigmoid(outputs) > 0.5
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)
        
        val_acc = val_correct / val_total if val_total > 0 else 0
        print(f"Epoch {epoch+1}/{EPOCHS} | Train Loss: {total_loss/len(train_loader):.4f} | Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f}")

    # Save the model
    torch.save(model.state_dict(), MODEL_SAVE_PATH)
    print(f"\n✅ Training complete! Model saved to {MODEL_SAVE_PATH}")
    print("TruthLens will now automatically use this trained model.")

if __name__ == "__main__":
    print("=== TruthLens Mini-Trainer ===")
    os.makedirs(os.path.join(DATA_DIR, "real"), exist_ok=True)
    os.makedirs(os.path.join(DATA_DIR, "fake"), exist_ok=True)
    
    # Check if videos exist
    real_vids = glob.glob(os.path.join(DATA_DIR, "real", "*.mp4"))
    fake_vids = glob.glob(os.path.join(DATA_DIR, "fake", "*.mp4"))
    
    if len(real_vids) == 0 or len(fake_vids) == 0:
        print(f"\n⚠️ PLEASE SETUP YOUR DATA:")
        print(f"1. Put your REAL videos in: {os.path.join(DATA_DIR, 'real')}")
        print(f"2. Put your FAKE videos in: {os.path.join(DATA_DIR, 'fake')}")
        print("Then run this script again.")
    else:
        extract_and_split_faces()
        train_model()
