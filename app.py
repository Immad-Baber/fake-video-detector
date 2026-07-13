from fastapi import FastAPI, UploadFile, File
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
import shutil
import os
import uuid
import truthlens_proto as tl

app = FastAPI()

# Mount static files
app.mount("/static", StaticFiles(directory="static"), name="static")

# Load models once at startup
print("Initializing TruthLens backend...")
mtcnn, model, transform, device = tl.load_models()

@app.get("/", response_class=HTMLResponse)
async def read_index():
    with open("static/index.html", "r", encoding="utf-8") as f:
        return f.read()

@app.post("/analyze")
async def analyze_video(file: UploadFile = File(...)):
    # Save the file temporarily
    temp_filename = f"temp_{uuid.uuid4().hex}_{file.filename}"
    with open(temp_filename, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    
    try:
        # Run pipeline
        frames, meta = tl.extract_frames(temp_filename)
        results = tl.score_frames(frames, meta, mtcnn, model, transform, device)
        segments = tl.find_fake_segments(results)
        
        # Cleanup
        os.remove(temp_filename)
        
        return {
            "status": "success",
            "filename": file.filename,
            "segments": segments,
            "frames": results
        }
    except Exception as e:
        if os.path.exists(temp_filename):
            os.remove(temp_filename)
        return {"status": "error", "message": str(e)}
