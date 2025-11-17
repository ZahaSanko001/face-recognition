from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
import face_recognition
import numpy as np
from PIL import Image
import io

app = FastAPI(title="Face Embedding Service")

@app.post("/get_embeddings")
async def get_embeddings(file: UploadFile = File(...)):
    try:
        # Read image bytes
        image_bytes = await file.read()
        image = face_recognition.load_image_file(io.BytesIO(image_bytes))

        # Detect all faces
        face_locations = face_recognition.face_locations(image, model="hog")
        if len(face_locations) == 0:
            return JSONResponse({"faces": []})

        # Generate embeddings for all faces
        face_encodings = face_recognition.face_encodings(image, face_locations)

        # Build JSON response
        results = []
        for (top, right, bottom, left), encoding in zip(face_locations, face_encodings):
            results.append({
                "bbox": [left, top, right, bottom],
                "embedding": encoding.tolist()
            })
        print("Received file:", file.filename, "size:", len(image_bytes))
        return JSONResponse({"faces": results})

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/ping")
async def ping():
    return {"status": "ok"}
