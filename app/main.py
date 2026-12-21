from __future__ import annotations

import os

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.rock import rock_router

app = FastAPI(
    title="Concrete Crack Detection API",
    description="Phân loại ảnh bê tông: crack / not crack bằng LeNet.",
    version="1.1.0",
)

# CORS cần thiết khi frontend chạy khác origin. Không dùng '*' kèm credentials.
origins = [x.strip() for x in os.getenv(
    "CORS_ORIGINS", "http://localhost:8501,http://127.0.0.1:8501"
).split(",") if x.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

app.include_router(rock_router, prefix="/api/rock", tags=["rock"])


@app.get("/health", summary="Kiểm tra máy chủ API")
async def health():
    return {"status": "ok", "service": "concrete-crack-api"}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host="127.0.0.1", port=8000, reload=False)
