"""
FastAPI Server for Audio Customer Support Agent

This module provides REST API endpoints for testing the audio support pipeline.
Students can use this server to test their implementations via HTTP requests.
"""

from fastapi import FastAPI, UploadFile, File, HTTPException, BackgroundTasks
from fastapi.responses import Response, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Dict, Any, Optional, List
import asyncio
import logging
import os
from dotenv import load_dotenv

load_dotenv()

from src.pipeline import AudioSupportPipeline, create_pipeline, PipelineConfig


class TextRequest(BaseModel):
    """Request model for text-based queries."""
    text: str
    parameters: Optional[Dict[str, Any]] = {}


class HealthResponse(BaseModel):
    """Response model for health check."""
    status: str
    components: Dict[str, bool]
    message: str


class TextResponse(BaseModel):
    """Response model for text queries."""
    response_text: str
    audio_available: bool
    processing_time_ms: int
    intent: Optional[str] = None
    sources: Optional[List[Dict[str, str]]] = []


app = FastAPI(
    title="Audio Customer Support Agent API",
    description="REST API for testing the STT -> LLM -> TTS pipeline",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Add CORS middleware for frontend integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global pipeline instance
pipeline: Optional[AudioSupportPipeline] = None

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@app.on_event("startup")
async def startup_event():
    """
    Initialize the pipeline on server startup.
    """
    global pipeline

    try:
        logger.info("Starting Audio Support Agent API server...")

        # ✅ Use free local models for testing
        stt_config = {"model": "base", "framework": "whisper"}  # OpenAI Whisper small model
        llm_config = {"model": "google/flan-t5-base", "provider": "huggingface", "temperature": 0.3}
        tts_config = {"model": "tts_models/en/ljspeech/tacotron2-DDC", "framework": "coqui"}

        # Create and initialize pipeline
        pipeline = await create_pipeline(stt_config, llm_config, tts_config)
        logger.info("[SUCCESS] Audio Support Pipeline initialized successfully")

    except Exception as e:
        logger.error(f"[ERROR] Failed to initialize pipeline: {str(e)}")
        pipeline = None


@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup pipeline resources on server shutdown."""
    global pipeline

    if pipeline:
        logger.info("Shutting down pipeline...")
        await pipeline.cleanup()
        pipeline = None


@app.get("/", response_model=Dict[str, str])
async def root():
    """Root endpoint with API information."""
    return {
        "message": "Audio Customer Support Agent API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health"
    }


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """
    Health check endpoint.
    """
    global pipeline

    if not pipeline:
        return HealthResponse(
            status="unhealthy",
            components={
                "pipeline_initialized": False,
                "stt_ready": False,
                "llm_ready": False,
                "tts_ready": False
            },
            message="Pipeline not initialized"
        )

    try:
        components = await pipeline.health_check()
        all_healthy = all(components.values())
        return HealthResponse(
            status="healthy" if all_healthy else "unhealthy",
            components=components,
            message="All components ready" if all_healthy else "Some components not ready"
        )
    except Exception as e:
        logger.error(f"Health check failed: {str(e)}")
        return HealthResponse(status="error", components={}, message=str(e))


@app.post("/chat/text", response_model=TextResponse)
async def chat_text(request: TextRequest):
    """
    Process text query through the LLM agent.
    """
    global pipeline
    if not pipeline:
        raise HTTPException(status_code=503, detail="Pipeline not initialized")

    try:
        import time
        start = time.time()

        # ✅ Process text query
        response_text, response_audio = await pipeline.process_text(request.text, **request.parameters)

        duration = int((time.time() - start) * 1000)
        intent = getattr(pipeline.llm_agent, "last_intent", "unknown") if pipeline.llm_agent else "unknown"
        sources = getattr(pipeline.llm_agent, "last_sources", []) if pipeline.llm_agent else []
        return TextResponse(
            response_text=response_text,
            audio_available=response_audio is not None,
            processing_time_ms=duration,
            intent=intent,
            sources=sources
        )
    except Exception as e:
        logger.error(f"Text processing failed: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/chat/audio")
async def chat_audio(audio: UploadFile = File(...)):
    """
    Process audio query through the complete STT -> LLM -> TTS pipeline.
    """
    global pipeline
    if not pipeline:
        raise HTTPException(status_code=503, detail="Pipeline not initialized")

    try:
        audio_bytes = await audio.read()
        if not audio_bytes:
            raise HTTPException(status_code=400, detail="Empty audio file")

        # ✅ Run full pipeline
        response_audio = await pipeline.process_audio(audio_bytes)

        return Response(
            content=response_audio,
            media_type="audio/mpeg",
            headers={"Content-Disposition": "attachment; filename=response.mp3"}
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Audio processing failed: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/chat/audio/{text}")
async def text_to_audio(text: str):
    """
    Convert text to audio using TTS.
    """
    global pipeline
    if not pipeline:
        raise HTTPException(status_code=503, detail="Pipeline not initialized")

    try:
        if not pipeline.tts:
            raise HTTPException(status_code=503, detail="TTS not available")

        # ✅ Convert text to speech
        audio_bytes = await pipeline.tts.synthesize(text)

        return Response(
            content=audio_bytes,
            media_type="audio/mpeg",
            headers={"Content-Disposition": "attachment; filename=tts_output.mp3"}
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"TTS failed: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/debug/stt")
async def debug_stt(audio: UploadFile = File(...)):
    """
    Debug endpoint for testing STT component independently.
    """
    global pipeline
    if not pipeline:
        raise HTTPException(status_code=503, detail="Pipeline not initialized")

    try:
        audio_bytes = await audio.read()
        if not pipeline.stt:
            raise HTTPException(status_code=503, detail="STT not available")

        # ✅ Run STT only
        transcription = await pipeline.stt.transcribe(audio_bytes)
        return {"transcription": transcription}
    except Exception as e:
        logger.error(f"STT debug failed: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "src.api.server:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
