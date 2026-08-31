"""
Base Text-to-Speech (TTS) Interface
"""

from abc import ABC, abstractmethod
from typing import Optional, Dict, Any, List
import io
import os


class BaseTTS(ABC):
    """
    Abstract base class for Text-to-Speech implementations.
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self.is_initialized = False
    
    @abstractmethod
    async def initialize(self) -> None:
        pass
    
    @abstractmethod
    async def synthesize(self, text: str, **kwargs) -> bytes:
        pass
    
    @abstractmethod
    async def synthesize_stream(self, text: str, **kwargs) -> io.BytesIO:
        pass
    
    @abstractmethod
    async def cleanup(self) -> None:
        pass
    
    def is_ready(self) -> bool:
        return self.is_initialized


class TTSService(BaseTTS):
    """
    TTS implementation using Edge-TTS (free, fast, neural voice).
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(config)
        self.voice_id = "en-US-AvaNeural"
    
    async def initialize(self) -> None:
        """
        Initialize Edge-TTS service.
        """
        self.voice_id = self.config.get("voice_id", "en-US-AvaNeural")
        self.is_initialized = True
    
    async def synthesize(self, text: str, **kwargs) -> bytes:
        """
        Generate speech from text using Edge-TTS.
        """
        if not self.is_ready():
            raise RuntimeError("TTS service not initialized")
        if not text or not text.strip():
            raise ValueError("Text cannot be empty")
        
        try:
            import edge_tts
            voice = kwargs.get("voice") or self.voice_id
            communicate = edge_tts.Communicate(text.strip(), voice)
            audio_data = b""
            async for chunk in communicate.stream():
                if chunk["type"] == "audio":
                    audio_data += chunk["data"]
            return audio_data
        except Exception as e:
            raise RuntimeError(f"TTS synthesis failed: {e}")
    
    async def synthesize_stream(self, text: str, **kwargs) -> io.BytesIO:
        """
        Stream text-to-speech.
        """
        audio_data = await self.synthesize(text, **kwargs)
        buffer = io.BytesIO(audio_data)
        buffer.seek(0)
        return buffer
    
    async def cleanup(self) -> None:
        """
        Cleanup TTS resources.
        """
        self.is_initialized = False
    
    async def get_available_voices(self) -> List[Dict[str, Any]]:
        """
        Return list of available voices.
        """
        return [{"voice_id": "en-US-AvaNeural", "name": "Ava (Neural)", "language": "en-US"}]
