"""
Base Speech-to-Text (STT) Interface
"""

from abc import ABC, abstractmethod
from typing import Optional, Dict, Any
import io
import tempfile
import os


class BaseSTT(ABC):
    """
    Abstract base class for Speech-to-Text implementations.
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self.is_initialized = False
    
    @abstractmethod
    async def initialize(self) -> None:
        pass
    
    @abstractmethod
    async def transcribe(self, audio_bytes: bytes, **kwargs) -> str:
        pass
    
    @abstractmethod
    async def cleanup(self) -> None:
        pass
    
    def is_ready(self) -> bool:
        return self.is_initialized


class STTService(BaseSTT):
    """
    STT Service implementation using SpeechRecognition with Google Speech API.
    """
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(config)
        self.recognizer = None
    
    async def initialize(self) -> None:
        """
        Initialize SpeechRecognition service.
        """
        try:
            import speech_recognition as sr
            self.recognizer = sr.Recognizer()
            self.is_initialized = True
        except Exception as e:
            raise RuntimeError(f"STT initialization failed: {e}")
    
    async def transcribe(self, audio_bytes: bytes, **kwargs) -> str:
        """
        Transcribe audio bytes to text.
        """
        if not self.is_ready():
            raise RuntimeError("STT service not initialized")
        if not audio_bytes:
            raise ValueError("Audio data cannot be empty")

        import speech_recognition as sr
        
        temp_path = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_file:
                temp_file.write(audio_bytes)
                temp_path = temp_file.name

            with sr.AudioFile(temp_path) as source:
                audio_data = self.recognizer.record(source)

            text = self.recognizer.recognize_google(audio_data)
            return text.strip() if text else "[No speech detected]"
        except sr.UnknownValueError:
            return "[Speech could not be understood]"
        except Exception as e:
            return f"Transcription error: {e}"
        finally:
            if temp_path and os.path.exists(temp_path):
                try:
                    os.remove(temp_path)
                except Exception:
                    pass
    
    async def cleanup(self) -> None:
        """
        Cleanup STT resources.
        """
        self.recognizer = None
        self.is_initialized = False
