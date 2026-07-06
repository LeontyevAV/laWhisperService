import asyncio
import json
import logging
import subprocess
from typing import Optional, Callable

import numpy as np
import whisperx
from resemblyzer import VoiceEncoder
from sklearn.cluster import AgglomerativeClustering

from config import settings

logger = logging.getLogger(__name__)


def _get_audio_duration(path: str) -> float:
    try:
        result = subprocess.run(
            ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_format", path],
            capture_output=True, text=True, timeout=10,
        )
        data = json.loads(result.stdout)
        return float(data["format"]["duration"])
    except Exception:
        return 0.0


class WhisperXService:
    def __init__(self):
        self.device = "cpu"
        self.compute_type = settings.WHISPER_COMPUTE_TYPE
        self.asr_options = {"beam_size": 5}

        logger.info("Loading WhisperX ASR model...")
        self.model = whisperx.load_model(
            settings.WHISPER_MODEL_SIZE,
            device=self.device,
            compute_type=self.compute_type,
            asr_options=self.asr_options,
            vad_method="silero",
            threads=8,
        )
        logger.info("WhisperX ASR model loaded")

        self._align_models: dict = {}
        self._voice_encoder: Optional[VoiceEncoder] = None

    def _get_align_model(self, language: str):
        if language not in self._align_models:
            logger.info("Loading alignment model for '%s'...", language)
            model, metadata = whisperx.load_align_model(
                language_code=language, device=self.device
            )
            self._align_models[language] = (model, metadata)
            logger.info("Alignment model for '%s' loaded", language)
        return self._align_models[language]

    def _get_voice_encoder(self) -> VoiceEncoder:
        if self._voice_encoder is None:
            logger.info("Loading resemblyzer VoiceEncoder...")
            self._voice_encoder = VoiceEncoder()
            logger.info("VoiceEncoder loaded")
        return self._voice_encoder

    def _diarize_resemblyzer(
        self,
        audio: np.ndarray,
        segments: list,
        progress_callback: Optional[Callable[[float], None]] = None,
    ) -> list:
        """Lightweight speaker diarization via resemblyzer embeddings + clustering."""
        if not segments:
            return segments

        encoder = self._get_voice_encoder()
        sr = 16000
        min_duration = 0.3 * sr

        embeddings = []
        valid_indices = []
        for i, seg in enumerate(segments):
            start = int(seg.get("start", 0) * sr)
            end = int(seg.get("end", 0) * sr)
            chunk = audio[start:end]
            if len(chunk) < min_duration:
                embeddings.append(None)
                continue
            emb = encoder.embed_utterance(chunk)
            embeddings.append(emb)
            valid_indices.append(i)
            if progress_callback and i % 10 == 0:
                progress_callback(i / len(segments))

        if not valid_indices:
            logger.warning("Diarization: all segments too short, skipping")
            return segments

        valid_embs = np.array([embeddings[i] for i in valid_indices])

        clust = AgglomerativeClustering(
            n_clusters=None,
            metric="cosine",
            linkage="average",
            distance_threshold=0.5,
        )
        labels = clust.fit_predict(valid_embs)

        for idx, label in zip(valid_indices, labels):
            segments[idx]["speaker"] = f"SPEAKER_{label:02d}"

        n_speakers = len(set(labels))
        speaker_counts = {}
        for seg in segments:
            sp = seg.get("speaker")
            if sp:
                speaker_counts[sp] = speaker_counts.get(sp, 0) + 1
        logger.info(
            "Diarization done: %d speakers, distribution: %s",
            n_speakers, speaker_counts,
        )

        if progress_callback:
            progress_callback(1.0)

        return segments

    async def transcribe(
        self,
        audio_path: str,
        language: str,
        beam_size: int,
        vad_filter: bool,
        diarize: bool = False,
        progress_callback: Optional[Callable[[float], None]] = None,
    ) -> dict:
        loop = asyncio.get_running_loop()

        def _thread_safe_cb(pct: float):
            if progress_callback is not None:
                loop.call_soon_threadsafe(progress_callback, pct)

        return await loop.run_in_executor(
            None,
            self._transcribe_sync,
            audio_path,
            language,
            beam_size,
            vad_filter,
            diarize,
            _thread_safe_cb,
        )

    def _transcribe_sync(
        self,
        audio_path: str,
        language: str,
        beam_size: int,
        vad_filter: bool,
        diarize: bool,
        progress_callback: Optional[Callable[[float], None]],
    ) -> dict:
        audio = whisperx.load_audio(audio_path)
        logger.info("Audio loaded, duration: %.1f sec", len(audio) / 16000)

        lang = language if language != "auto" else None
        logger.info("Starting transcription...")
        cb = lambda p: progress_callback(p * 0.7) if progress_callback else None
        result = self.model.transcribe(audio, batch_size=16, language=lang, progress_callback=cb)
        logger.info("Transcription done, %d segments", len(result.get("segments", [])))

        detected_lang = result.get("language", language)
        language_probability = result.get("language_probability", 1.0)

        align_model, align_metadata = self._get_align_model(detected_lang)
        logger.info("Starting alignment...")
        cb = lambda p: progress_callback(70 + p * 0.15) if progress_callback else None
        result = whisperx.align(
            result["segments"],
            align_model,
            align_metadata,
            audio,
            self.device,
            return_char_alignments=False,
            progress_callback=cb,
        )
        logger.info("Alignment done, %d segments", len(result.get("segments", [])))

        if diarize:
            logger.info("Starting diarization (resemblyzer)...")
            cb = lambda p: progress_callback(85 + p * 0.1) if progress_callback else None
            seg_list = result.get("segments", [])
            seg_list = self._diarize_resemblyzer(audio, seg_list, progress_callback=cb)
            result["segments"] = seg_list
            segs_with_speaker = sum(1 for s in seg_list if s.get("speaker"))
            logger.info(
                "Diarization: %d/%d segments have speaker",
                segs_with_speaker, len(seg_list),
            )

        segments = []
        text_parts = []
        for seg in result.get("segments", []):
            speaker = seg.get("speaker") if diarize else None
            segments.append(
                {
                    "start": seg.get("start", 0),
                    "end": seg.get("end", 0),
                    "text": seg.get("text", "").strip(),
                    "speaker": speaker,
                }
            )
            text_parts.append(seg.get("text", "").strip())

        return {
            "text": " ".join(text_parts),
            "language": detected_lang,
            "language_probability": language_probability,
            "duration": _get_audio_duration(audio_path),
            "segments_count": len(segments),
            "segments": segments,
        }


_service_instance: Optional[WhisperXService] = None


def get_whisperx_service() -> WhisperXService:
    global _service_instance
    if _service_instance is None:
        _service_instance = WhisperXService()
    return _service_instance
