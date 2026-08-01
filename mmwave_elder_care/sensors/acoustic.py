"""
mmwave_elder_care/sensors/acoustic.py — Acoustic Sensor Driver
═══════════════════════════════════════════════════════════════

PURPOSE
-------
Captures audio from a USB microphone via ALSA, computes RMS energy,
zero-crossing rate, and spectral centroid. These features feed into
abnormal silence detection and acoustic anomaly classification.

No audio is ever recorded to disk — only statistical features are
computed in real-time and discarded immediately. This is privacy-first
by design.

PHYSICAL SETUP
--------------
  - USB microphone (e.g. Blue Snowball, generic USB mic) plugged into Pi
  - ALSA device index: -1 = default, or specify via `arecord -l`
  - Mount mic on ceiling 1.5–2m high, away from air vents and ticking clocks

DEPENDENCIES
------------
  - sounddevice (PortAudio wrapper)
  - numpy (signal processing)

TEACHING NOTES
--------------
  - We compute features in memory and NEVER save raw audio.
  - sounddevice is blocking; we wrap in asyncio.to_thread.
  - The spectral centroid indicates whether sound is low-frequency
    (footsteps) or high-frequency (breaking glass, smoke alarm).
  - Zero-crossing rate helps distinguish voiced (speech) from unvoiced
    (ambient) sounds — useful for "someone is talking vs. silence".
═══════════════════════════════════════════════════════════════
"""

import asyncio
import math
from dataclasses import asdict
from datetime import datetime, timezone
from typing import Any, Optional

from mmwave_elder_care.sensors.base import (
    BaseSensor,
    SensorError,
    SensorMetadata,
    SensorReading,
    SensorStatus,
)


class AcousticSensor(BaseSensor):
    """
    USB microphone acoustic feature extractor.

    Usage:
        mic = AcousticSensor(device_index=-1, sample_rate=16000)
        await mic.initialize()
        reading = await mic.read()
        print(reading.payload["rms_db"])
        await mic.close()
    """

    def __init__(
        self,
        device_index: int = -1,
        sample_rate: int = 16000,
        chunk_duration_ms: int = 500,
        location: str = "living_room",
        name: str = "acoustic_primary",
    ) -> None:
        self.device_index = device_index
        self.sample_rate = sample_rate
        self.chunk_duration_ms = chunk_duration_ms
        self._sd: Optional[Any] = None
        self._np: Optional[Any] = None
        self._prev_magnitude: Optional[Any] = None  # Improvement 24: spectral flux

        # Calculate chunk size from duration
        self.chunk_samples = int(sample_rate * chunk_duration_ms / 1000.0)

        metadata = SensorMetadata(
            sensor_type="acoustic",
            name=name,
            location=location,
            description="USB microphone acoustic feature extractor",
            hardware_id=f"alsa_dev_{device_index}",
            sampling_rate_hz=float(sample_rate) / (chunk_duration_ms / 1000.0),
            data_schema={
                "rms_db": "float",
                "peak_db": "float",
                "zcr": "float",
                "spectral_centroid_hz": "float",
                "spectral_rolloff_hz": "float",
                "dominant_freq_hz": "float",
                "is_silent": "bool",
                # Improvement 24-26: new acoustic features
                "spectral_flux": "float",
                "low_band_energy": "float",
                "mid_band_energy": "float",
                "high_band_energy": "float",
                "low_mid_ratio": "float",
                "crest_factor": "float",
            },
        )
        super().__init__(metadata)

    async def initialize(self) -> None:
        """Import libraries and verify device availability."""
        try:
            import sounddevice as sd
            import numpy as np
        except ImportError as exc:
            raise SensorError(
                f"Missing dependency: {exc}. Run: pip install sounddevice numpy"
            )

        self._sd = sd
        self._np = np

        # Verify device exists
        def _check():
            devices = sd.query_devices()
            if self.device_index >= 0 and self.device_index >= len(devices):
                raise SensorError(
                    f"Audio device index {self.device_index} not found. "
                    f"Available: {len(devices)} devices."
                )
            return True

        try:
            await asyncio.to_thread(_check)
        except SensorError:
            raise
        except Exception as exc:
            raise SensorError(f"Audio device check failed: {exc}")

        self._status = SensorStatus.HEALTHY
        self._initialized = True

    async def read(self) -> SensorReading:
        """Capture audio chunk and compute features."""
        if not self._initialized or self._sd is None or self._np is None:
            raise SensorError("AcousticSensor not initialized")

        try:
            audio = await self._capture_chunk()
            payload = self._extract_features(audio)
        except Exception as exc:
            self._status = SensorStatus.DEGRADED
            raise SensorError(f"Acoustic read failed: {exc}")

        reading = SensorReading(
            sensor_type="acoustic",
            sensor_name=self.metadata.name,
            confidence=1.0,
            payload=payload,
        )
        self._last_reading = reading
        self._prev_magnitude = reading.payload.get("_magnitude", None)
        return reading

    async def health_check(self) -> SensorStatus:
        """Quick capture to verify microphone is responsive."""
        if not self._initialized:
            return SensorStatus.FAILED
        try:
            await self._capture_chunk()
            self._status = SensorStatus.HEALTHY
        except Exception:
            self._status = SensorStatus.DEGRADED
        return self._status

    async def close(self) -> None:
        """Release audio resources."""
        self._initialized = False
        self._status = SensorStatus.UNKNOWN
        self._sd = None
        self._np = None

    # ── Internal: Audio Capture ───────────────────────────────────────────
    async def _capture_chunk(self) -> Any:
        """Capture one chunk of audio from the microphone."""
        sd = self._sd
        np = self._np
        assert sd is not None and np is not None

        def _record():
            recording = sd.rec(
                frames=self.chunk_samples,
                samplerate=self.sample_rate,
                channels=1,
                dtype=np.float32,
                device=self.device_index,
                blocking=True,
            )
            return recording.flatten()

        audio = await asyncio.to_thread(_record)
        return audio

    # ── Internal: Feature Extraction ───────────────────────────────────────
    def _extract_features(self, audio: Any) -> dict[str, Any]:
        """
        Compute acoustic features from raw audio (numpy array).

        IMPROVEMENTS 24-26:
          24. Spectral flux — frame-to-frame spectral change; detects
              sudden sound events (glass breaking, falling objects, thuds)
          25. Band energy ratios — split spectrum into low (0-250 Hz),
              mid (250-2000 Hz), high (2k-8 kHz) bands; classify sound type
          26. Crest factor — peak/RMS ratio; distinguishes transient sounds
              (claps, thuds) from sustained sounds (speech, music)
        """
        np = self._np
        assert np is not None

        # Ensure float64 for precision in feature computation
        samples = np.asarray(audio, dtype=np.float64)
        n = len(samples)
        if n == 0:
            return {
                "rms_db": -120.0,
                "peak_db": -120.0,
                "zcr": 0.0,
                "spectral_centroid_hz": 0.0,
                "spectral_rolloff_hz": 0.0,
                "dominant_freq_hz": 0.0,
                "is_silent": True,
                "spectral_flux": 0.0,
                "low_band_energy": 0.0,
                "mid_band_energy": 0.0,
                "high_band_energy": 0.0,
                "low_mid_ratio": 0.0,
                "crest_factor": 0.0,
            }

        # RMS energy in dB (relative to full-scale)
        rms = np.sqrt(np.mean(samples ** 2))
        rms_db = 20.0 * math.log10(rms + 1e-12)

        # Peak amplitude in dB
        peak = np.max(np.abs(samples))
        peak_db = 20.0 * math.log10(peak + 1e-12)

        # ── Improvement 26: Crest factor (peak/RMS ratio) ──────────────────
        # High crest factor (>4) = transient sound (thud, clap, glass break)
        # Low crest factor (~1.4) = sustained sound (speech, music, noise)
        crest_factor = float(peak / (rms + 1e-12))

        # Zero-crossing rate (normalized by sample count)
        zcr = np.sum(np.abs(np.diff(np.sign(samples)))) / (2.0 * n)

        # Spectral features via FFT
        fft = np.fft.rfft(samples)
        magnitude = np.abs(fft)
        freqs = np.fft.rfftfreq(n, d=1.0 / self.sample_rate)

        # Spectral centroid (weighted average frequency)
        if np.sum(magnitude) > 0:
            spectral_centroid = np.sum(freqs * magnitude) / np.sum(magnitude)
        else:
            spectral_centroid = 0.0

        # Spectral rolloff (frequency below which 85% of energy resides)
        cumulative = np.cumsum(magnitude)
        threshold = 0.85 * cumulative[-1]
        rolloff_idx = np.searchsorted(cumulative, threshold)
        spectral_rolloff = float(freqs[rolloff_idx]) if rolloff_idx < len(freqs) else 0.0

        # Dominant frequency (highest magnitude peak)
        dominant_idx = np.argmax(magnitude[1:]) + 1  # skip DC
        dominant_freq = float(freqs[dominant_idx])

        # Silence detection: RMS below -60 dBFS (tunable)
        is_silent = rms_db < -60.0

        # ── Improvement 24: Spectral flux ──────────────────────────────────
        # Measures frame-to-frame change in magnitude spectrum.
        # High spectral flux = sudden new sound (thud, glass, gasp)
        # Low spectral flux = continuing same sound or silence
        #
        # Teaching: spectral flux = sum(|mag_current - mag_previous|) / N
        if self._prev_magnitude is not None and len(self._prev_magnitude) == len(magnitude):
            diff = np.maximum(0, magnitude - self._prev_magnitude)
            spectral_flux = float(np.sum(diff) / len(diff))
        else:
            spectral_flux = 0.0

        # Store for next frame
        self._prev_magnitude = magnitude.copy()

        # ── Improvement 25: Band energy ratios ────────────────────────────
        # Split spectrum into 3 perceptual bands:
        #   Low (0–250 Hz):   footsteps, thuds, heartbeats, door slams
        #   Mid (250–2000 Hz): human speech, TV dialogue, conversation
        #   High (2k–8 kHz):  breaking glass, smoke alarms, shrieks
        #
        # Teaching: band energy = sum(magnitude^2) within frequency range
        # Ratios help classify sound type without machine learning.
        low_mask = freqs < 250.0
        mid_mask = (freqs >= 250.0) & (freqs < 2000.0)
        high_mask = (freqs >= 2000.0) & (freqs < 8000.0)

        low_energy = float(np.sum(magnitude[low_mask] ** 2)) if np.any(low_mask) else 0.0
        mid_energy = float(np.sum(magnitude[mid_mask] ** 2)) if np.any(mid_mask) else 0.0
        high_energy = float(np.sum(magnitude[high_mask] ** 2)) if np.any(high_mask) else 0.0

        total_energy = low_energy + mid_energy + high_energy + 1e-12
        low_mid_ratio = low_energy / (mid_energy + 1e-12)

        return {
            "rms_db": float(rms_db),
            "peak_db": float(peak_db),
            "zcr": float(zcr),
            "spectral_centroid_hz": float(spectral_centroid),
            "spectral_rolloff_hz": float(spectral_rolloff),
            "dominant_freq_hz": float(dominant_freq),
            "is_silent": bool(is_silent),
            # Improvement 24: Spectral flux
            "spectral_flux": round(spectral_flux, 6),
            # Improvement 25: Band energy ratios
            "low_band_energy": round(low_energy / total_energy, 4),
            "mid_band_energy": round(mid_energy / total_energy, 4),
            "high_band_energy": round(high_energy / total_energy, 4),
            "low_mid_ratio": round(low_mid_ratio, 3),
            # Improvement 26: Crest factor
            "crest_factor": round(crest_factor, 2),
        }
