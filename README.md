# mmWave-elder-care

> Privacy-first elder care monitoring hub for Raspberry Pi. mmWave radar + acoustic sensors detect falls, irregular gait, abnormal silence, and stove hazards — without cameras.

**Repository:** [github.com/drwjkirkpatrick-web/mmwave-elder-care](https://github.com/drwjkirkpatrick-web/mmwave-elder-care)

---

## What It Does

A headless Raspberry Pi application that monitors elderly individuals in their homes using **privacy-preserving sensors** — mmWave radar (presence, motion, posture) and acoustic microphones (sound levels, spectral patterns) — plus environmental sensors for smoke, carbon monoxide, gas, and stove temperature.

When a genuine emergency or anomaly is detected:
1. Local AI classifies severity in real-time (no cloud dependency)
2. Alerts are dispatched to family members via SMS (Africa's Talking)
3. All data stays local by default; only anonymized alerts leave the home

**No cameras.** No cloud video. No facial recognition. Designed for Kenya and similar contexts where camera misuse is a documented concern.

---

## Why mmWave + Acoustic (No Cameras)

| Concern | Camera | mmWave + Acoustic |
|---------|--------|-------------------|
| Privacy | Visual identification possible | No identifiable imagery |
| Misuse risk | Recorded video can be stolen/exploited | No images to steal |
| Night operation | Needs IR/visible light | Works in complete darkness |
| Through barriers | Blocked by walls/clothing | Penetrates clothing, light walls |
| Kenya context | Documented misuse in elder care facilities | Sensor data only |
| Bandwidth | High (video streaming) | Low (numeric telemetry) |
| Power | High (encoding + WiFi) | Low (serial + local processing) |

---

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    Raspberry Pi Hub (ARM64)                  │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐   │
│  │ mmWave   │  │ USB Mic  │  │ Enviro   │  │ Appliance│   │
│  │ Radar    │  │ Audio    │  │ Sensors  │  │ Monitors │   │
│  │ (UART)   │  │ (ALSA)   │  │ (I2C/ADC)│  │ (GPIO/ADC)│   │
│  └────┬─────┘  └────┬─────┘  └────┬─────┘  └────┬─────┘   │
│       │             │             │             │           │
│  ┌────┴─────────────┴─────────────┴─────────────┴────┐      │
│  │              Sensor Fusion + AI Engine             │      │
│  │  (Local Ollama / rule-based classifiers)          │      │
│  └────┬─────────────────────┬────────────────────────┘      │
│       │                     │                                │
│  ┌────┴────┐           ┌────┴────┐                        │
│  │ SQLite  │           │ Alert   │ ──→ Africa's Talking    │
│  │ (local) │           │ Manager │ ──→ Family SMS          │
│  └─────────┘           └─────────┘                         │
└─────────────────────────────────────────────────────────────┘
```

| Component | Technology | Purpose |
|-----------|-----------|---------|
| Sensors | LD2410B mmWave, USB mic, MQ-2/7/5, MAX6675 | Data collection |
| AI | Local Ollama (gemma2:2b), rule-based fallback | Anomaly classification |
| Database | SQLite | Events, alerts, contacts, audit (local only) |
| SMS | Africa's Talking | Primary alert dispatch to family |
| API | FastAPI | Sensor ingestion, config, family dashboard |
| Dashboard | Jinja2 + vanilla JS | Family view (no video) |
| Deploy | systemd + Docker Compose | Auto-start on Pi boot |

---

## Quick Start

```bash
git clone https://github.com/drwjkirkpatrick-web/mmwave-elder-care.git
cd mmwave-elder-care
pip install -e ".[dev]"
cp .env.example .env   # fill in Africa's Talking credentials, phone numbers
python -m mmwave_elder_care --calibrate  # first-run sensor calibration
python -m mmwave_elder_care --daemon     # start monitoring
```

Verify: `curl http://localhost:9197/health`

---

## Physical Installation

### mmWave Radar Placement

- **Height:** Mount 2.0–2.5 meters high on a wall or ceiling corner
- **Angle:** Tilt 15–30 degrees downward toward the floor
- **Coverage:** One sensor covers ~6m x 6m (36 sq m). Overlapping two sensors eliminates blind spots behind furniture
- **Wiring:** 4-wire UART (TX/RX/VCC/GND) to Pi GPIO or USB-to-TTL adapter
- **Avoid:** Direct sunlight on sensor window, metal obstructions within 30cm

### Acoustic Microphone Placement

- **Height:** 1.5–2.0 meters, ceiling-mounted preferred
- **Coverage:** Omni-directional pattern; one per ~40 sq m room
- **Wiring:** USB cable to Pi (power + data)
- **Avoid:** Placement near air vents, ticking clocks, or refrigerators (constant noise sources)

### Stove Monitor Placement

- **Smoke/CO/Gas:** Mounted on ceiling 30cm from center of cooking area (rises with heat)
- **Temperature probe:** Magnetic thermocouple on oven exterior or inside via probe port
- **Induction power:** Non-invasive current clamp on stove power cable (SCT-013)

See `docs/PHYSICAL_INSTALL.md` for complete wiring diagrams and room-layout templates.

---

## Project Structure

```
mmwave-elder-care/
├── mmwave_elder_care/
│   ├── sensors/          # mmWave, acoustic, environmental, appliance drivers
│   ├── ai/               # Local inference engine, anomaly classifiers
│   ├── alerts/           # Alert manager, SMS dispatcher, escalation
│   ├── hub/              # FastAPI app, dashboard, config management
│   ├── models/           # SQLite schema, ORM models
│   └── utils/            # Logging, health checks, calibration
├── tests/
│   ├── unit/             # Module tests with mocked hardware
│   └── integration/      # End-to-end sensor → alert flow
├── deploy/               # systemd service, docker-compose.yml
├── docs/                 # Physical install, privacy policy, calibration
└── scripts/              # Calibration CLI, sensor test utilities
```

---

## License

MIT — see [LICENSE](LICENSE)
