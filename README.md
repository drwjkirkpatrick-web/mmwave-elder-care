# 🔥 mmWave Elder Care

> *A warm, watchful guardian for the people who raised us.*

**Privacy-first elder care monitoring hub for Raspberry Pi. mmWave radar + acoustic sensors detect falls, irregular gait, abnormal silence, and stove hazards — without a single camera lens ever being part of the story.**

**Repository:** [github.com/drwjkirkpatrick-web/mmwave-elder-care](https://github.com/drwjkirkpatrick-web/mmwave-elder-care)

---

## ✨ What This Is

Imagine a gentle presence in the room — invisible, silent, never judging — that notices when someone stumbles and doesn't get up. When the kitchen has been too quiet for too long. When the stove has been humming alone for an hour. This is **mmWave Elder Care**: a headless Raspberry Pi application that watches over elderly individuals in their homes using **privacy-preserving sensors** — not cameras, never cameras.

We use **mmWave radar** (it sees motion, posture, and presence through light clothing and even thin walls) and **acoustic microphones** (they hear the rhythm of daily life — footsteps, the clink of a teacup, the silence that tells a story) along with environmental sensors for smoke, carbon monoxide, gas, and stove temperature. When a genuine emergency or anomaly is detected:

1. Local AI classifies severity in real-time — **no cloud dependency required**
2. Alerts are dispatched to family members via SMS through Africa's Talking
3. All data stays local by default; only anonymized, consent-backed alerts leave the home

**No cameras. No cloud video. No facial recognition.** This system was designed with Kenya and similar contexts in mind, where camera misuse in elder care has been a documented and painful concern. We chose to build something different — something that respects dignity while still saving lives.

---

## 🙏 Dedication

**This open-source code was built for Bartholomew Owuor "Meo"** — the inventor of the mmWave + Acoustic AI fall detection idea, as well as the core algorithm components that make this system possible. Meo saw a future where technology could care for our elders without stripping them of their privacy, and this project is a continuation of that vision. May it bring safety, dignity, and peace of mind to families everywhere.

---

## 🌙 Why mmWave + Acoustic (Never Cameras)

The question we kept asking ourselves was: *How do we keep someone safe without making them feel watched?*

| Concern | Camera | mmWave + Acoustic |
|---------|--------|-------------------|
| Privacy | Visual identification possible — faces, bodies, intimate moments | No identifiable imagery ever generated |
| Misuse risk | Recorded video can be stolen, shared, exploited | Only numeric telemetry — nothing to steal |
| Night operation | Needs IR illuminators or visible light | Works beautifully in complete darkness |
| Through barriers | Blocked by walls, furniture, clothing | Radar penetrates clothing; sound fills the room |
| Kenya context | Documented misuse in elder care facilities | Sensor data only — no images to misuse |
| Bandwidth | Heavy video streaming burden | Tiny packets of numbers — gentle on any connection |
| Power | Constant encoding and WiFi transmission | Serial + local processing — sips electricity |

The answer was clear: let the radar feel the fall. Let the microphone hear the silence that shouldn't be. Let the family know — without ever needing to see.

---

## 🏠 Architecture

```
┌─────────────────────────────────────────────────────────────┐
│              Raspberry Pi Hub (ARM64) — The Quiet Heart     │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐    │
│  │ mmWave   │  │ USB Mic  │  │ Enviro   │  │ Appliance│    │
│  │ Radar    │  │ Audio    │  │ Sensors  │  │ Monitors │    │
│  │ (UART)   │  │ (ALSA)   │  │ (I2C/ADC)│  │ (GPIO)   │    │
│  └────┬─────┘  └────┬─────┘  └────┬─────┘  └────┬─────┘    │
│       │             │             │             │            │
│  ┌────┴─────────────┴─────────────┴─────────────┴────┐       │
│  │              Sensor Fusion + AI Engine               │       │
│  │  (Local Ollama / rule-based classifiers)          │       │
│  └────┬─────────────────────┬────────────────────────┘       │
│       │                     │                               │
│  ┌────┴────┐           ┌────┴────┐                        │
│  │ SQLite  │           │ Alert   │ ──→ Africa's Talking    │
│  │ (local) │           │ Manager │ ──→ Family SMS          │
│  └─────────┘           └─────────┘                         │
└─────────────────────────────────────────────────────────────┘
```

| Component | Technology | Purpose |
|-----------|-----------|---------|
| Sensors | LD2410B mmWave, USB mic, MQ-2/7/5, MAX6675 | Eyes and ears of the system — radar, sound, air, heat |
| AI | Local Ollama (gemma2:2b), rule-based fallback | The quiet mind that decides what matters |
| Database | SQLite (local, encrypted) | Events, alerts, contacts, audit trail — never leaves the Pi |
| SMS | Africa's Talking | The voice that reaches family when it matters most |
| API | FastAPI | Sensor ingestion, configuration, family dashboard |
| Dashboard | Jinja2 + vanilla JS | A gentle window for families — no video, only care |
| Deploy | systemd + Docker Compose | Wakes up with the Pi, watches through the night |

---

## 🚀 Quick Start

```bash
# Bring the guardian home
git clone https://github.com/drwjkirkpatrick-web/mmwave-elder-care.git
cd mmwave-elder-care

# Prepare the environment
pip install -e ".[dev]"
cp .env.example .env   # Fill in Africa's Talking credentials, family phone numbers

# Teach it the rhythm of this home
python -m mmwave_elder_care --calibrate  # First-run sensor calibration

# Let it begin its watch
python -m mmwave_elder_care --daemon     # Start monitoring
```

Verify the heart is beating: `curl http://localhost:9197/health`

---

## 🔧 Physical Installation

### 🎯 mmWave Radar Placement

The radar is the system's silent gaze — it doesn't see faces, but it feels presence.

- **Height:** Mount 2.0–2.5 meters high on a wall or ceiling corner
- **Angle:** Tilt 15–30 degrees downward toward the floor, like a soft spotlight of awareness
- **Coverage:** One sensor covers approximately 6 m × 6 m (36 m²). Overlapping two sensors eliminates blind spots behind furniture — we recommend this for living rooms and bedrooms
- **Wiring:** 4-wire UART (TX/RX/VCC/GND) to Pi GPIO or USB-to-TTL adapter
- **Avoid:** Direct sunlight on the sensor window (causes thermal drift); metal obstructions within 30 cm (creates reflection ghosts)
- **Tip:** In multi-room homes, place sensors at doorway-adjacent corners to catch transitions between rooms

### 🎙️ Acoustic Microphone Placement

The microphone listens for the music of daily life — footsteps, voices, the kettle's whistle, and the silence that arrives too early.

- **Height:** 1.5–2.0 meters, ceiling-mounted preferred for even coverage
- **Coverage:** Omni-directional pattern; one per approximately 40 m² room
- **Wiring:** USB cable to Pi (power + data) — no additional power supply needed
- **Avoid:** Placement near air vents, ticking clocks, refrigerators, or aquarium pumps (constant noise sources raise the floor and mask anomalies)
- **Tip:** Position between the sleeping area and bathroom path for optimal night-time gait monitoring

### 🍳 Stove Monitor Placement

The kitchen is where many stories unfold — and where some of the most dangerous ones begin.

- **Smoke / CO / Gas sensors:** Mounted on the ceiling, 30 cm offset from the center of the cooking area (hot gases rise and spread)
- **Temperature probe:** Magnetic thermocouple on oven exterior or inserted through probe port for internal monitoring
- **Induction power monitor:** Non-invasive current clamp (SCT-013) on stove power cable — detects when the stove is on but unattended
- **Relay cutoff:** Optional relay module can interrupt induction power after configurable timeout — a gentle but firm hand when someone forgets

See `docs/PHYSICAL_INSTALL.md` for complete wiring diagrams, room-layout templates, and a step-by-step installation checklist for installers in the field.

---

## 📁 Project Structure

```
mmwave-elder-care/
├── mmwave_elder_care/
│   ├── sensors/          # Radar, microphone, environmental, appliance drivers
│   ├── ai/               # Local inference: fall, gait, silence, anomaly scoring
│   ├── alerts/           # Escalation engine, SMS dispatcher, privacy guard
│   ├── hub/              # FastAPI app, family dashboard, configuration
│   ├── models/           # SQLite schema, ORM, audit tables
│   └── utils/            # Logging, health checks, calibration CLI
├── tests/
│   ├── unit/             # 19 module tests with fully mocked hardware
│   └── integration/      # 3 end-to-end sensor → alert flow tests
├── deploy/               # systemd service, Docker Compose
├── docs/                 # Physical install guide, privacy policy, calibration manual
└── scripts/              # Field calibration CLI, sensor test utilities
```

---

## 🛡️ Privacy Commitments

- **No camera modules** — this is a structural guarantee, not a preference
- **All sensor data stays local** on the Pi's SQLite database by default
- **Family contacts must explicitly consent** before any SMS is sent
- **Phone numbers are masked** in logs and audit trails
- **Automatic data retention** purges old events; audit hashes preserve integrity without preserving content
- **Anonymized alerts only** — "Fall detected in living room" contains no biometric data

---

## 📜 License

MIT — see [LICENSE](LICENSE)

---

*Built with warmth, respect, and the belief that the best technology is the kind you never have to think about — until you need it most.*

*For Meo. For every family who wants to keep their elders safe and their dignity intact.*
