# Physical Installation Guide — mmWave Elder Care Hub

> For installation technicians and family members setting up the system in a Kenyan home.

---

## Overview

This guide covers the physical placement, mounting, and wiring of all sensors for the mmWave Elder Care system. No cameras are used — only mmWave radar, microphones, and environmental sensors.

**Estimated install time:** 2–3 hours for a 2-room setup.

---

## Tools Required

- Phillips screwdriver
- Drill with masonry bit (for concrete walls) or wood bit
- Spirit level
- Cable ties and adhesive cable clips
- Masking tape (for temporary positioning)
- Multimeter (for verifying 3.3V/5V power)
- Laptop or phone with WiFi (for dashboard verification)

---

## 1. mmWave Radar Placement

### Recommended Module
- **HLK-LD2410B** for basic presence/distance
- **HLK-LD2450** for 2D position tracking (recommended for fall detection)

### Mounting Specifications

| Parameter | Value |
|-----------|-------|
| Height | 2.0–2.5 meters above floor |
| Angle | Tilt 15–30° downward |
| Wall vs Ceiling | Wall-mount preferred (better vertical discrimination) |
| Coverage radius | ~6 meters |
| Overlap | Two sensors should overlap by 1–2 meters |
| Minimum from metal | 30 cm from large metal objects |

### Positioning by Room Type

**Living Room:**
- Mount on wall opposite sofa, 2.2m high, tilted 20° down
- Covers walking path from bedroom to kitchen
- If room > 6m wide, add second sensor on adjacent wall

**Bedroom:**
- Mount on wall near foot of bed, 2.0m high
- Covers bed exit path and walking to door
- Critical for fall detection (most falls occur near bed)

**Kitchen:**
- Mount on wall near entrance, 2.5m high
- Covers stove area and walking paths
- One sensor typically sufficient for standard Kenyan kitchen

### Wiring

```
Pi GPIO          LD2410B / LD2450
─────────────────────────────────
5V  (Pin 2)  →   VCC
GND (Pin 6)  →   GND
TX  (Pin 8)  →   RX (GPIO14 UART)
RX  (Pin 10) →   TX (GPIO15 UART)
```

**Alternative:** USB-to-TTL adapter (CH340G/CP2102):
- USB plug → Pi USB port
- TX/RX/GND → Sensor matching pins
- Appears as `/dev/ttyUSB0`

---

## 2. Acoustic Microphone Placement

### Recommended Hardware
- Generic USB microphone or Blue Snowball (no driver needed on Pi)
- USB extension cable if needed

### Mounting Specifications

| Parameter | Value |
|-----------|-------|
| Height | 1.5–2.0 meters |
| Position | Ceiling-mounted or high wall corner |
| Direction | Omnidirectional — no aiming needed |
| Coverage | One mic per ~40 m² |
| Distance from noise sources | > 1 meter from fans, AC, ticking clocks |

### Avoid These Locations
- Within 1m of refrigerator (compressor cycling noise)
- Directly above air conditioning vent
- Near open windows with street noise (unless that's normal baseline)
- Near ticking clocks or dripping taps

**Note for Kenyan homes:** Tin roofs amplify rain sound significantly. Calibrate during rainy season if possible, or expect higher baseline during rain.

---

## 3. Stove and Environmental Sensors

### Smoke / CO / Gas Sensor Placement

**MQ-2 (Smoke/LPG):**
- Ceiling mount, 30cm from center of cooking area
- Smoke rises — ceiling placement is essential
- Avoid directly above steam-emitting pots (causes false readings)

**MQ-7 (Carbon Monoxide):**
- Mount on wall 1.5m high (CO mixes with air, doesn't rise like smoke)
- Near potential CO sources: gas stove, charcoal jiko area, generator
- CRITICAL: In Kenya, charcoal jiko indoors is a documented cause of
  CO poisoning deaths. Place MQ-7 near any indoor cooking with charcoal.

**MQ-5 (Natural Gas/LPG):**
- Ceiling mount near gas cylinder/regulator
- LPG is heavier than air but leaks rise initially from pressurized release

### Oven Temperature Monitor

**MAX6675 K-type thermocouple:**
- Magnetic probe attaches to oven exterior (door or side panel)
- Probe cable rated for 200°C — do NOT place inside oven
- Alternative: Insert probe into oven vent hole if available
- MAX6675 module → Pi SPI: CLK=GPIO11, MISO=GPIO9, MOSI=GPIO10, CS=GPIO8

### Induction Stove Current Monitor

**SCT-013-020 current clamp:**
- Open clamp, place around ONE wire of stove power cable (not both — they cancel)
- If cable has earth wire, clamp around live or neutral only
- Clamp output → 3.5mm audio jack → breadboard voltage divider → ADC
- Sensitivity: 20A / 1V (SCT-013-020 model)

---

## 4. Raspberry Pi Hub Placement

| Parameter | Value |
|-----------|-------|
| Location | Central, high shelf, away from direct sun |
| Ventilation | Unobstructed — Pi 4 needs airflow |
| Power | Quality 3A USB-C adapter (stable voltage critical for sensors) |
| Network | Ethernet preferred; WiFi fallback |
| Backup | UPS recommended for 2–4 hours (power outages common in rural Kenya) |

### Recommended Pi Model
- **Raspberry Pi 4 (4GB):** Minimum for AI + sensors + API
- **Raspberry Pi 5 (4GB+):** Preferred for Ollama inference
- **Raspberry Pi 3B+:** Can work with reduced AI features

---

## 5. Wiring Diagram (Text)

```
                    ┌────────────────────────────────────────┐
                    │         Raspberry Pi 4/5               │
                    │                                        │
    ┌───────────────┤  GPIO14/15  ←────→  mmWave Radar      │
    │               │  USB        ←────→  USB Microphone   │
    │               │  SPI0       ←────→  MAX6675 (temp)    │
    │               │  I2C/SPI    ←────→  MCP3008 (ADC)    │
    │               │                                        │
    │   Ceiling     │  ADC CH0    ←────→  MQ-2 (smoke)       │
    │   mounted     │  ADC CH1    ←────→  MQ-7 (CO)          │
    │   sensors     │  ADC CH2    ←────→  MQ-5 (gas)         │
    │               │  ADC CH3    ←────→  SCT-013 (current)   │
    │               │                                        │
    │               │  Ethernet   ←────→  Router/Modem        │
    │               │  (or WiFi)                             │
    └───────────────┴────────────────────────────────────────┘
```

---

## 6. Calibration After Physical Install

After all sensors are mounted and wired:

```bash
# SSH into Pi or connect keyboard+monitor
python -m mmwave_elder_care.utils.calibrate
```

This will walk through:
1. Empty-room mmWave baseline
2. Acoustic noise floor
3. Clean-air environmental readings
4. Normal gait recording (ask resident to walk naturally)

**Do not skip calibration.** False positives are almost always caused by skipped or rushed calibration.

---

## Troubleshooting Common Issues

| Problem | Likely Cause | Solution |
|---------|-----------|----------|
| mmWave no data | Wrong serial port | Try `/dev/ttyUSB0`, `/dev/ttyUSB1`, `/dev/ttyAMA0` |
| False fall alerts | Sensor too low / wrong angle | Raise to 2.2m, tilt 20° down |
| Constant silence alerts | Mic near noise source | Relocate mic away from fans/AC |
| Smoke sensor always high | New sensor not burned in | Run heater 48 hours before use |
| CO sensor erratic | Humidity > 80% | Add desiccant near sensor, calibrate again |
| SCT-013 reads 0 | Clamped around both wires | Clamp around ONE wire only |

---

## Safety Checklist

- [ ] All sensors mounted securely (won't fall during vibration)
- [ ] No exposed 230V wiring near sensor cables
- [ ] Pi in ventilated enclosure (not in closed box)
- [ ] UPS or power backup connected and tested
- [ ] Dashboard accessible from family phone on same WiFi
- [ ] Test SMS sent to family contact and received
- [ ] Calibration completed for all sensors
- [ ] Resident briefed: "This box helps keep you safe, it has no cameras"
