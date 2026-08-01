# mmWave Elder Care — 30 Sensor Detection Algorithm Improvements
# ═════════════════════════════════════════════════════════════

## Fall Detector (ai/fall_detector.py)

 1. Fix _has_standing_prior timestamp bug — uses datetime.now() instead of
    reading.timestamp, breaking when processing historical/replayed data

 2. Add slow-fall detection — elderly falls are often gradual slides (wall
    slide, chair slide), not just rapid drops; add a sustained descent
    pattern detector with lower velocity threshold over longer window

 3. Add "long lie" detection — person remains on floor >60s after initial
    fall detection; escalating severity the longer they stay down

 4. Add multi-target fall tracking — when 2+ people are present (LD2450),
    track each target independently so a caregiver falling near a patient
    is not lost

 5. Add acoustic-confirmed fall detection — fuse a sudden acoustic thud
    (high spectral flux + low frequency energy) with radar drop for
    boosted confidence

 6. Add recovery detection — detect when person stands back up after a
    fall; auto-resolve the alert and log the recovery event

 7. Add sliding window confidence decay — older evidence in the history
    window weighs exponentially less, preventing stale data from
    inflating confidence

 8. Fix fragile y_cm extraction — current float/int conversion logic is
    convoluted and error-prone; unify into a clean _extract_y_meters()
    helper

## Gait Analyzer (ai/gait_analyzer.py)

 9. Implement autocorrelation-based stride frequency — docstring claims
    autocorrelation but code uses simple step counting; add proper
    autocorrelation peak picking on the x-position signal

10. Add freezing-of-gait (FOG) detection — Parkinson's pattern: sudden
    speed drop with increased step frequency attempts; detect
    speed <0.2 m/s with high step-frequency attempts

11. Add rolling window continuity — current code clears history after each
    30s window; switch to overlapping rolling windows so metrics are
    continuous and gaps don't reset analysis

12. Add multi-day baseline trending — store baseline snapshots per day
    and compute week-over-week trend; flag gradual decline (speed
    dropping 5% per week for 3+ weeks)

13. Improve posture estimation — current code uses single height threshold;
    add stability (position variance) and height-to-speed ratio for
    stooped/cane-assisted/upright classification

14. Improve step detection with zero-crossing method — replace simple
    x_cm threshold with zero-crossing of the detrended x signal for
    accurate step counting regardless of walking path direction

## Silence Detector (ai/silence_detector.py)

15. Add weekday/weekend aware active hours — weekends may have different
    activity patterns; allow configurable per-day-of-week schedules

16. Add time-of-day adaptive baseline — morning kitchen sounds differ
    from evening TV; maintain per-hour baseline segments instead of
    a single EMA

17. Add sudden sound event detection — a gasp, groan, or thud followed
    by silence is medically significant; detect short burst events
    in the acoustic stream and flag them

18. Add sensor health cross-check — if mmWave reports no presence but
    acoustic shows typical activity, flag sensor malfunction rather
    than "empty room"

19. Add departure detection — transition from presence+activity to
    no-presence+silence during active hours = person left home;
    track last-seen timestamp and flag extended absence

## Anomaly Scorer (ai/anomaly_scorer.py)

20. Add temporal correlation between sensor events — events from
    different sensors within a configurable time window should
    correlate; fall at T=0 + silence at T=5s = stronger signal

21. Add context-aware weight adaptation — reduce fall weight during
    known exercise periods; increase silence weight during typically
    active hours

22. Add Bayesian probability fusion — replace weighted average with
    naive Bayes combination of independent sensor probabilities for
    more principled confidence scoring

23. Add "all clear" downgrade mechanism — when anomaly conditions
    normalize (person stands up, sound returns), emit a resolution
    event that downgrades the active alert tier

## Acoustic Sensor (sensors/acoustic.py)

24. Add spectral flux computation — measure frame-to-frame spectral
    change to detect sudden sound events (glass breaking, falling
    objects, thuds)

25. Add band energy ratios — split spectrum into low (0-250Hz),
    mid (250-2000Hz), high (2k-8kHz) bands; compute energy ratios
    for sound-type classification (footsteps vs speech vs alarm)

26. Add crest factor — peak/RMS ratio distinguishes transient sounds
    (claps, thuds) from sustained sounds (speech, music); useful
    for fall-impact sound detection

## Environmental Sensor (sensors/environmental.py)

27. Add rate-of-change detection — gradual CO buildup over hours is
    as dangerous as a sudden spike; track ppm slope and alert on
    sustained upward trend even below threshold

28. Add temperature/humidity compensation — MQ sensor resistance
    varies with ambient temperature and humidity; add compensation
    formula using optional DHT22/DHT11 readings

## Appliance Monitor (sensors/appliance.py)

29. Add progressive timeout warnings — fire alerts at 100% timeout
    only; add 50% and 75% early-warning notifications so family
    can call and remind before it becomes dangerous

30. Add temperature rate-of-change for fire pre-detection — detect
    rapid temperature rise (dT/dt > threshold) as a pre-ignition
    indicator, alerting before the absolute temperature threshold
    is reached