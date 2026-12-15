import numpy as np

def analyze_inputs(audio_path=None, transcript=None, hrv_array=None, fs=700):

    if hrv_array is not None:
        bpm = float(hrv_array[0])

        if bpm > 100:
            label = "high_stress"
        elif bpm > 80:
            label = "moderate_stress"
        else:
            label = "low_stress"

        return {
            "mode": "hrv",
            "label": label,
            "bpm": bpm,
            "confidence": 0.7
        }

    return {
        "mode": "none",
        "label": "no_data",
        "confidence": 0
    }
