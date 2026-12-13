import sounddevice as sd
import numpy as np

samplerate = 16000

print("Listening...")

while True:
    audio = sd.rec(
        1600,
        samplerate=samplerate,
        channels=1,
        dtype="int16"
    )
    sd.wait()

    volume = np.abs(audio).mean()
    print(volume)
