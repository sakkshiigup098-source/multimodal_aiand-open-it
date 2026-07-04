import speech_recognition as sr

r = sr.Recognizer()
with sr.Microphone() as source:
    print("Adjusting for ambient noise...")
    r.adjust_for_ambient_noise(source, duration=1)
    print("Say something now!")
    audio = r.listen(source, timeout=5, phrase_time_limit=5)

with open("test_recording.wav", "wb") as f:
    f.write(audio.get_wav_data())

print("Saved to test_recording.wav")

try:
    text = r.recognize_google(audio)
    print("Recognized:", text)
except sr.UnknownValueError:
    print("Could not understand audio")
except sr.RequestError as e:
    print("API error:", e)