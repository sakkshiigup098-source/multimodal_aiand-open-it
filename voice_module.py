import threading
import queue
import time

try:
    import speech_recognition as sr
    SR_AVAILABLE = True
except ImportError:
    SR_AVAILABLE = False


class VoiceDetector:
    def __init__(self):
        self.available = SR_AVAILABLE
        self.last_text = ""
        self.last_command = ""
        self.text_queue = queue.Queue()
        self.listening = False
        self.thread = None

        self.commands = {
            "hello": "Hello",
            "screenshot": "Screenshot",
            "stop": "Stop",
            "quit": "Quit",
        }

        if self.available:
            self.recognizer = sr.Recognizer()
            try:
                self.microphone = sr.Microphone()
            except Exception:
                self.available = False

    def start_listening(self):
        if not self.available:
            print("[Voice] Running without voice - OK!")
            return
        self.listening = True
        self.thread = threading.Thread(target=self._listen_loop, daemon=True)
        self.thread.start()

    def stop_listening(self):
        self.listening = False

    def _listen_loop(self):
        with self.microphone as source:
            self.recognizer.adjust_for_ambient_noise(source, duration=1)

        while self.listening:
            try:
                with self.microphone as source:
                    audio = self.recognizer.listen(source, timeout=3, phrase_time_limit=5)
                text = self.recognizer.recognize_google(audio)
                self.text_queue.put(text)
            except sr.UnknownValueError:
                print("(didn't understand audio)")
            except sr.RequestError:
                print(f"(request error: {e})")
            except sr.WaitTimeoutError:
                print("(timeout - no speech detected)")
            except Exception:
                time.sleep(1)

    def get_latest_text(self):
        try:
            while not self.text_queue.empty():
                self.last_text = self.text_queue.get_nowait()
        except queue.Empty:
            pass
        return self.last_text

    def detect_command(self, text):
        if not text:
            return None
        for keyword, command in self.commands.items():
            if keyword in text.lower():
                self.last_command = command
                return command
        return None

    def clear_text(self):
        self.last_text = ""
        self.last_command = ""


if __name__ == "__main__":
    vd = VoiceDetector()
    vd.start_listening()
    print("Say something... (listening for 10 seconds)")
    time.sleep(10)
    print("Heard:", vd.get_latest_text())
    vd.stop_listening()