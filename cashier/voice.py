"""Short spoken status messages for follow mode, in Georgian (default) or English.

The robot's own TTS (AudioClient.TtsMaker) only speaks Chinese, so the phrases below are made once as WAV clips
with Kala's Gemini voice (tools/make_follow_clips.py [--lang ka|en] -> voice/clips_ka/ or voice/clips/<key>.wav). They play on the G1's own speaker
(AudioClient.PlayStream, 16 kHz mono; needs ChannelFactoryInitialize first), or on Kala's USB/JBL speaker with
paplay when that is plugged in (output="jbl"). Playing runs in a background thread: the control loop never waits.
Each message has its own cool-down, and there is a minimum gap between any two, so the robot does not chatter.
"""
import os
import queue
import wave
import subprocess
import threading
import time
from pathlib import Path

import numpy as np

VOICE_DIR = Path(__file__).resolve().parent.parent / "voice"
CLIP_DIRS = {"en": VOICE_DIR / "clips", "ka": VOICE_DIR / "clips_ka"}
SINK = os.environ.get("JBL_SINK", "alsa_output.usb-Generic_Baseus_USB_Audio_20210726905926-00.analog-stereo")

COOLDOWN = {   # s between two of the same message
    "ready": 5, "locked": 10, "refound": 8, "cant_see": 8, "lost": 15, "holding": 20, "slowing": 10,
    "blocked": 10, "not_walking": 5, "yielding": 12, "close": 25, "follow_on": 2, "follow_off": 2,
    "goal_go": 5, "goal_done": 5, "stopped": 3,
    "ok_stay": 1, "ok_follow": 1, "ok_come": 1, "ok_back": 1, "here": 3,
    "arm_on": 2, "arm_off": 2,
    "face_look": 2, "face_saved": 2, "face_fail": 2, "come_who": 3, "find_on": 2, "shake_ok": 2, "five_ok": 2, "wave_ok": 2, "intro_hi": 5, "intro_nice": 2, "top_off": 10,
}
TEXTS = {
    "en": {
        "ready":       "Ready.",
        "locked":      "I see you. I'm following you.",
        "refound":     "There you are. Following you.",
        "cant_see":    "I can't see you.",
        "lost":        "I lost you. Where are you?",
        "holding":     "I lost you. Please stand in front of me.",
        "slowing":     "Obstacle ahead. Slowing down.",
        "blocked":     "The way is blocked.",
        "not_walking": "Put me in walking mode first.",
        "yielding":    "Excuse me. Waiting.",
        "close":       "I'm right behind you.",
        "follow_on":   "Follow mode on.",
        "follow_off":  "Follow mode off. Stopping.",
        "goal_go":     "Going to the goal.",
        "goal_done":   "Goal reached.",
        "stopped":     "Stopping.",
        "ok_stay":     "Okay, I'll stay here.",
        "ok_follow":   "Okay, following you.",
        "ok_come":     "Coming.",
        "ok_back":     "Backing up.",
        "here":        "I'm here.",
        "arm_on":      "Okay, now I'm copying your arms.",
        "arm_off":     "I stopped copying your arms.",
        "face_look":   "Okay, look at me.",
        "face_saved":  "Got it, I will remember you.",
        "face_fail":   "I could not see your face. Please try again.",
        "come_who":    "I can't see who is calling me.",
        "find_on":     "Okay, I'm looking for you.",
        "shake_ok":    "With pleasure!",
        "five_ok":     "Come on, high five!",
        "wave_ok":     "Hi there!",
        "intro_hi":    "Hello! I'm Robi. What's your name?",
        "intro_nice":  "Nice to meet you! I'll remember you.",
        "top_off":     "My top camera went off.",
    },
    "ka": {
        "ready":       "მზად ვარ.",
        "locked":      "გხედავ. მოგყვები.",
        "refound":     "აი, სადა ხარ. მოგყვები.",
        "cant_see":    "ახლა ვერ გხედავ.",
        "lost":        "დაგკარგე. სად ხარ?",
        "holding":     "დაგკარგე. გთხოვ, ჩემს წინ დადექი.",
        "slowing":     "წინ დაბრკოლებაა. ვნელდები.",
        "blocked":     "გზა დაკეტილია.",
        "not_walking": "ჯერ სიარულის რეჟიმი ჩამირთე.",
        "yielding":    "უკაცრავად. ველოდები.",
        "close":       "შენს უკან ვარ.",
        "follow_on":   "მიყოლის რეჟიმი ჩართულია.",
        "follow_off":  "მიყოლის რეჟიმი გამორთულია. ვჩერდები.",
        "goal_go":     "მიზნისკენ მივდივარ.",
        "goal_done":   "მივედი.",
        "stopped":     "ვჩერდები.",
        "ok_stay":     "კარგი, აქ დავრჩები.",
        "ok_follow":   "კარგი, მოგყვები.",
        "ok_come":     "მოვდივარ.",
        "ok_back":     "უკან ვიხევ.",
        "here":        "აი, აქ ვარ.",
        "arm_on":      "კარგი, ახლა შენს ხელებს ვიმეორებ.",
        "arm_off":     "ხელების გამეორება დავასრულე.",
        "face_look":   "კარგი, შემომხედე.",
        "face_saved":  "კარგი, დაგიმახსოვრე.",
        "face_fail":   "სახე ვერ დავინახე. თავიდან სცადე.",
        "come_who":    "ვერ ვხედავ, ვინ მეძახის.",
        "find_on":     "კარგი, ახლავე გიპოვი.",
        "shake_ok":    "სიამოვნებით! აი, ჩემი ხელი.",
        "five_ok":     "აბა, ხუთი დამარტყი!",
        "wave_ok":     "აი, ასე!",
        "intro_hi":    "გამარჯობა! მე რობი ვარ. შენ რა გქვია?",
        "intro_nice":  "სასიამოვნოა! დაგიმახსოვრე.",
        "top_off":     "ზედა კამერა გაითიშა.",
    },
}
MESSAGES = {k: (TEXTS["en"][k], COOLDOWN[k]) for k in COOLDOWN}     # (English text, cool-down), kept for tools


class Voice:
    def __init__(self, enabled=True, min_gap=2.5, output="robot", volume=None, lang="ka", only=None):
        self.enabled, self.min_gap, self.output = enabled, min_gap, output
        self.only = set(only) if only else None     # say only these messages (follow_real --no-voice keeps arm_on/off)
        self.clips = CLIP_DIRS[lang]
        self.last, self.last_any = {}, 0.0
        self.on_speak = None                  # f(seconds) called as a clip starts (cashier/gestures.py)
        self.q = queue.Queue(maxsize=2)
        self.missing = sorted(k for k in MESSAGES if not (self.clips / f"{k}.wav").exists())
        os.environ.setdefault("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}")
        self.pcm = {}
        if not enabled:
            return
        if output == "robot":
            from unitree_sdk2py.g1.audio.g1_audio_client import AudioClient
            self.client = AudioClient()
            self.client.SetTimeout(3.0)
            self.client.Init()
            if volume is not None:
                self.client.SetVolume(int(volume))
            for k in MESSAGES:                       # resample every clip to 16 kHz once
                p = self.clips / f"{k}.wav"
                if p.exists():
                    self.pcm[k] = self._to16k(p)
        threading.Thread(target=self._run, daemon=True).start()

    @staticmethod
    def _to16k(path):
        w = wave.open(str(path))
        x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32)
        if w.getnchannels() == 2:
            x = x.reshape(-1, 2).mean(axis=1)
        n = int(len(x) * 16000 / w.getframerate())
        return np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.int16).tobytes()

    def say(self, key, force=False):
        if self.only is not None and key not in self.only:
            return
        if not self.enabled or key not in MESSAGES or not (self.clips / f"{key}.wav").exists():
            return
        now = time.time()
        if not force and (now - self.last.get(key, -1e9) < MESSAGES[key][1] or now - self.last_any < self.min_gap):
            return
        self.last[key] = self.last_any = now
        try:
            self.q.put_nowait(key)
        except queue.Full:                    # stale speech is worse than none
            pass

    def say_wav(self, path):
        """Play any WAV (e.g. voice/clips_ka/names/<name>.wav, "გამარჯობა, <name>!") - not filtered by `only`."""
        if not self.enabled or not os.path.exists(str(path)):
            return
        self.last_any = time.time()
        try:
            self.q.put_nowait(str(path))
        except queue.Full:
            pass

    def _speaking(self, secs):
        if self.on_speak is not None:
            try:
                self.on_speak(secs)
            except Exception as e:            # noqa: BLE001 - gestures never break speech
                print(f"\n[voice] gesture: {e}")

    def _run(self):
        while True:
            key = self.q.get()
            wav = key if key.endswith(".wav") else str(self.clips / f"{key}.wav")
            try:
                if self.output == "robot":
                    pcm = self.pcm[key] if key in self.pcm else self._to16k(wav)
                    self._speaking(len(pcm) / 32000)
                    self.client.PlayStream("follow", str(int(time.time() * 1000)), pcm)
                    time.sleep(len(pcm) / 32000 + 0.2)
                    continue
                try:
                    w = wave.open(wav); self._speaking(w.getnframes() / w.getframerate()); w.close()
                except Exception:             # noqa: BLE001
                    pass
                r = subprocess.run(["paplay", "--device=" + SINK, wav], stderr=subprocess.PIPE, timeout=10)
                if r.returncode:                  # speaker not there: try the default output once
                    subprocess.run(["paplay", wav], stderr=subprocess.DEVNULL, timeout=10)
            except Exception as e:                # never let speech break the control loop
                print(f"\n[voice] {e}")


def voice_for_state(state, prev_state):
    """Which message (if any) a change of follow.py state deserves."""
    s, p = state.split("+")[0], (prev_state or "").split("+")[0]
    if s == p and "+stop" not in state:
        return None
    if s == "chasing last seen" and p in ("following", "avoiding", "close"):
        return "cant_see"
    if s == "searching" and p != "searching":
        return "lost"
    if s.startswith("lost"):
        return "holding"
    if s == "yielding":
        return "yielding"
    if s == "blocked" or "+stop" in state:
        return "blocked" if s == "blocked" else "slowing"
    if s == "close":
        return "close"
    if s in ("following", "avoiding") and p in ("chasing last seen", "searching", "lost (holding)"):
        return "refound"
    return None
