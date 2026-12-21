"""Spoken commands for follow mode, Georgian or English: "come here", "stay", "follow me", "stop", "back up".

    lis = Listener(source="sd")            # USB / default microphone (sounddevice); "udp:<group>:<port>" = raw
    cmd = lis.get()                        #   16 kHz mono int16 stream (G1 microphone: CHECK ON THE ROBOT); None
                                           # or dict(cmd, text, lang, score, t)
    match("მოდი აქ") -> ("COME", 1.0)      # text matching alone (tests)

Pipeline: microphone 16 kHz -> energy voice-activity detector (adaptive noise floor; a phrase = 0.25-4 s of sound
ended by 0.4 s of quiet; ignored while the robot itself speaks: mute(seconds)) -> Whisper (offline, on the GPU):
language decided between Georgian and English only, transcribed with the command words as a hint -> fuzzy match
against the phrase list below (several wordings per command, Georgian script + Latin spelling). Ambiguous or weak
matches are dropped: doing nothing is safer than doing the wrong thing.
"""
import difflib
import queue
import re
import threading
import time

import numpy as np

SR = 16000
PHRASES = {
    "COME": ["come here", "come to me", "over here", "მოდი აქ", "მოდი", "მოდი ჩემთან", "აქ მოდი",
             "modi ak", "modi aq", "modi"],
    "STAY": ["stay", "stay here", "wait", "wait here", "დარჩი", "დარჩი აქ", "აქ დარჩი", "მოიცადე", "დაიცადე",
             "darchi", "moitsade"],
    "FOLLOW": ["follow me", "follow", "let's go", "come with me", "გამომყევი", "მომყევი", "წავედით", "წამოდი",
               "gamomkhevi", "gamomkyevi", "momkhevi", "tsavedit"],
    "STOP": ["stop", "halt", "freeze", "გაჩერდი", "სტოპ", "შეჩერდი", "დადექი", "gacherdi", "stop it"],
    "BACK": ["back up", "go back", "step back", "back off", "უკან", "უკან დაიხიე", "დაიხიე", "უკან წადი",
             "ukan", "daikhie"],
}
HINT = "მოდი აქ. დარჩი. გამომყევი. გაჩერდი. უკან. Come here. Stay. Follow me. Stop. Back up."


def norm(s):
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s']", " ", s.lower())).strip()


def match(text, accept=0.72, margin=0.08):
    """(command, score) or (None, best score). Score: a phrase inside the text = 1.0, else string similarity."""
    t = norm(text)
    if not t:
        return None, 0.0
    best = {}
    for cmd, vs in PHRASES.items():
        sc = 0.0
        for v in vs:
            v = norm(v)
            if len(v) >= 4 and re.search(r"(^|\s)" + re.escape(v) + r"($|\s)", t):
                sc = max(sc, 1.0)
            sc = max(sc, difflib.SequenceMatcher(None, t, v).ratio())
        best[cmd] = sc
    order = sorted(best.items(), key=lambda kv: -kv[1])
    (c1, s1), (_, s2) = order[0], order[1]
    if s1 >= accept and s1 - s2 >= margin:
        return c1, s1
    return None, s1


class ASR:
    """Whisper, Georgian or English only."""

    def __init__(self, model="small", device=None):
        import torch
        import whisper
        self.whisper = whisper
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = whisper.load_model(model, device=self.device)

    def __call__(self, audio):
        """audio: float32 mono 16 kHz in [-1, 1] -> (text, lang)."""
        w = self.whisper
        a = w.pad_or_trim(audio.astype(np.float32))
        mel = w.log_mel_spectrogram(a, n_mels=self.model.dims.n_mels).to(self.device)
        _, probs = self.model.detect_language(mel)
        lang = "ka" if probs.get("ka", 0.0) >= probs.get("en", 0.0) else "en"
        opts = w.DecodingOptions(language=lang, without_timestamps=True, fp16=self.device == "cuda",
                                 prompt=HINT, temperature=0.0)
        r = w.decode(self.model, mel, opts)
        return r.text.strip(), lang


class Listener:
    def __init__(self, source="sd", model="small", device=None, sd_device=None, frame_ms=30):
        self.source, self.sd_device = source, sd_device
        self.asr = ASR(model, device)
        self.n = int(SR * frame_ms / 1000)
        self.q = queue.Queue()
        self.out = queue.Queue()
        self.mute_until = 0.0
        self.floor = 1e-3
        self.running = True
        self.log = []
        threading.Thread(target=self._vad, daemon=True).start()
        threading.Thread(target=self._capture, daemon=True).start()

    def mute(self, secs):
        """Ignore the microphone while the robot itself speaks."""
        self.mute_until = max(self.mute_until, time.time() + secs + 0.3)

    def _capture(self):
        if self.source == "sd":
            import sounddevice as sd
            with sd.InputStream(samplerate=SR, channels=1, dtype="int16", blocksize=self.n, device=self.sd_device,
                                callback=lambda d, *_: self.q.put(d[:, 0].copy())):
                while self.running:
                    time.sleep(0.1)
        elif self.source.startswith("udp:"):
            import socket
            import struct
            _, grp, port = self.source.split(":")
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            s.bind(("", int(port)))
            s.setsockopt(socket.IPPROTO_IP, socket.IP_ADD_MEMBERSHIP, struct.pack("4sl", socket.inet_aton(grp), socket.INADDR_ANY))
            buf = np.zeros(0, np.int16)
            while self.running:
                buf = np.r_[buf, np.frombuffer(s.recv(8192), np.int16)]
                while len(buf) >= self.n:
                    self.q.put(buf[:self.n]); buf = buf[self.n:]

    def feed(self, pcm_int16):
        """Push audio yourself (tests / files)."""
        for i in range(0, len(pcm_int16) - self.n + 1, self.n):
            self.q.put(pcm_int16[i:i + self.n])

    def _vad(self):
        speech, quiet, cur = False, 0, []
        while self.running:
            fr = self.q.get().astype(np.float32) / 32768.0
            e = float(np.sqrt(np.mean(fr ** 2)) + 1e-6)
            if time.time() < self.mute_until:
                speech, quiet, cur = False, 0, []
                continue
            loud = e > max(4.0 * self.floor, 0.01)
            if not loud:
                self.floor = 0.98 * self.floor + 0.02 * e
            if loud:
                speech, quiet = True, 0
                cur.append(fr)
            elif speech:
                cur.append(fr)
                quiet += 1
                if quiet * self.n / SR >= 0.4:
                    audio = np.concatenate(cur)
                    dur = len(audio) / SR
                    speech, quiet, cur = False, 0, []
                    if 0.25 <= dur - 0.4 <= 4.0:
                        self._recognise(audio)

    def _recognise(self, audio):
        t0 = time.time()
        text, lang = self.asr(audio)
        cmd, score = match(text)
        rec = dict(t=time.time(), cmd=cmd, text=text, lang=lang, score=round(score, 2), secs=round(time.time() - t0, 2))
        self.log.append(rec)
        if cmd is not None:
            self.out.put(rec)

    def get(self):
        try:
            return self.out.get_nowait()
        except queue.Empty:
            return None

    def close(self):
        self.running = False
