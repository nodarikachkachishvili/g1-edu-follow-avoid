"""Tiny in-process sampling profiler (no install needed on the robot): every `every` s it records which Python
function each thread is in, and after `secs` writes the most frequent (thread, file:function:line) to `path`.
Python threads that spend time in C (numpy, OpenCV, torch) are counted at the Python line that called it.
    from cashier.sampler import start; start(30, "out/profile.txt")       # or FOLLOW_PROFILE=30 in the env
"""
import collections
import sys
import threading
import time
import traceback


def start(secs, path, every=0.01):
    def run():
        names = {}
        top, stacks = collections.Counter(), collections.Counter()
        n, t0 = 0, time.time()
        me = threading.get_ident()
        while time.time() - t0 < secs:
            for t in threading.enumerate():
                names[t.ident] = f"{t.name}#{getattr(t, 'native_id', '')}"
            for tid, fr in sys._current_frames().items():
                if tid == me:
                    continue
                st = traceback.extract_stack(fr)
                if not st:
                    continue
                leaf = st[-1]
                key = f"{names.get(tid, tid)} | {leaf.filename.split('/')[-1]}:{leaf.name}:{leaf.lineno}"
                top[key] += 1
                stacks[(names.get(tid, tid), " <- ".join(f"{s.filename.split('/')[-1]}:{s.name}:{s.lineno}"
                                                         for s in reversed(st[-6:])))] += 1
            n += 1
            time.sleep(every)
        with open(path, "w") as f:
            f.write(f"{n} samples over {secs} s\n\nTOP LINES (share of samples per thread state)\n")
            for k, c in top.most_common(60):
                f.write(f"{c / n * 100:6.1f} %  {k}\n")
            f.write("\nTOP STACKS\n")
            for (th, s), c in stacks.most_common(40):
                f.write(f"{c / n * 100:6.1f} %  [{th}] {s}\n")
        print(f"\n[profile] written to {path}", flush=True)
    threading.Thread(target=run, daemon=True, name="sampler").start()
