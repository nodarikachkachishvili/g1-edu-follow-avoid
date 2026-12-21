"""Hand-raise gesture ("follow me" without F1+A) from the top camera's body keypoints (COCO, YOLO pose).

    g = RaiseHand()
    who = g.update(now, people)      # people: [(key, kxy 17x2 px, kconf 17, dist m)] -> key of the person who raised
                                     # a hand (held >= HOLD s), else None; each person triggers once per raise

A raise = one wrist clearly above the nose (by > 0.25 shoulder widths) while the other wrist is below the shoulders
(both hands up is the stop gesture, see both_up), elbow above the shoulder, the person within MAX_DIST m. It must hold
for HOLD s with at most GAP s of missing / failed frames; after a trigger the same person must drop the hand first.
Pure functions on keypoints + time (cashier/gestures.py is the talk gestures, a different thing): offline false-trigger count on the follow recordings with tools/eval_gestures.py.
"""
import numpy as np

NOSE, LSH, RSH, LEL, REL, LWR, RWR = 0, 5, 6, 7, 8, 9, 10
HOLD, GAP, MAX_DIST, CONF = 1.0, 0.3, 4.0, 0.5
ABOVE = 0.25                     # wrist above the nose by this many shoulder widths


def pose_state(kxy, kc):
    """'left' / 'right' (which of the person's hands is up), 'both', 'down' or None (keypoints not clear)."""
    kxy, kc = np.asarray(kxy, float), np.asarray(kc, float)
    if kc[LSH] < CONF or kc[RSH] < CONF:
        return None
    sw = abs(kxy[LSH, 0] - kxy[RSH, 0])
    if sw < 8:                                    # side-on / tiny: cannot tell
        return None
    sh_y = min(kxy[LSH, 1], kxy[RSH, 1])
    head_y = kxy[NOSE, 1] if kc[NOSE] >= CONF else sh_y - 0.6 * sw

    def up(w, e, s):
        return (kc[w] >= CONF and kc[e] >= CONF and kxy[w, 1] < head_y - ABOVE * sw and kxy[e, 1] < kxy[s, 1])

    def down(w, s):
        return kc[w] < CONF or kxy[w, 1] > kxy[s, 1]

    lu, ru = up(LWR, LEL, LSH), up(RWR, REL, RSH)
    if lu and ru:
        return "both"
    if lu and down(RWR, RSH):
        return "left"
    if ru and down(LWR, LSH):
        return "right"
    return "down"


class RaiseHand:
    def __init__(self, hold=HOLD, gap=GAP, max_dist=MAX_DIST, want=("left", "right")):
        self.hold, self.gap, self.max_dist, self.want = hold, gap, max_dist, set(want)
        self.st = {}                                  # key -> [since, last ok, fired]

    def update(self, now, people):
        fired = None
        seen = set()
        for key, kxy, kc, dist in people:
            seen.add(key)
            s = self.st.setdefault(key, [None, -1e9, False])
            ok = dist is not None and dist < self.max_dist and pose_state(kxy, kc) in self.want
            if ok:
                if s[0] is None or now - s[1] > self.gap:
                    s[0] = now
                s[1] = now
                if not s[2] and now - s[0] >= self.hold and fired is None:
                    s[2], fired = True, key
            elif now - s[1] > self.gap:
                s[0], s[2] = None, False              # hand down: may trigger again
        for k in [k for k in self.st if k not in seen and now - self.st[k][1] > 5.0]:
            del self.st[k]
        return fired


class PosKeys:
    """Stable keys for top-camera people without track ids (cashier/top_people.py): nearest previous person within
    max_jump m (robot standing still while idle)."""

    def __init__(self, max_jump=0.5, forget=1.0):
        self.prev, self.next, self.max_jump, self.forget = [], 0, max_jump, forget

    def __call__(self, now, xys):
        keys, used = [], set()
        self.prev = [p for p in self.prev if now - p[2] < self.forget]
        for xy in xys:
            best = min(((np.hypot(*(np.asarray(xy) - p[1])), i) for i, p in enumerate(self.prev) if i not in used),
                       default=(9.0, None))
            if best[1] is not None and best[0] < self.max_jump:
                used.add(best[1]); k = self.prev[best[1]][0]
            else:
                k = self.next; self.next += 1
            keys.append(k)
        self.prev = [p for i, p in enumerate(self.prev) if i not in used] + \
                    [(k, np.asarray(xy, float), now) for k, xy in zip(keys, xys)]
        return keys
