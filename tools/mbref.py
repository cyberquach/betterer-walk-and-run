"""Reference for the MotionBricks SOMA ONNX interface, in numpy.

Mirrors motionbricks/model/soma/kernels.py of NVIDIA's release (Apache-2.0):
the same alignment, tensors, boundary frames and endpoint correction. The C++
core is checked against this file, and the bank tools are built on it.

Model space: Y up, metres, XZ ground. Quaternions are XYZW.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

FPS = 30.0
JOINTS = [
    "Hips", "Spine1", "Spine2", "Chest", "Neck1", "Neck2", "Head", "Jaw", "LeftEye", "RightEye",
    "LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand", "LeftHandThumbEnd", "LeftHandMiddleEnd",
    "RightShoulder", "RightArm", "RightForeArm", "RightHand", "RightHandThumbEnd", "RightHandMiddleEnd",
    "LeftLeg", "LeftShin", "LeftFoot", "LeftToeBase", "RightLeg", "RightShin", "RightFoot", "RightToeBase",
]
J = len(JOINTS)
IDX = {n: i for i, n in enumerate(JOINTS)}
RLEG, LLEG = IDX["RightLeg"], IDX["LeftLeg"]
BOUNDARY = 3


# ---------- quaternions (xyzw) ----------
def qmul(a, b):
    ax, ay, az, aw = np.moveaxis(np.asarray(a, float), -1, 0)
    bx, by, bz, bw = np.moveaxis(np.asarray(b, float), -1, 0)
    return np.stack([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz], -1)


def qinv(q):
    return np.asarray(q, float) * np.array([-1, -1, -1, 1.0])


def qrot(q, v):
    q = np.asarray(q, float)
    v = np.asarray(v, float)
    u, w = q[..., :3], q[..., 3:4]
    t = 2 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def qaxis(axis, angle):
    axis = np.asarray(axis, float)
    return np.concatenate([axis * np.sin(angle / 2), [np.cos(angle / 2)]])


def qnorm(q):
    q = np.asarray(q, float)
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def qslerp(a, b, t):
    a, b = qnorm(a), qnorm(b)
    d = float(np.dot(a, b))
    if d < 0:
        b, d = -b, -d
    if d > 0.9995:
        return qnorm(a + (b - a) * t)
    th = np.arccos(d)
    return (np.sin((1 - t) * th) * a + np.sin(t * th) * b) / np.sin(th)


def qfrom6d(x, y):
    x = x / np.linalg.norm(x)
    z = np.cross(x, y)
    z /= np.linalg.norm(z)
    y = np.cross(z, x)
    m = np.stack([x, y, z], 1)
    return qfrommat(m)


def qfrommat(m):
    t = np.trace(m)
    if t > 0:
        s = np.sqrt(t + 1) * 2
        q = [(m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, s / 4]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        q = [s / 4, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s, (m[2, 1] - m[1, 2]) / s]
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        q = [(m[0, 1] + m[1, 0]) / s, s / 4, (m[1, 2] + m[2, 1]) / s, (m[0, 2] - m[2, 0]) / s]
    else:
        s = np.sqrt(1 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        q = [(m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, s / 4, (m[1, 0] - m[0, 1]) / s]
    return qnorm(np.array(q))


# ---------- skeleton ----------
class Skeleton:
    """The 30 model joints as a tree of their own: a joint whose file parent is
    not a model joint (thumb and finger ends) hangs from its nearest model
    ancestor with the rest offset and rotation of the chain between them."""

    def __init__(self, parents, offsets, rest_rot=None):
        self.parents = list(parents)
        self.offsets = np.asarray(offsets, float)
        self.rest_rot = np.tile([0, 0, 0, 1.0], (J, 1)) if rest_rot is None else np.asarray(rest_rot, float)

    def fk(self, root_pos, local_rot):
        """local_rot [J,4] -> global positions [J,3], global rotations [J,4]."""
        pos = np.zeros((J, 3))
        rot = np.zeros((J, 4))
        pos[0], rot[0] = root_pos, local_rot[0]
        for j in range(1, J):
            p = self.parents[j]
            pos[j] = pos[p] + qrot(rot[p], self.offsets[j])
            rot[j] = qmul(rot[p], local_rot[j])
        return pos, rot

    def to_local(self, grot):
        out = np.zeros((J, 4))
        out[0] = grot[0]
        for j in range(1, J):
            out[j] = qnorm(qmul(qinv(grot[self.parents[j]]), grot[j]))
        return out

    def save(self, path):
        Path(path).write_text(json.dumps({"joints": JOINTS, "parents": self.parents,
                                          "offsets": self.offsets.tolist()}, indent=1))

    @staticmethod
    def load(path):
        d = json.loads(Path(path).read_text())
        assert d["joints"] == JOINTS
        return Skeleton(d["parents"], d["offsets"])


class Clip:
    """A BVH clip reduced to the model joints: root positions [F,3] (metres) and
    global rotations [F,J,4], 30 Hz or whatever the file holds."""

    def __init__(self, path):
        names, parents, offsets, channels = [], [], [], []
        stack, end_site = [], False
        with open(path, encoding="utf-8") as f:
            for line in f:
                t = line.split()
                if not t:
                    continue
                if t[0] == "MOTION":
                    break
                if t[0] in ("ROOT", "JOINT"):
                    names.append(t[1].rsplit(":", 1)[-1])
                    parents.append(stack[-1] if stack else -1)
                    stack.append(len(names) - 1)
                    offsets.append([0, 0, 0])
                    channels.append([])
                elif t[:2] == ["End", "Site"]:
                    end_site = True
                elif t[0] == "OFFSET" and not end_site:
                    offsets[stack[-1]] = [float(v) for v in t[1:4]]
                elif t[0] == "CHANNELS":
                    channels[stack[-1]] = t[2:]
                elif t[0] == "}":
                    if end_site:
                        end_site = False
                    else:
                        stack.pop()
            for line in f:
                t = line.split()
                if t[:2] == ["Frame", "Time:"]:
                    self.fps = round(1.0 / float(t[2]), 2)
                    break
            data = np.loadtxt(f, dtype=np.float64, ndmin=2)
        offsets = np.asarray(offsets) * 0.01
        F, N = data.shape[0], len(names)
        lpos = np.tile(offsets, (F, 1, 1))
        lrot = np.tile([0, 0, 0, 1.0], (F, N, 1))
        col = 0
        for j, ch in enumerate(channels):
            for c in ch:
                axis = "xyz".index(c[0].lower())
                if c.lower().endswith("position"):
                    lpos[:, j, axis] = data[:, col] * 0.01
                else:
                    e = np.zeros(3)
                    e[axis] = 1
                    half = np.radians(data[:, col]) / 2
                    q = np.concatenate([np.sin(half)[:, None] * e, np.cos(half)[:, None]], 1)
                    lrot[:, j] = qmul(lrot[:, j], q)
                col += 1
        gpos = np.zeros((F, N, 3))
        grot = np.zeros((F, N, 4))
        for j in range(N):
            p = parents[j]
            if p < 0:
                gpos[:, j], grot[:, j] = lpos[:, j], lrot[:, j]
            else:
                gpos[:, j] = gpos[:, p] + qrot(grot[:, p], lpos[:, j])
                grot[:, j] = qmul(grot[:, p], lrot[:, j])
        index = [names.index(n) for n in JOINTS]
        self.frames = F
        self.root = gpos[:, index[0]]
        self.grot = qnorm(grot[:, index])
        self.gpos = gpos[:, index]
        # The reduced skeleton, from the file's rest pose.
        rpos = np.zeros((N, 3))
        for j in range(N):
            rpos[j] = offsets[j] + (rpos[parents[j]] if parents[j] >= 0 else 0)
        mparents = []
        for n in JOINTS:
            p = parents[names.index(n)]
            while p >= 0 and names[p] not in IDX:
                p = parents[p]
            mparents.append(IDX[names[p]] if p >= 0 else -1)
        moff = [rpos[index[j]] - (rpos[index[mparents[j]]] if mparents[j] >= 0 else rpos[index[j]]) for j in range(J)]
        self.skeleton = Skeleton(mparents, moff)

    def sample(self, time):
        """(root [3], global rotations [J,4]) at `time` seconds."""
        f = np.clip(time * self.fps, 0, self.frames - 1)
        a = int(np.floor(f))
        b = min(a + 1, self.frames - 1)
        t = f - a
        root = self.root[a] * (1 - t) + self.root[b] * t
        rot = np.stack([qslerp(self.grot[a, j], self.grot[b, j], t) for j in range(J)])
        return root, rot


class Pose:
    """One pose in model space: root position and global rotations."""
    __slots__ = ("root", "grot")

    def __init__(self, root, grot):
        self.root = np.array(root, float)
        self.grot = np.array(grot, float)

    def copy(self):
        return Pose(self.root, self.grot)

    def placed(self, yaw, ground, about=None):
        """Turned by `yaw` about the vertical through `about` (default: own root) and moved so that point lands on `ground`."""
        about = self.root if about is None else np.asarray(about, float)
        q = qaxis([0, 1, 0], yaw)
        rel = qrot(q, self.root - about)
        root = np.array([ground[0] + rel[0], self.root[1], ground[2] + rel[2]])
        return Pose(root, qnorm(qmul(q, self.grot)))


def heading_of(pos):
    across = pos[RLEG] - pos[LLEG]
    across = np.array([across[0], 0, across[2]])
    n = np.linalg.norm(across)
    if n < 1e-6:
        return 0.0
    f = np.cross([0, 1, 0], across / n)
    return float(np.arctan2(f[0], f[2]))


def pose_heading(skel, pose):
    return heading_of(skel.fk(pose.root, skel.to_local(pose.grot))[0])


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def encode(skel, context, target, target_count=None, tokens=range(8, 15), pose_mask=None, heading_alignment=(1.0, 0.0)):
    """context: 4 poses, target: 1-4 poses. Returns (inputs dict, alignment)."""
    target = list(target)
    n = len(target) if target_count is None else target_count
    while len(target) < 4:
        target.append(target[-1])
    guide = list(context) + target
    world = [skel.fk(p.root, skel.to_local(p.grot)) for p in guide]
    # FK from globals: positions follow the rest offsets, rotations are as given.
    wpos = np.stack([w[0] for w in world])
    wrot = np.stack([p.grot for p in guide])
    last = 3
    cur = heading_of(wpos[last])
    desired = np.arctan2(heading_alignment[0], heading_alignment[1])
    ap = np.array([wpos[last, 0, 0], 0, wpos[last, 0, 2]])
    aq = qaxis([0, 1, 0], cur - desired)
    apos = qrot(qinv(aq), wpos - ap)
    arot = qmul(qinv(aq), wrot)
    g = np.zeros((1, 8, 5), np.float32)
    l = np.zeros((1, 8, 4), np.float32)
    lp = np.zeros((1, 8, 267), np.float32)
    for f in range(8):
        nf = f if f == 3 else min(f + 1, 7)
        h, hn = heading_of(apos[f]), heading_of(apos[nf])
        g[0, f] = [*apos[f, 0], np.cos(h), np.sin(h)]
        l[0, f] = [wrap(hn - h) * FPS, (apos[nf, 0, 0] - apos[f, 0, 0]) * FPS, (apos[nf, 0, 2] - apos[f, 0, 2]) * FPS, apos[f, 0, 1]]
        rootg = np.array([apos[f, 0, 0], 0, apos[f, 0, 2]])
        lp[0, f, :87] = (apos[f, 1:] - rootg).reshape(-1)
        x = qrot(arot[f], [1, 0, 0])
        y = qrot(arot[f], [0, 1, 0])
        lp[0, f, 87:] = np.concatenate([x, y], 1).reshape(-1)
    has = np.zeros((1, 8), np.int32)
    has[0, :4 + n] = 1
    hasl = has.copy()
    hasl[0, 3] = 0
    hasl[0, 4 + n - 1] = 0
    hasp = has.copy()
    if pose_mask is not None:
        hasp[0, 4:] = np.asarray(pose_mask, np.int32)[:4] * has[0, 4:]
    allowed = np.zeros((1, 11), np.int32)
    for t in tokens:
        allowed[0, t - 6] = 1
    return {"global_root_values": g, "has_global_root_values": has, "local_root_values": l,
            "has_local_root_values": hasl, "local_poses": lp, "has_local_poses": hasp,
            "allowed_pred_num_tokens": allowed}, (ap, aq)


def decode(skel, motions, num_tokens, alignment):
    """Raw [64,366] -> list of Pose (valid frames) and contacts [F,4]."""
    ap, aq = alignment
    raw = int(num_tokens) * 4
    count = max(0, raw - 2 * BOUNDARY)
    poses, contacts = [], []
    for f in range(count):
        r = motions[BOUNDARY + f]
        grot = np.stack([qfrom6d(r[92 + 6 * j:95 + 6 * j].astype(float), r[95 + 6 * j:98 + 6 * j].astype(float)) for j in range(J)])
        root = ap + qrot(aq, r[:3].astype(float))
        poses.append(Pose(root, qnorm(qmul(aq, grot))))
        contacts.append(np.clip(r[362:366], 0, 1))
    return poses, np.array(contacts)


def correct_endpoints(poses, context_last, target_first, skel):
    """Spread small corrections so the motion starts on the last context pose and ends on the first target pose."""
    n = len(poses)
    if n < 2:
        return poses
    loc = [skel.to_local(p.grot) for p in poses]
    cl, tl = skel.to_local(context_last.grot), skel.to_local(target_first.grot)
    sd_p, ed_p = context_last.root - poses[0].root, target_first.root - poses[-1].root
    sd = [qnorm(qmul(qinv(loc[0][j]), cl[j])) for j in range(J)]
    ed = [qnorm(qmul(qinv(loc[-1][j]), tl[j])) for j in range(J)]
    ident = np.array([0, 0, 0, 1.0])
    out = []
    for f, p in enumerate(poses):
        e = f / (n - 1)
        s = 1 - e
        l = loc[f].copy()
        for j in range(J):
            l[j] = qnorm(qmul(qmul(l[j], qslerp(ident, sd[j], s)), qslerp(ident, ed[j], e)))
        root = p.root + sd_p * s + ed_p * e
        out.append(Pose(root, skel.fk(root, l)[1]))
    return out


class Model:
    def __init__(self, path, providers=("CPUExecutionProvider",)):
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.log_severity_level = 3
        self.session = ort.InferenceSession(str(path), so, providers=list(providers))

    def generate(self, skel, context, target, correct=True, **kw):
        inputs, align = encode(skel, context, target, **kw)
        motions, tokens = self.session.run(["pred_global_motions", "pred_num_tokens"], inputs)
        poses, contacts = decode(skel, motions[0], tokens[0], align)
        n = kw.get("target_count") or len(target)
        full_pose = kw.get("pose_mask") is None or kw["pose_mask"][0]
        if correct and full_pose:
            poses = correct_endpoints(poses, context[3], target[0], skel)
        return poses, contacts
