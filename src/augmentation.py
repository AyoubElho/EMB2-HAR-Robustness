"""Transform physical 3D sensor vectors before standardization."""
import numpy as np


def rotate_z(x: np.ndarray, angle_degrees: float):
    theta = np.deg2rad(angle_degrees)
    c, s = np.cos(theta), np.sin(theta)
    rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float32)
    result = np.array(x, dtype=np.float32, copy=True)
    result[..., :3] = x[..., :3] @ rotation.T
    result[..., 3:] = x[..., 3:] @ rotation.T
    return result


def augment(x: np.ndarray, methods: tuple[str, ...], rng: np.random.Generator):
    allowed = {"noise", "scaling", "rotation", "rotation_small", "shift", "axis_gain", "magnitude"}
    if set(methods) - allowed:
        raise ValueError(f"Augmentation inconnue : {set(methods) - allowed}")
    out = np.array(x, dtype=np.float32, copy=True)
    if "rotation" in methods:
        # A distinct rigid orientation for every window, shared by both sensors.
        angles = rng.uniform(-180., 180., size=len(out))
        c, s = np.cos(np.deg2rad(angles)), np.sin(np.deg2rad(angles))
        for start in (0, 3):
            old_x, old_y = out[:, :, start].copy(), out[:, :, start + 1].copy()
            out[:, :, start] = c[:, None] * old_x - s[:, None] * old_y
            out[:, :, start + 1] = s[:, None] * old_x + c[:, None] * old_y
    if "rotation_small" in methods:
        # Independent, small rigid rotations around each axis, shared by both sensors.
        for i in range(len(out)):
            ax, ay, az = np.deg2rad(rng.uniform(-15, 15, size=3))
            cx, sx, cy, sy, cz, sz = np.cos(ax), np.sin(ax), np.cos(ay), np.sin(ay), np.cos(az), np.sin(az)
            rx = np.array([[1,0,0],[0,cx,-sx],[0,sx,cx]])
            ry = np.array([[cy,0,sy],[0,1,0],[-sy,0,cy]])
            rz = np.array([[cz,-sz,0],[sz,cz,0],[0,0,1]])
            matrix = (rz @ ry @ rx).astype(np.float32)
            out[i, :, :3] = out[i, :, :3] @ matrix.T
            out[i, :, 3:] = out[i, :, 3:] @ matrix.T
    if "axis_gain" in methods:
        # Calibration drift, not a physically rigid rotation.
        out *= rng.uniform(.95, 1.05, size=(len(out), 1, 6)).astype(np.float32)
    if "magnitude" in methods:
        # Preserve direction while independently changing each sensor's magnitude.
        gains = rng.uniform(.9, 1.1, size=(len(out), 1, 2)).astype(np.float32)
        out[..., :3] *= gains[..., :1]
        out[..., 3:] *= gains[..., 1:]
    if "scaling" in methods:
        out *= rng.uniform(.9, 1.1, size=(len(out), 1, 1)).astype(np.float32)
    if "noise" in methods:
        # Physical units: g for acceleration, rad/s for angular velocity.
        out += rng.normal(size=out.shape).astype(np.float32) * np.array([.01]*3 + [.01]*3, dtype=np.float32)
    if "shift" in methods:
        for i, shift in enumerate(rng.integers(-6, 7, size=len(out))):
            out[i] = np.roll(out[i], shift, axis=0)
    return out
