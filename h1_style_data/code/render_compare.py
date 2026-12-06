"""Side-by-side video of retargeted H1 clips (offscreen MuJoCo rendering, side view tracking the pelvis),
plus a contact-quality check that uses the human stance flags stored in each npz.

Usage: python render_compare.py <root> <out_mp4> <seconds> <npz1> <npz2> [...]
"""
import os
import sys

import imageio
import mujoco
import numpy as np

SCR, OUT, SECONDS = sys.argv[1], sys.argv[2], float(sys.argv[3])
files = sys.argv[4:]
sys.path.insert(0, os.path.join(SCR, 'retarget'))
import retarget_h1 as rt

m = mujoco.MjModel.from_xml_path(os.path.join(SCR, 'h1m', 'unitree_h1', 'h1.xml'))
d = mujoco.MjData(m)
R = rt.H1Retargeter(os.path.join(SCR, 'h1m', 'unitree_h1', 'h1.xml'))
W, H = 480, 400
ren = mujoco.Renderer(m, H, W)
cam = mujoco.MjvCamera()
cam.type = mujoco.mjtCamera.mjCAMERA_FREE
cam.distance, cam.elevation = 3.2, -8.0

clips = []
for f in files:
    z = np.load(f, allow_pickle=False)
    Q, fps = z['qpos'].astype(float), float(z['frequency'])
    name = os.path.basename(f).replace('_FW_h1.npz', '').replace('100style_', '')
    # contact quality on human stance frames
    sl = []
    for s, key in (('l', 'human_stance_l'), ('r', 'human_stance_r')):
        st = z[key].astype(bool)
        p = np.array([R.sole(q, s) for q in Q])
        v = np.linalg.norm(np.gradient(p[:, :2], axis=0) * fps, axis=1)
        sl.append(v[st])
        h = p[st, 2] - 0.0
    sl = np.concatenate(sl)
    print(f"{name}: stance-foot slide on human stance frames: median {100 * np.median(sl):.1f} cm/s, p90 {100 * np.percentile(sl, 90):.1f} cm/s")
    clips.append((name, Q, fps))

n = int(SECONDS * clips[0][2])
start = int(10 * clips[0][2])
frames = []
for t in range(start, start + n):
    panels = []
    for name, Q, fps in clips:
        q = Q[min(t, len(Q) - 1)]
        d.qpos[:] = q
        mujoco.mj_forward(m, d)
        # face the camera to the robot's left side, follow the pelvis
        w, x, y, zq = q[3:7]
        yaw = np.degrees(np.arctan2(2 * (w * zq + x * y), 1 - 2 * (y * y + zq * zq)))
        cam.lookat[:] = [q[0], q[1], 0.75]
        cam.azimuth = yaw + 90.0
        ren.update_scene(d, camera=cam)
        img = ren.render().copy()
        panels.append(img)
    frames.append(np.concatenate(panels, axis=1))
imageio.mimsave(OUT, frames, fps=int(clips[0][2]), codec='libx264', quality=7)
gif = OUT.replace('.mp4', '.gif')
imageio.mimsave(gif, [f[::2, ::2] for f in frames[::2]], duration=1000 * 2 / clips[0][2], loop=0)
print('wrote', OUT, 'and', gif, 'labels left->right:', [c[0] for c in clips])
