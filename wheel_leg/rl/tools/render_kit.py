"""Rendering helpers for the documentation media (rl/media/): a studio look, cameras, overlays and GIF output.

The studio look is applied to an in-memory copy of the robot scene (MjSpec): a light gradient sky, a soft floor, a key
and a fill light, sharper shadows and more anti-aliasing. The URDF / scene files are not touched. The physics always run
in wheel_leg_env.WheelLegEnv; the studio copy has the same joints, so its qpos is copied across each frame.
"""
import math
import os
import subprocess
import sys
import tempfile

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

RL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RL)
from wheel_leg_env import scene_path  # noqa: E402

INK = (24, 28, 36)
ORANGE = (232, 135, 41)
RED = (205, 45, 45)
GREEN = (30, 140, 80)
WHITE = (255, 255, 255)


def font(size, bold=False):
    for f, idx in (('/System/Library/Fonts/HelveticaNeue.ttc', 1 if bold else 0),
                   ('/System/Library/Fonts/Helvetica.ttc', 1 if bold else 0)):
        if os.path.exists(f):
            return ImageFont.truetype(f, size, index=idx)
    return ImageFont.load_default()


def studio_model(model='v3', width=1600, height=900):
    spec = mujoco.MjSpec.from_file(scene_path(model))
    spec.add_texture(name='studio_sky', type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                     rgb1=[0.97, 0.975, 0.98], rgb2=[0.78, 0.82, 0.87], width=512, height=3072)
    tex = spec.texture('grid')
    tex.rgb1, tex.rgb2 = [0.86, 0.875, 0.89], [0.74, 0.765, 0.79]
    mat = spec.material('grid')
    mat.reflectance = 0.03
    mat.texrepeat = [48, 48]           # 0.125 m squares, so motion reads clearly
    spec.geom('floor').size = [6.0, 6.0, 0.05]
    sun = spec.light('sun')
    sun.pos, sun.dir = [0.6, -0.8, 2.0], [-0.3, 0.4, -1.0]
    sun.diffuse, sun.specular, sun.ambient = [0.62, 0.62, 0.6], [0.2, 0.2, 0.2], [0.16, 0.16, 0.18]
    sun.castshadow = True
    spec.worldbody.add_light(name='fill', type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, pos=[-1, 1, 1.5],
                             dir=[0.5, -0.5, -0.6], diffuse=[0.2, 0.2, 0.22], specular=[0, 0, 0], castshadow=False)
    v = spec.visual
    v.quality.shadowsize, v.quality.offsamples = 4096, 8
    v.headlight.ambient, v.headlight.diffuse, v.headlight.specular = [0.06, 0.06, 0.06], [0.12, 0.12, 0.12], [0.03, 0.03, 0.03]
    v.global_.offwidth, v.global_.offheight = max(width, 1280), max(height, 960)
    v.map.znear = 0.005
    return spec.compile()


class Studio:
    """Renders physics states from a WheelLegEnv in the studio look."""

    def __init__(self, model='v3', width=960, height=540):
        self.m = studio_model(model, width, height)
        self.d = mujoco.MjData(self.m)
        self.w, self.h = width, height
        self.r = mujoco.Renderer(self.m, height, width)
        self.cam = mujoco.MjvCamera()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.base = self.m.body('base_link').id
        self.opt = mujoco.MjvOption()

    def look(self, lookat, distance=0.75, azimuth=140.0, elevation=-14.0):
        self.cam.lookat[:] = lookat
        self.cam.distance, self.cam.azimuth, self.cam.elevation = distance, azimuth, elevation

    def follow(self, qpos, height=0.08, **kw):
        self.look([qpos[0], qpos[1], height], **kw)

    def sync(self, qpos):
        self.d.qpos[:] = qpos
        mujoco.mj_forward(self.m, self.d)

    def render(self, qpos, extra=None):
        self.sync(qpos)
        self.r.update_scene(self.d, camera=self.cam, scene_option=self.opt)
        if extra:
            extra(self.r.scene)
        return self.r.render().copy()

    def project(self, points):
        """3D world points -> pixel (u, v) for the last rendered frame."""
        cam, cam1 = self.r.scene.camera[0], self.r.scene.camera[1]   # the two stereo eyes; a mono render uses their average
        pos = 0.5 * (np.array(cam.pos) + np.array(cam1.pos))
        fwd = np.array(cam.forward) + np.array(cam1.forward)
        fwd /= np.linalg.norm(fwd)
        up = np.array(cam.up) + np.array(cam1.up)
        up /= np.linalg.norm(up)
        right = np.cross(fwd, up)
        half_w = cam.frustum_width or 0.5 * (cam.frustum_top - cam.frustum_bottom) * self.w / self.h   # 0 = from the image
        left_, right_ = cam.frustum_center - half_w, cam.frustum_center + half_w
        out = []
        for p in points:
            d = np.asarray(p) - pos
            z = d @ fwd
            x, y = (d @ right) * cam.frustum_near / z, (d @ up) * cam.frustum_near / z
            out.append(((x - left_) / (right_ - left_) * self.w, (cam.frustum_top - y) / (cam.frustum_top - cam.frustum_bottom) * self.h))
        return out

    def close(self):
        self.r.close()


def cutout(model, qpos, lookat, size=1200, distance=0.5, azimuth=130.0, elevation=-12.0):
    """The robot alone on a transparent background (RGBA), by difference matting: render on black and on white, with
    no floor, and recover alpha from how much each pixel changes."""
    shots = []
    for bg in (0.0, 1.0):
        spec = mujoco.MjSpec.from_file(scene_path(model))
        spec.add_texture(name='flat', type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_FLAT,
                         rgb1=[bg] * 3, rgb2=[bg] * 3, width=64, height=384)
        spec.delete(spec.geom('floor'))
        sun = spec.light('sun')
        sun.pos, sun.dir = [0.6, -0.8, 2.0], [-0.3, 0.4, -1.0]
        sun.diffuse, sun.specular, sun.ambient = [0.7, 0.7, 0.68], [0.25, 0.25, 0.25], [0.2, 0.2, 0.22]
        spec.worldbody.add_light(name='fill', type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, pos=[-1, 1, 1.5],
                                 dir=[0.5, -0.5, -0.6], diffuse=[0.3, 0.3, 0.32], specular=[0, 0, 0], castshadow=False)
        v = spec.visual
        v.quality.shadowsize, v.quality.offsamples = 4096, 8
        v.headlight.ambient, v.headlight.diffuse, v.headlight.specular = [0.08] * 3, [0.15] * 3, [0.03] * 3
        v.global_.offwidth, v.global_.offheight = size, size
        v.map.znear = 0.005
        m = spec.compile()
        d = mujoco.MjData(m)
        d.qpos[:] = qpos
        mujoco.mj_forward(m, d)
        r = mujoco.Renderer(m, size, size)
        cam = mujoco.MjvCamera()
        cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = lookat, distance, azimuth, elevation
        r.update_scene(d, camera=cam)
        shots.append(r.render().astype(np.float32) / 255.0)
        r.close()
    black, white = shots
    alpha = np.clip(1.0 - (white - black).mean(axis=2), 0.0, 1.0)
    rgb = np.clip(black / np.maximum(alpha[..., None], 1e-3), 0.0, 1.0)
    rgba = np.dstack([rgb, alpha])
    return Image.fromarray((rgba * 255).round().astype(np.uint8), 'RGBA')


def add_geom(scene, gtype, size, pos, mat=None, rgba=(1, 0.3, 0.2, 1)):
    if scene.ngeom >= scene.maxgeom:
        return
    g = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(g, gtype, np.asarray(size, float), np.asarray(pos, float),
                        np.eye(3).flatten() if mat is None else np.asarray(mat, float).flatten(), np.asarray(rgba, np.float32))
    scene.ngeom += 1


def add_arrow(scene, start, end, rgba=(0.85, 0.15, 0.15, 1.0), width=0.006):
    if scene.ngeom >= scene.maxgeom:
        return
    g = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3), np.zeros(3), np.zeros(9), np.asarray(rgba, np.float32))
    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_ARROW, width, np.asarray(start, float), np.asarray(end, float))
    scene.ngeom += 1


def label(img, text, xy, size=22, fill=INK, bg=(255, 255, 255, 215), pad=7, bold=False, anchor='la'):
    """Text with a rounded white plate, on a PIL image (RGBA overlay)."""
    f = font(size, bold)
    ov = Image.new('RGBA', img.size, (0, 0, 0, 0))
    dr = ImageDraw.Draw(ov)
    box = dr.textbbox(xy, text, font=f, anchor=anchor)
    dr.rounded_rectangle([box[0] - pad, box[1] - pad, box[2] + pad, box[3] + pad], radius=6, fill=bg)
    dr.text(xy, text, font=f, fill=fill, anchor=anchor)
    return Image.alpha_composite(img.convert('RGBA'), ov)


def write_gif(frames, path, fps=20, width=None, colors=160):
    """frames: list of HxWx3 uint8 arrays -> palette-optimised GIF via ffmpeg."""
    h, w = frames[0].shape[:2]
    with tempfile.TemporaryDirectory() as td:
        mp4 = os.path.join(td, 'clip.mp4')
        p = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '%dx%d' % (w, h),
                              '-r', str(fps), '-i', '-', '-c:v', 'libx264', '-crf', '12', '-pix_fmt', 'yuv444p', mp4],
                             stdin=subprocess.PIPE)
        for fr in frames:
            p.stdin.write(np.ascontiguousarray(fr[:, :, :3]).tobytes())
        p.stdin.close()
        p.wait()
        scale = 'scale=%d:-1:flags=lanczos,' % width if width else ''
        subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', mp4, '-vf',
                        '%ssplit[a][b];[a]palettegen=max_colors=%d:stats_mode=diff[p];[b][p]paletteuse=dither=sierra2_4a' % (scale, colors),
                        '-loop', '0', path], check=True)
    return os.path.getsize(path)


def write_mp4(frames, path, fps=50):
    h, w = frames[0].shape[:2]
    p = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '%dx%d' % (w, h),
                          '-r', str(fps), '-i', '-', '-c:v', 'libx264', '-crf', '20', '-pix_fmt', 'yuv420p',
                          '-movflags', '+faststart', path], stdin=subprocess.PIPE)
    for fr in frames:
        p.stdin.write(np.ascontiguousarray(fr[:, :, :3]).tobytes())
    p.stdin.close()
    p.wait()
    return os.path.getsize(path)


def heading_angle(qpos):
    w, x, y, z = qpos[3:7]
    return math.degrees(math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
