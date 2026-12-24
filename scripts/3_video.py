"""Side-by-side GIF of one held-out trial: walking policy alone vs. with G1-Guard."""
import importlib
import json
import sys
from pathlib import Path

import mujoco
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
E2 = importlib.import_module("2_rescue")
W, H = 400, 400


def film(seed, arm):
    from g1guard.rescue import RescuePlanner
    from g1guard.sim import G1Sim, sample_scenario
    from g1guard.supervisor import run_supervised
    kind, rescue, brace, lat, *predict = E2.ARMS[arm]
    sc = sample_scenario(seed)
    sim = G1Sim(sc, E2._ctx["policy"])
    ren, cam = mujoco.Renderer(sim.m, H, W), mujoco.MjvCamera()
    cam.distance, cam.elevation, cam.azimuth = 2.6, -12, 120
    font, frames = ImageFont.load_default(18), {}

    def grab(s, k, mode):
        if k < int(sc.push_time / 0.02) - 25 or k % 2:
            return
        cam.lookat[:] = [s.d.qpos[0], s.d.qpos[1], 0.6]
        ren.update_scene(s.d, cam)
        im = Image.fromarray(ren.render())
        dr = ImageDraw.Draw(im)
        dr.text((10, 8), "Policy alone" if not rescue else "With G1-Guard", fill="white", font=font)
        if sc.push_time <= s.t < sc.push_time + 0.3:
            dr.text((10, 32), f"PUSH {sc.push_impulse:.0f} N s", fill=(255, 190, 60), font=font)
        elif mode == "rescue":
            dr.text((10, 32), "Fall forecast: rescuing", fill=(120, 220, 255), font=font)
        frames[k] = im

    r = run_supervised(sim, E2.make_alarm(kind, sim, sc), RescuePlanner(E2._ctx["policy"], seed=[seed, 3]) if rescue else None,
                       brace, lat, bool(predict), on_step=grab)
    ren.close()
    return frames, r


def main():
    E2.setup()
    arms = json.loads((ROOT / "results" / "rescue.json").read_text())["arms"]
    a, b = arms["Walking policy alone"], arms["Learned alarm + rescue"]
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else next(int(s) for s in a if a[s]["fall"] >= 0 and b[s]["fall"] < 0)
    (A, ra), (B, rb) = film(seed, "Walking policy alone"), film(seed, "Learned alarm + rescue")
    print(f"seed {seed}: alone fall={ra.fall}, guarded fall={rb.fall}, alarm={rb.alarm}")
    out, last = [], max(A)
    for k in sorted(B):
        im = Image.new("RGB", (2 * W, H))
        im.paste(A.get(k, A[last]), (0, 0)); im.paste(B[k], (W, 0))
        out.append(im.quantize(96))
    out[0].save(ROOT / "results" / "rescue.gif", save_all=True, append_images=out[1:], duration=40, loop=0)


if __name__ == "__main__":
    main()
