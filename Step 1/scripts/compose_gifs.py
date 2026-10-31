"""Side-by-side rollout GIFs of two arms on the same worlds (cw_think_test5 with CW_GIF_DIR wrote one GIF per world):

  python scripts/compose_gifs.py <dir A> <tag A> <dir B> <tag B> <out dir>

For every GIF <task>_<tag A>[_s<life>]_<protocol>_w<k>.gif in dir A with a match <task>_<tag B>[_s<life>]_<protocol>_w<k>.gif
in dir B, writes <out>/<task>[_s<life>]_<protocol>_w<k>_<tag A>_vs_<tag B>.gif: A on the left, B on the right, frame by frame (the shorter one holds
its last frame), and its last frame as a picture.
"""
import glob, os, re, sys

from PIL import Image, ImageSequence


def frames(path):
    return [f.convert("RGB") for f in ImageSequence.Iterator(Image.open(path))]


def side_by_side(a, b, gap=6):
    n = max(len(a), len(b)); w, h = a[0].size; out = []
    for i in range(n):
        im = Image.new("RGB", (2 * w + gap, h), (250, 250, 248))
        im.paste(a[min(i, len(a) - 1)], (0, 0)); im.paste(b[min(i, len(b) - 1)], (w + gap, 0))
        out.append(im)
    return out


def main():
    da, ta, db, tb, out = sys.argv[1:6]
    os.makedirs(out, exist_ok=True); n = 0
    for fa in sorted(glob.glob(os.path.join(da, f"*_{ta}_P*_w*.gif"))):
        m = re.match(rf"(.+)_{ta}(_s\d+)?_(P\d+)_w(\d+)\.gif$", os.path.basename(fa))   # (the life, if named)
        if not m:
            continue
        task, life, pr, w = m.groups(); life = life or ""
        fb = os.path.join(db, f"{task}_{tb}{life}_{pr}_w{w}.gif")
        if not os.path.exists(fb):
            continue
        seq = side_by_side(frames(fa), frames(fb))
        path = os.path.join(out, f"{task}{life}_{pr}_w{w}_{ta}_vs_{tb}.gif")
        seq[0].save(path, save_all=True, append_images=seq[1:], duration=80, loop=0, optimize=True)
        seq[-1].save(path.replace(".gif", "_end.png")); n += 1
    print(f"{n} side-by-side GIFs in {out}")


if __name__ == "__main__":
    main()
