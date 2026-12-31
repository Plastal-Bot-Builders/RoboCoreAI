"""Build the RoboCore AI README art in branding/: the banner and the stats strip.

    python3 tools/make_branding.py        (needs Google Chrome; no Python packages)

Follows the RoboCore social branding kit (RoboCore_Social/brand_kit): yellow #F2B01E, navy #1B2A41 and cream #F7F1E3
only; Barlow Condensed Bold capitals for headlines and Barlow for text; the "RoboCore Zambia" lockup; faint Copperbelt
contour lines; the line "Designed and built in Zambia". Pages are HTML rendered to PNG with headless Chrome, like the
kit. The robot is wheel_leg/rl/media/robot_cutout.png (made by wheel_leg/rl/tools/make_media.py cutout).
"""
import os
import subprocess
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, 'branding', 'src')
OUT = os.path.join(ROOT, 'branding')
ROBOT = os.path.join(ROOT, 'wheel_leg', 'rl', 'media', 'robot_cutout.png')
CHROME = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'
YELLOW, NAVY, CREAM = '#F2B01E', '#1B2A41', '#F7F1E3'
LINE, SITE = 'Designed and built in Zambia', 'plastalbotbuilders.com/robocore'

BASE_CSS = """
@font-face{font-family:B;font-weight:500;src:url(%(src)s/Barlow-500.woff2)}
@font-face{font-family:B;font-weight:600;src:url(%(src)s/Barlow-600.woff2)}
@font-face{font-family:BC;font-weight:600;src:url(%(src)s/BarlowCondensed-600.woff2)}
@font-face{font-family:BC;font-weight:700;src:url(%(src)s/BarlowCondensed-700.woff2)}
*{margin:0;padding:0;box-sizing:border-box}
html,body{width:%(w)dpx;height:%(h)dpx;overflow:hidden}
body{position:relative;font-family:B,sans-serif}
.abs{position:absolute}
.topo{position:absolute;inset:0;background-size:1080px 1080px}
"""


def render(name, w, h, body, css):
    html = '<!doctype html><meta charset=utf-8><style>%s%s</style><body>%s</body>' % (
        BASE_CSS % {'src': 'file://' + SRC, 'w': w, 'h': h}, css, body)
    with tempfile.TemporaryDirectory() as td:
        page = os.path.join(td, 'page.html')
        open(page, 'w').write(html)
        out = os.path.join(OUT, name)
        subprocess.run([CHROME, '--headless=new', '--disable-gpu', '--hide-scrollbars', '--force-device-scale-factor=1',
                        '--allow-file-access-from-files', '--virtual-time-budget=3000', '--window-size=%d,%d' % (w, h),
                        '--screenshot=' + out, 'file://' + page], check=True, capture_output=True)
    print('wrote', os.path.relpath(out, ROOT), '%dx%d' % (w, h))


def banner():
    w, h = 1600, 560
    css = """
    body{background:%(navy)s}
    .topo{background-image:url(file://%(src)s/contours_n.svg);opacity:.9}
    .kicker{left:96px;top:176px;font:600 30px/1 BC;letter-spacing:.16em;color:%(yellow)s}
    .head{left:92px;top:218px;font:700 124px/.92 BC;color:%(cream)s;letter-spacing:.005em}
    .head em{font-style:normal;color:%(yellow)s}
    .sub{left:96px;top:466px;width:760px;font:500 25px/1.32 B;color:%(cream)s;opacity:.86}
    .disc{left:1004px;top:40px;width:480px;height:480px;border-radius:50%%;background:rgba(247,241,227,.06);
          border:6px solid %(yellow)s}
    .robot{left:1040px;top:22px;height:520px;filter:drop-shadow(0 26px 30px rgba(0,0,0,.45))}
    .site{right:56px;bottom:28px;font:600 20px/1 B;color:%(cream)s;opacity:.7;letter-spacing:.02em}
    """ % {'navy': NAVY, 'yellow': YELLOW, 'cream': CREAM, 'src': SRC}
    body = """
    <div class="topo"></div>
    <img class="abs" style="left:96px;top:58px;width:240px" src="file://%(src)s/logo_cream.svg">
    <div class="abs kicker">ROBOCORE AI &nbsp;·&nbsp; MACHINE LEARNING</div>
    <div class="abs head">LEARN. BALANCE.<br><em>DRIVE.</em></div>
    <div class="abs sub">A robot that taught itself to move, in simulation. Small enough to run on the RoboCore V2
      controller. %(line)s.</div>
    <div class="abs disc"></div>
    <img class="abs robot" src="file://%(robot)s">
    <div class="abs site">%(site)s</div>
    """ % {'src': SRC, 'robot': ROBOT, 'line': LINE, 'site': SITE}
    render('banner.png', w, h, body, css)


def stats():
    w, h = 1600, 300
    tiles = [('100', 'decisions per second, from the robot&rsquo;s own sensors'),
             ('10,432', 'multiply-adds per decision: fits the ESP32-S3'),
             ('111 h', 'of practice, simulated in 58 minutes on a laptop'),
             ('up to 4×', 'smaller speed error than the reference controller')]
    css = """
    body{background:%(cream)s}
    .topo{background-image:url(file://%(src)s/contours_c.svg);opacity:.9}
    .tile{top:46px;width:340px}
    .num{font:700 96px/1 BC;color:%(navy)s;letter-spacing:.005em}
    .bar{width:64px;height:8px;background:%(yellow)s;margin:14px 0 16px;border-radius:2px}
    .lab{font:600 23px/1.3 B;color:%(navy)s;opacity:.8}
    .sep{top:56px;width:2px;height:188px;background:%(navy)s;opacity:.12}
    """ % {'cream': CREAM, 'navy': NAVY, 'yellow': YELLOW, 'src': SRC}
    body = '<div class="topo"></div>'
    for k, (num, lab) in enumerate(tiles):
        x = 64 + k * 384
        body += '<div class="abs tile" style="left:%dpx"><div class="num">%s</div><div class="bar"></div><div class="lab">%s</div></div>' % (x, num, lab)
        if k:
            body += '<div class="abs sep" style="left:%dpx"></div>' % (x - 34)
    render('stats.png', w, h, body, css)


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    if not os.path.exists(ROBOT):
        raise SystemExit('missing %s: run wheel_leg/rl/tools/make_media.py cutout' % ROBOT)
    banner()
    stats()
