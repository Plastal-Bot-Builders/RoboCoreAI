"""Weights, balance points and inertias of the CURRENT wheel-leg robot (Fusion "RoboCore Wheel-Leg Bot v2.1", version 91, stiffer R7 legs) for
build_urdf_v4.py. Works offline from the solids exported for the design sheets (../../design_sheets/data_wl91, robot coordinates, mm);
Fusion is not needed and nothing in Fusion is changed.

Every solid gets a link and a mass:
  printed parts  weight, balance point and inertia of the plastic as the slicer lays it down (walls dense, inside light), from
                 printed_parts_v91.json, taken from the slicer. Default set 'project' = the settings in the project
                 files (2 walls, 15 % grid); 'guide' = the print guide (4 walls, 20 to 40 %). Tyres: solid TPU in both.
  bought parts   one weight per part (BOUGHT below, with the source), spread over its solids
  screws etc.    volume x steel or brass
Output: ../fusion_wl2/urdf_src_v91/{massprops,meshes,transforms}.json (same layout as urdf_src_r3) + weights.txt
Run: uv run --offline --no-project --python 3.12 --with numpy python wl91_source.py"""
import json, os, re, sys, collections
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(H, '..', '..', 'design_sheets', 'data_wl91'); OUT = os.path.join(H, '..', 'fusion_wl2', 'urdf_src_v91')
STEEL, BRASS = 7.85e-3, 8.5e-3                                          # g/mm3
BOUGHT = {   # occurrence starts with: (grams, certain?, source)
    'Red motor DG01D-E': (47.0, 'one shop', "blue metal gear DG01D-E: 47 g in Bastelgarage's listing; SparkFun gives none. 31 g was assumed in v3 (plastic gears)"),
    'Assembly Micro Servo MG90S': (13.4, 'catalogue', 'usual MG90S figure, with its lead, same as v3'),
    'MG90S Servo Horn': (0.4, 'guess', 'nylon arm, 0.24 cm3'),
    'RoboCore V2 (STEP)': (26.0, 'guess', 'controller board with parts, same figure as v3'),
    'Battery holder 3x18650': (23.0, 'similar part', 'open 3 x 18650 PCB holder of the same size (78 x 60 mm) listed at 23 g by TinyTronics'),
    'Cell Samsung INR18650-35E': (48.0, 'shops', 'about 48 g each in shop listings, 50 g maximum in the data sheet'),
    'Protection board 1S': (3.0, 'guess', '58 x 15 mm board')}
WIRES = (14.0, (0.0, -20.0, 90.0), 'guess: battery leads + XT30, two motor cables, same as v3')
PRINTED = {'R5 Core': 'core', 'R5 Side plate': 'side_plate', 'Deck (': 'deck', 'Battery tray': 'tray', 'Skid (': 'skid', 'Crank (': 'crank', 'Rocker (': 'rocker', 'Leg plate': 'leg_plate'}
AXLE = np.array([0.0, -6.0, -8.0])


def motor_parts(s):
    """The gearmotor's own balance point: steel can at the top, metal gear + shaft at the axle, plastic gearbox round it (estimate, adds up to 47 g)."""
    can = (17.5, (s * 69.0, -6, 38.0), 'cyl', (10.0, 25.0)); gear = (14.0, (s * 71.0, -6, -8.0), 'box', (30.0, 12.0, 12.0)); box = (15.5, (s * 70.0, -6, 6.0), 'box', (18.7, 22.4, 50.0))
    m = sum(p[0] for p in (can, gear, box)); c = sum(p[0] * np.array(p[1], float) for p in (can, gear, box)) / m; I = np.zeros((3, 3))
    for g, q, k, d in (can, gear, box):
        if k == 'cyl': a = g * (3 * d[0] ** 2 + d[1] ** 2) / 12; own = np.diag([a, a, g * d[0] ** 2 / 2])
        else: own = np.diag([g * (d[1] ** 2 + d[2] ** 2) / 12, g * (d[0] ** 2 + d[2] ** 2) / 12, g * (d[0] ** 2 + d[1] ** 2) / 12])
        u = np.array(q, float) - c; I += own + g * (u @ u * np.eye(3) - np.outer(u, u))
    return c, I / m


def link_of(p, b):
    c = (np.array(b[:3]) + b[3:]) / 2; s = '_r' if c[0] > 0 else '_l'; at = lambda y, z: abs(c[1] - y) < 0.6 and abs(c[2] - z) < 0.6; ax = abs(c[0]); bear = p.startswith('Bearing')
    if p.startswith(('Wheel 80', 'Tyre 80')): return 'wheel' + s
    if p.startswith(('Leg plate', 'Red motor')): return 'shin' + s
    if p.startswith(('Crank (', 'MG90S Servo Horn', 'Screw MG90S kit horn')): return 'crank' + s
    if p.startswith('Rocker ('): return 'rocker' + s
    if p.startswith(('Bearing', 'Screw', 'Heat-set')):
        if at(9, 44): return 'rocker' + s if bear else 'base_link'      # lower hip pivot: bearings sit in the link, screw + inserts in the frame
        if at(-36, 44): return 'shin' + s if bear else 'rocker' + s     # lower knee: bearings in the leg plate
        if at(-36, 66): return 'shin' + s if bear else 'crank' + s      # upper knee
        if ax > 40 and abs(c[2] - 66) < 0.6: return 'crank' + s         # two horn screws
        if ax > 50 and abs(c[2] - 12) < 0.6: return 'shin' + s          # motor screws and their inserts
    assert not bear, p
    return 'base_link'


_G = {}
def geo(f, want):
    """volume, balance point and inertia / volume of one exported solid, straight from its triangles (fast; every solid is read once)"""
    if f not in _G:
        r = np.frombuffer(open(f, 'rb').read()[84:], dtype=np.dtype([('n', '<f4', 3), ('v', '<f4', (3, 3)), ('a', '<u2')])); v = r['v'].astype(float); o = v.reshape(-1, 3).mean(0); t = v - o
        d = np.einsum('ij,ij->i', t[:, 0], np.cross(t[:, 1], t[:, 2])) / 6; V = d.sum(); s3 = t.sum(1); c = (d[:, None] * s3).sum(0) / 4 / V if V else o * 0
        S = (np.einsum('i,ij,ik->jk', d, s3, s3) + np.einsum('i,inj,ink->jk', d, t, t)) / 20 / V if V else np.zeros((3, 3)); S = S - np.outer(c, c); _G[f] = (V, c + o, np.trace(S) * np.eye(3) - S)
    V, c, U = _G[f]; return bool(want) and abs(V - want) < 0.03 * want + 0.05 and np.linalg.eigvalsh(U).min() > 0, V, c, U


def mirror(c, I): F = np.diag([-1.0, 1, 1]); return F @ c, F @ I @ F


def solids(sett='project', tyre='guide', motor=None):
    J = json.load(open(os.path.join(D, 'names.json'))); PP = json.load(open(os.path.join(H, 'printed_parts_v91.json'))); rows = []; bad = []
    tot = collections.Counter()
    for i in J['items']: tot[i['path'].split('+')[0]] += i['vol'] or 0
    for i in J['items']:
        occ = i['path'].split('+')[0]; b = np.array(i['box'], float); lk = link_of(i['path'], i['box']); f = os.path.normpath(os.path.join(D, i['file'])); left = b[0] + b[3] < 0
        key = 'ring' if 'Wheel clamp ring' in i['path'] else 'wheel' if occ.startswith('Wheel 80') and '+' not in i['path'] else 'tyre' if occ.startswith('Tyre') else next((v for k, v in PRINTED.items() if occ.startswith(k)), None)
        ok, vol, c, U = geo(f, i['vol'])
        if not ok: c = (b[:3] + b[3:]) / 2; d = b[3:] - b[:3]; U = np.diag([d[1] ** 2 + d[2] ** 2, d[0] ** 2 + d[2] ** 2, d[0] ** 2 + d[1] ** 2]) / 12; bad.append((i['path'], i['vol'], round(vol, 1)))
        if key:
            q = PP[key + '_' + (tyre if key == 'tyre' else sett)]; g = q['grams']; pc, pI = np.array(q['com']), np.array(q['I']); u = np.array(q['com_uniform'])
            one = key in ('core', 'deck', 'tray', 'skid')
            if left and not one: pc, pI = mirror(pc, pI); u = mirror(u, pI)[0]
            assert np.abs(u - c).max() < 0.15, (i['path'], u, c)          # the sliced part sits exactly where the solid is
            if key == 'skid': pc, pI = c, U * g                           # tiny; the slicer turned it on the plate
            c, I, src = pc, pI, 'printed'
        else:
            k = next((k for k in BOUGHT if occ.startswith(k)), None)
            if k:
                g0 = motor if motor and k.startswith('Red motor') else BOUGHT[k][0]; g = g0 * (i['vol'] or 0) / tot[occ]; src = 'bought'
                if k.startswith('Cell'): g = g0 * (i['vol'] or 0) / (tot[occ] / 3)
                I = U * g
            elif 'insert' in i['path']: g = i['vol'] * BRASS; I = U * g; src = 'brass'
            else: assert i['path'].startswith(('Screw', 'Bearing')) or '+' in i['path'], i['path']; g = i['vol'] * STEEL; I = U * g; src = 'steel'
        rows.append(dict(occ=occ, component=re.sub(r':\d+$', '', occ), path=i['path'], link=lk, src=src, key=key or '', mass_g=float(g), com_mm=np.asarray(c).tolist(), I_com_gmm2=np.asarray(I).tolist(), file=f, vol=i['vol'], box=i['box']))
    for s in (1, -1):                                                    # motors: one body with the estimated balance point instead of uniform plastic
        r = [x for x in rows if x['occ'].startswith('Red motor') and x['com_mm'][0] * s > 0]; g = sum(x['mass_g'] for x in r); c, I = motor_parts(s)
        for x in r: x['mass_g'] = 0.0; x['I_com_gmm2'] = np.zeros((3, 3)).tolist()
        r[0].update(mass_g=g, com_mm=c.tolist(), I_com_gmm2=(I * g).tolist())
    rows.append(dict(occ='Wires and plugs', component='Wires and plugs', path='wires', link='base_link', src='bought', key='', mass_g=WIRES[0], com_mm=list(WIRES[1]), I_com_gmm2=(np.diag([30. ** 2, 30. ** 2, 30. ** 2]) * 2 / 12 * WIRES[0]).tolist(), file=None, vol=0, box=None))
    return rows, bad


def whole(rows): m = sum(r['mass_g'] for r in rows); return m, sum(r['mass_g'] * np.array(r['com_mm']) for r in rows) / m


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True); T = []
    def say(*a): s = ' '.join(str(x) for x in a); print(s); T.append(s)
    rows, bad = solids(); n = len(json.load(open(os.path.join(D, 'names.json')))['items']); assert len(rows) == n + 1
    say('Weights of the wheel-leg robot, Fusion version 91 (%d solids + wires). Printed parts with the slicer settings we print with: 2 walls, 15 %% infill; tyres solid.' % n)
    if bad: say('solids taken as plain boxes (mesh not closed): %d, together %.0f mm3, largest %s' % (len(bad), sum(b[1] or 0 for b in bad), sorted(bad, key=lambda b: -(b[1] or 0))[:2]))
    LK = ['base_link'] + [a + s for s in ('_r', '_l') for a in ('crank', 'rocker', 'shin', 'wheel')]
    for lk in LK:
        r = [x for x in rows if x['link'] == lk]; m, c = whole(r); say('\n%-9s %7.2f g   balance point (CAD x y z) %s mm' % (lk, m, np.round(c, 1).tolist())); g = collections.OrderedDict()
        for x in r: k = x['key'] or re.sub(r' \((GrabCAD|STEP|size|motor|horn|58)[^)]*\)|:\d+$|,.*', '', x['component']); q = g.setdefault((k, x['src']), [set(), 0.0]); q[0].add(x['occ']); q[1] += x['mass_g']
        for (k, s), (o, w) in sorted(g.items(), key=lambda t: -t[1][1]): say('    %6.2f g  %-8s %2d x %s' % (w, s, 3 if k.startswith('Cell') else len(o), k[:60]))
    say('\nWhere the bought weights come from:'); [say('  %-28s %5.1f g  %-12s %s' % (k, *v)) for k, v in BOUGHT.items()]; say('  %-28s %5.1f g  %s' % ('Wires', WIRES[0], WIRES[2]))
    say('\nWhole robot, legs level (height above and distance ahead of the wheel axle):')
    for nm, kw in (('v4 model: 2 walls 15 %, solid tyres, 47 g motors', {}), ('lightest: hollow tyres, 31 g motors', dict(tyre='project', motor=31.0)), ('heaviest: print guide settings (4 walls)', dict(sett='guide'))):
        m, c = whole(solids(**kw)[0]); d = c - AXLE; say('  %-52s %5.0f g   %.1f mm up, %+.1f mm ahead' % (nm, m, d[2], d[1]))
    m, c = whole(rows)
    cen = lambda p, k=None: np.mean([(np.array(x['box'][:3]) + x['box'][3:]) / 2 for x in rows if x['path'].startswith(p) and x['box'][0] > 0 and (k is None or k(x))], 0)
    brg = [((np.array(x['box'][:3]) + x['box'][3:]) / 2) for x in rows if x['path'].startswith('Bearing') and x['box'][0] > 0]; tyre = cen('Tyre 80')
    for y, z, k in ((9, 44, 2), (-36, 44, 2), (-36, 66, 1)): assert sum(abs(b[1] - y) < .01 and abs(b[2] - z) < .01 for b in brg) == k, (y, z, brg)
    assert np.allclose(tyre[1:], AXLE[1:], atol=.02), tyre
    jt = {}
    for S, s in (('R', 1), ('L', -1)):                                  # y and z measured above; x along the axles only places the frames
        jt.update({'Hip O1 %s (servo, crank)' % S: (s * 43.42, 9, 66), 'Hip O2 %s (rocker, 683ZZ)' % S: (s * 44.58, 9, 44), 'Knee K1 %s (leg plate on crank, 683ZZ)' % S: (s * 52.38, -36, 66),
                   'Knee K2 %s (leg plate on rocker, 683ZZ, closes the loop)' % S: (s * 52.38, -36, 44), 'Wheel %s (motor shaft)' % S: (s * tyre[0], -6, -8)})
    say('\nTyre: %.1f mm across, %.1f mm wide, middle of the tyres %.1f mm apart' % (np.ptp([x['box'][2::3] for x in rows if x['occ'].startswith('Tyre')][0]), *(lambda b: (b[3] - b[0], 2 * tyre[0]))([x['box'] for x in rows if x['occ'].startswith('Tyre')][0])))
    json.dump(dict(frame='CAD mm, robot coordinates', inertia='g mm2 about each solid\'s balance point', joints={k: dict(origin_mm=[float(q) for q in v], axis=[1.0, 0.0, 0.0]) for k, v in jt.items()},
                   bodies=[{k: r[k] for k in ('occ', 'component', 'link', 'mass_g', 'com_mm', 'I_com_gmm2')} for r in rows], total_g=m, cg_mm=c.tolist()), open(os.path.join(OUT, 'massprops.json'), 'w'), indent=0)
    man = [dict(link=r['link'], occ=r['path'], stl=os.path.relpath(r['file'], OUT), bbox_mm=[r['box'][0], r['box'][3], r['box'][1], r['box'][4], r['box'][2], r['box'][5]]) for r in rows if r['file'] and (r['vol'] or 0) > (3.0 if r['occ'].startswith('RoboCore V2') else 15.0)]
    json.dump(man, open(os.path.join(OUT, 'meshes.json'), 'w'), indent=0); json.dump({e['stl']: np.eye(4).tolist() for e in man}, open(os.path.join(OUT, 'transforms.json'), 'w'))
    open(os.path.join(OUT, 'weights.txt'), 'w').write('\n'.join(T) + '\n')
