"""Figure 1, hybrid version: icon-based study flow with counts (Anesthesiology, 7 in wide).

Usage:  python code/fig1.py figs/figure1 [exts] [dpi]
        python code/fig1.py figs/figure1 pdf,tif 1200

exts defaults to pdf,png; dpi (for tif and png) defaults to 600. Needs numpy and matplotlib only.

Every count is typed in below rather than read from data, because the patient-level data stay off
this machine. They match the v19 text and the checks in code/results_check.R (sections A and C):
212,897 and 58,630 (upstream, not rechecked); 154,267 cohort; 5,890 reviewed (4,711 / 590 / 589,
with 3,495/1,216, 437/153, 437/152 by class); 148,377 not reviewed; 153,088 training before
self-training; 118,997 pseudo-labeled and 29,380 never labeled at 90%; 123,708 used for training
(2.9% delirium). If a count in the manuscript changes, change it here too.
"""
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import (FancyBboxPatch, FancyArrowPatch, Rectangle, Circle, Ellipse,
                                Polygon, Wedge, Arc, PathPatch)
from matplotlib.path import Path
from matplotlib import font_manager

OUT = sys.argv[1]
EXTS = sys.argv[2].split(',') if len(sys.argv) > 2 else ['pdf', 'png']
DPI = int(sys.argv[3]) if len(sys.argv) > 3 else 600
fams = {f.name for f in font_manager.fontManager.ttflist}
plt.rcParams['font.family'] = 'Liberation Sans' if 'Liberation Sans' in fams else 'DejaVu Sans'
plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['hatch.linewidth'] = 0.6

W, H = 7.0, 9.0
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis('off')

INK, NOTE = '#1a1a1a', '#555555'
GRAY_F, GRAY_E, GRAY_D = '#e9e9e9', '#8a8a8a', '#bdbdbd'
EXP_F, EXP_E, EXP_D = '#dbe8f4', '#2b6a9b', '#4f8cc0'
PSE_F, PSE_E, PSE_D = '#fbe3cc', '#c0631b', '#e8954f'
ICD_D = '#8c7bb5'
RED = '#c0392b'
FS, FN = 7.0, 6.4
L, R = 0.40, 6.85


# ---------------------------------------------------------------- primitives
def txt(x, y, s, size=FS, weight='normal', color=INK, ha='left', va='center', **kw):
    return ax.text(x, y, s, fontsize=size, fontweight=weight, color=color, ha=ha, va=va,
                   linespacing=1.25, **kw)


def arrow(p0, p1, color=INK, lw=0.9, rad=0.0, ms=8, style='-|>'):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=ms, color=color, lw=lw,
                                 shrinkA=0, shrinkB=0, connectionstyle='arc3,rad=%s' % rad))


def rbox(x, y, w, h, fc, ec, lw=0.8, rs=0.06, ls='-', z=1):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=%s' % rs,
                                fc=fc, ec=ec, lw=lw, ls=ls, zorder=z))


def panel(y, letter, title):
    txt(0.10, y, letter, size=11, weight='bold', va='top')
    txt(0.40, y - 0.025, title, size=8.6, weight='bold', va='top')


# ---------------------------------------------------------------- icons
def doc(x, y, w, h, fc='white', ec=INK, lines=5, lc=GRAY_E, z=3):
    f = min(w, h) * 0.28
    ax.add_patch(Polygon([(x, y), (x + w, y), (x + w, y + h - f), (x + w - f, y + h), (x, y + h)],
                         closed=True, fc=fc, ec=ec, lw=0.7, zorder=z))
    ax.add_patch(Polygon([(x + w - f, y + h), (x + w - f, y + h - f), (x + w, y + h - f)],
                         closed=True, fc=ec, ec=ec, lw=0.5, zorder=z + 0.1, alpha=0.35))
    for i in range(lines):
        yy = y + h - f - (i + 0.8) * (h - f) / (lines + 0.6)
        x1 = x + w * (0.82 if i % 3 != 2 else 0.6)
        ax.plot([x + w * 0.16, x1], [yy, yy], color=lc, lw=0.7, zorder=z + 0.2, solid_capstyle='butt')


def stack(x, y, w, h, n=3, fc='white', ec=INK, dx=0.045, lines=5):
    for i in range(n - 1, -1, -1):
        doc(x + i * dx, y + i * dx, w, h, fc=fc, ec=ec, lines=lines if i == 0 else 0, z=3 + (n - i))


def database(x, y, w, h, fc=GRAY_F, ec=INK):
    e = h * 0.18
    ax.add_patch(Rectangle((x, y + e / 2), w, h - e, fc=fc, ec='none', zorder=3))
    ax.plot([x, x], [y + e / 2, y + h - e / 2], color=ec, lw=0.8, zorder=4)
    ax.plot([x + w, x + w], [y + e / 2, y + h - e / 2], color=ec, lw=0.8, zorder=4)
    ax.add_patch(Ellipse((x + w / 2, y + e / 2), w, e, fc=fc, ec=ec, lw=0.8, zorder=3.5))
    ax.add_patch(Rectangle((x, y + e / 2), w, e / 2 + 0.01, fc=fc, ec='none', zorder=3.6))
    for k in (0.38, 0.66):
        ax.add_patch(Arc((x + w / 2, y + e / 2 + (h - e) * k), w, e, theta1=180, theta2=360, ec=ec, lw=0.6, zorder=4))
    ax.add_patch(Ellipse((x + w / 2, y + h - e / 2), w, e, fc='white', ec=ec, lw=0.8, zorder=4))


def table(x, y, w, h, rows=4, cols=4, ec=INK, hc=GRAY_D):
    ax.add_patch(Rectangle((x, y), w, h, fc='white', ec=ec, lw=0.7, zorder=3))
    ax.add_patch(Rectangle((x, y + h - h / rows), w, h / rows, fc=hc, ec=ec, lw=0.7, zorder=3.1))
    for i in range(1, rows):
        ax.plot([x, x + w], [y + i * h / rows] * 2, color=ec, lw=0.4, zorder=3.2)
    for j in range(1, cols):
        ax.plot([x + j * w / cols] * 2, [y, y + h], color=ec, lw=0.4, zorder=3.2)


def person(x, y, s, fc=EXP_E):
    ax.add_patch(Circle((x, y + s * 0.72), s * 0.2, fc=fc, ec='none', zorder=4))
    ax.add_patch(Wedge((x, y), s * 0.42, 0, 180, fc=fc, ec='none', zorder=4))


def lock(x, y, s, fc=EXP_E):
    ax.add_patch(Arc((x + s / 2, y + s * 0.55), s * 0.56, s * 0.7, theta1=0, theta2=180, ec=fc, lw=1.3, zorder=6))
    ax.plot([x + s * 0.22] * 2, [y + s * 0.4, y + s * 0.55], color=fc, lw=1.3, zorder=6)
    ax.plot([x + s * 0.78] * 2, [y + s * 0.4, y + s * 0.55], color=fc, lw=1.3, zorder=6)
    ax.add_patch(FancyBboxPatch((x + s * 0.08, y), s * 0.84, s * 0.48, boxstyle='round,pad=0,rounding_size=%s' % (s * 0.06),
                                fc=fc, ec='none', zorder=6))
    ax.add_patch(Circle((x + s / 2, y + s * 0.26), s * 0.07, fc='white', ec='none', zorder=7))


def tree(cx, y, s, nodec=INK):
    lv = [[(cx, y + s)], [(cx - s * 0.42, y + s * 0.5), (cx + s * 0.42, y + s * 0.5)],
          [(cx - s * 0.62, y), (cx - s * 0.22, y), (cx + s * 0.22, y), (cx + s * 0.62, y)]]
    for a, b in [(0, 0), (0, 1)]:
        ax.plot([lv[0][0][0], lv[1][b][0]], [lv[0][0][1], lv[1][b][1]], color=INK, lw=0.7, zorder=3)
    for i, p in enumerate(lv[1]):
        for q in lv[2][2 * i:2 * i + 2]:
            ax.plot([p[0], q[0]], [p[1], q[1]], color=INK, lw=0.7, zorder=3)
    for p in lv[0] + lv[1]:
        ax.add_patch(Circle(p, s * 0.1, fc=nodec, ec='none', zorder=4))
    for k, q in enumerate(lv[2]):
        c = RED if k in (0, 3) else EXP_D
        ax.add_patch(Circle(q, s * 0.1, fc='white', ec=c, lw=1.0, zorder=4))


def forest(cx, y, s):
    tree(cx - s * 0.55, y + s * 0.15, s * 0.6)
    tree(cx + s * 0.55, y + s * 0.15, s * 0.6)
    tree(cx, y, s * 0.7)


def nnet(x, y, w, h, out=True):
    layers = [3, 5, 5, 5, 1 if out else 3]
    pts = []
    for i, n in enumerate(layers):
        xx = x + w * i / (len(layers) - 1)
        ys = [y + h / 2 + (k - (n - 1) / 2) * h / 5.2 for k in range(n)]
        pts.append([(xx, yy) for yy in ys])
    for a, b in zip(pts[:-1], pts[1:]):
        for p in a:
            for q in b:
                ax.plot([p[0], q[0]], [p[1], q[1]], color='#9aa5b1', lw=0.35, zorder=3)
    for i, ps in enumerate(pts):
        c = '#3d8f8f' if i == 0 else ('#e8954f' if i == len(pts) - 1 else '#6c6fd1')
        for p in ps:
            ax.add_patch(Circle(p, h * 0.06, fc=c, ec='none', zorder=4))


def gauge(cx, cy, r, th=0.9):
    ax.add_patch(Wedge((cx, cy), r, 0, 180, width=r * 0.32, fc=GRAY_F, ec=GRAY_E, lw=0.6, zorder=3))
    ax.add_patch(Wedge((cx, cy), r, 0, 180 * (1 - th), width=r * 0.32, fc=PSE_D, ec='none', zorder=3.1))
    a = np.pi * (1 - th)
    ax.plot([cx + r * 0.55 * np.cos(a), cx + r * 1.12 * np.cos(a)], [cy + r * 0.55 * np.sin(a), cy + r * 1.12 * np.sin(a)],
            color=INK, lw=1.0, zorder=4)
    n = np.pi * 0.07
    ax.plot([cx, cx + r * 0.8 * np.cos(n)], [cy, cy + r * 0.8 * np.sin(n)], color=INK, lw=1.2, zorder=5)
    ax.add_patch(Circle((cx, cy), r * 0.08, fc=INK, ec='none', zorder=5))
    txt(cx + r * 1.2 * np.cos(a) + 0.02, cy + r * 1.2 * np.sin(a) + 0.04, '90%', size=5.6, color=INK, ha='left')


def tag(x, y, s, fc=PSE_D):
    ax.add_patch(Polygon([(x, y), (x + s * 0.7, y), (x + s, y + s * 0.25), (x + s * 0.7, y + s * 0.5), (x, y + s * 0.5)],
                         closed=True, fc=fc, ec=PSE_E, lw=0.7, zorder=6))
    ax.add_patch(Circle((x + s * 0.72, y + s * 0.25), s * 0.05, fc='white', ec=PSE_E, lw=0.5, zorder=7))


def hbar(x, y, w, h, parts, edge=INK):
    """parts: list of (value, fc, hatch)."""
    tot = sum(p[0] for p in parts)
    cx = x
    segs = []
    for v, fc, hatch in parts:
        ww = w * v / tot
        ax.add_patch(Rectangle((cx, y), ww, h, fc=fc, ec=edge, lw=0.6, hatch=hatch, zorder=3))
        segs.append((cx, cx + ww))
        cx += ww
    return segs


# ======================================================================= A
panel(8.95, 'A', 'Discharge summaries and expert labels')

database(L + 0.05, 7.92, 0.42, 0.56)
txt(L + 0.6, 8.36, '212,897 discharge summaries', weight='bold')
txt(L + 0.6, 8.18, 'Patients who underwent anesthesia', size=FN, color=NOTE)
txt(L + 0.6, 8.03, 'BIDMC, 2008 to 2024', size=FN, color=NOTE)

arrow((2.62, 8.2), (3.48, 8.2))
txt(3.05, 8.07, '58,630 excluded', size=FN, color=NOTE, ha='center', va='top', weight='bold')
# NOTE: 971 training summaries in the cohort have no linked ICD codes (label_icd = -1). If the
# Results wording changes, change this line to match.
txt(3.05, 7.92, 'duplicates, too little text,\nno linked ICD codes', size=5.9, color=NOTE, ha='center', va='top')

stack(3.62, 7.98, 0.4, 0.5, n=3)
txt(3.86, 7.86, 'Summary text', size=5.9, color=NOTE, ha='center', va='top')
txt(4.27, 8.22, '+', size=9, weight='bold', ha='center')
table(4.45, 8.0, 0.5, 0.44)
txt(4.7, 7.86, 'Admission data', size=5.9, color=NOTE, ha='center', va='top')
txt(5.12, 8.36, 'Study cohort', weight='bold')
txt(5.12, 8.18, '154,267 summaries', size=FN, color=INK, weight='bold')
txt(5.12, 8.03, '2011 to 2022', size=FN, color=NOTE)
txt(5.12, 7.88, 'age, service, stay, ICD codes', size=5.9, color=NOTE)

# proportion bar
by, bh = 7.22, 0.24
segs = hbar(L, by, R - L, bh, [(5890, EXP_D, None), (148377, GRAY_F, None)])
person(L + 0.09, by + bh + 0.08, 0.16); person(L + 0.27, by + bh + 0.08, 0.16)
txt(L + 0.44, by + bh + 0.15, 'Reviewed by 2 clinicians: 5,890 (3.8%)', weight='bold', color=EXP_E)
txt(R, by + bh + 0.15, 'Not reviewed: 148,377 (96.2%)', weight='bold', color=NOTE, ha='right')
for k, xx in enumerate(np.linspace(segs[1][0] + 0.35, R - 0.2, 14)):
    txt(xx, by + bh / 2, '?', size=7, color=GRAY_E, ha='center', weight='bold')

# zoom from the reviewed sliver to the three sets
sx0, sx1 = segs[0]
zy = 6.86
ax.add_patch(Polygon([(sx0, by), (sx1, by), (4.7, zy), (L, zy)], closed=True, fc=EXP_F, ec='none', alpha=0.6, zorder=1))
ax.plot([sx1, 4.7], [by, zy], color=EXP_D, lw=0.5, ls=(0, (2, 2)), zorder=2)
sets = [('Training', '4,711', '3,495', '1,216', L, 1.55), ('Validation', '590', '437', '153', L + 1.65, 1.15),
        ('Testing', '589', '437', '152', L + 2.9, 1.4)]
sy, sh = 6.14, 0.68
for nm, n, d1, d0, x, w in sets:
    test = nm == 'Testing'
    rbox(x, sy, w, sh, 'white', EXP_E, lw=1.6 if test else 0.8, z=2)
    txt(x + w / 2 - (0.12 if test else 0), sy + sh - 0.17, '%s: %s' % (nm, n), weight='bold', ha='center')
    txt(x + w / 2, sy + 0.30, 'Delirium %s' % d1, size=FN, ha='center')
    txt(x + w / 2, sy + 0.14, 'No delirium %s' % d0, size=FN, ha='center')
lock(L + 2.9 + 1.4 - 0.3, sy + sh - 0.27, 0.19)
txt(4.85, 7.0, 'How summaries were chosen for review', size=FN, weight='bold', color=INK, va='top')
txt(4.85, 6.82, '\u2022 Keyword screen: \u201cdelirium\u201d or\n   \u201cencephalopathy\u201d in the summary\n'
                '\u2022 A previously reviewed sample that\n   included summaries without them\n'
                '\u2022 Validation and testing sets: most\n   recent admissions; testing set held\n   out as the reference standard',
    size=FN, color=NOTE, va='top')

# ======================================================================= B
panel(5.82, 'B', 'Self-training assigns pseudo-labels to unreviewed summaries')

# 2 x 2 cycle
cw, ch = 1.52, 0.98
cx0, cx1 = L, L + cw + 0.42
ry1, ry0 = 4.42, 3.12
cells = [(cx0, ry1), (cx1, ry1), (cx1, ry0), (cx0, ry0)]
for (x, y) in cells:
    rbox(x, y, cw, ch, '#f7f7f7', GRAY_D, lw=0.6, z=1)
# 1 learn
x, y = cells[0]
table(x + 0.08, y + 0.5, 0.34, 0.33)
arrow((x + 0.47, y + 0.66), (x + 0.58, y + 0.66), lw=0.7, ms=6)
for k in (0.76, 1.04, 1.32):
    tree(x + k, y + 0.55, 0.19)
txt(x + cw / 2, y + 0.23, '1  Random forest learns from\n    labeled summaries (admission\n    data, key-term counts)', size=FN, ha='center')
# 2 predict
x, y = cells[1]
stack(x + 0.42, y + 0.47, 0.3, 0.38, n=3, fc='white')
txt(x + 0.57, y + 0.62, '?', size=11, weight='bold', color=RED, ha='center', zorder=10)
txt(x + 0.92, y + 0.66, 'p = 0.95', size=6.0, color=INK, ha='left')
txt(x + cw / 2, y + 0.26, '2  Predicts probability of\n    delirium for each unlabeled one', size=FN, ha='center')
# 3 threshold
x, y = cells[2]
gauge(x + cw / 2, y + 0.5, 0.32)
txt(x + cw / 2, y + 0.24, '3  Keeps only confident predictions\n    (≥ 90%; 60% to 80% also tested)', size=FN, ha='center')
# 4 pseudo-label
x, y = cells[3]
doc(x + 0.55, y + 0.47, 0.32, 0.4)
tag(x + 0.78, y + 0.5, 0.3)
txt(x + cw / 2, y + 0.24, '4  Adds them as pseudo-labels,\n    then retrains', size=FN, ha='center')
# cycle arrows
arrow((cx0 + cw + 0.04, ry1 + ch / 2), (cx1 - 0.04, ry1 + ch / 2))
arrow((cx1 + cw / 2, ry1 - 0.04), (cx1 + cw / 2, ry0 + ch + 0.04))
arrow((cx1 - 0.04, ry0 + ch / 2), (cx0 + cw + 0.04, ry0 + ch / 2))
arrow((cx0 + cw / 2, ry0 + ch + 0.04), (cx0 + cw / 2, ry1 - 0.04))
txt(L, 2.98, 'Steps 1 to 4 repeat until few or no new pseudo-labels are added.',
    size=5.9, color=NOTE, va='top')

# before / after bars (training data only)
bx, bw = 4.08, R - 4.08
txt(bx, 5.42, 'Training data', weight='bold')
txt(bx, 5.2, 'Before self-training: 153,088', size=FN, color=INK)
segs = hbar(bx, 4.84, bw, 0.22, [(4711, EXP_D, None), (148377, GRAY_F, None)])
for xx in np.linspace(segs[1][0] + 0.25, R - 0.15, 8):
    txt(xx, 4.95, '?', size=6.5, color=GRAY_E, ha='center', weight='bold')
arrow((bx + bw / 2, 4.75), (bx + bw / 2, 4.42), color=PSE_E, lw=1.1)
txt(bx + bw / 2 + 0.08, 4.585, 'self-training', size=FN, color=PSE_E, weight='bold')
txt(bx, 4.28, 'After self-training (90% threshold)', size=FN, color=INK)
segs = hbar(bx, 3.93, bw, 0.22, [(4711, EXP_D, None), (118997, PSE_D, None), (29380, 'white', '////')])
# legend for bars
ly = 3.72
for i, (fc, hatch, lab) in enumerate([(EXP_D, None, 'Expert labels: 4,711'),
                                      (GRAY_F, None, 'Unreviewed, no label: 148,377'),
                                      (PSE_D, None, 'Pseudo-labels: 118,997'),
                                      ('white', '////', 'Never labeled, excluded: 29,380')]):
    yy = ly - i * 0.16
    ax.add_patch(Rectangle((bx, yy - 0.055), 0.16, 0.11, fc=fc, ec=INK, lw=0.5, hatch=hatch, zorder=3))
    txt(bx + 0.23, yy, lab, size=FN)
txt(bx, 2.95, 'Used for training: 123,708 summaries\n(delirium incidence 2.9%)', size=FN, weight='bold', va='center')

# ======================================================================= C
panel(2.62, 'C', 'A language model learns to recognize delirium in the summary text')
mid = 1.42
# training label sets
lx, lw_ = L, 1.72
txt(lx, 2.2, 'Training labels (one set per model)', size=FN, weight='bold')
chips = [([EXP_D, PSE_D], 'Pseudo-labels: expert + panel B'),
         ([EXP_D], 'Strict: expert labels only'),
         ([EXP_D, GRAY_F], 'Liberal: unreviewed = no delirium'),
         ([ICD_D], 'ICD-based: diagnosis codes')]
for i, (cols, lab) in enumerate(chips):
    yy = 1.93 - i * 0.3
    rbox(lx, yy - 0.12, lw_ + 0.12, 0.24, 'white', GRAY_D, lw=0.6, rs=0.05)
    for j, c in enumerate(cols):
        ax.add_patch(Rectangle((lx + 0.07 + j * 0.1, yy - 0.06), 0.1, 0.12, fc=c, ec=INK, lw=0.4, zorder=3))
    txt(lx + 0.33, yy, lab, size=6.1)
txt(2.38, mid, '+', size=10, weight='bold', ha='center')
# summary with masked words
doc(2.52, mid - 0.4, 0.62, 0.82, lines=0)
for i, (w_, red) in enumerate([(0.42, False), (0.3, True), (0.44, False), (0.2, False), (0.38, True), (0.4, False)]):
    yy = mid + 0.24 - i * 0.1
    x0 = 2.6
    ax.plot([x0, x0 + w_], [yy, yy], color=GRAY_E, lw=0.7, zorder=4)
    if red:
        ax.add_patch(Rectangle((x0 + w_ * 0.45, yy - 0.03), 0.17, 0.06, fc='black', ec='none', zorder=5))
txt(2.83, mid - 0.5, 'Summary text with\n\u201cdelirium\u201d and\n\u201cencephalopathy\u201d\nremoved', size=5.9, ha='center', va='top', color=NOTE)
arrow((3.22, mid), (3.44, mid))
nnet(3.52, mid - 0.34, 1.0, 0.68)
txt(4.02, mid - 0.5, 'Clinical Longformer:\nlanguage model for\nclinical notes,\nfinetuned', size=5.9, ha='center', va='top', color=NOTE)
arrow((4.6, mid), (4.8, mid))
rbox(4.86, mid + 0.04, 0.6, 0.22, '#fdecea', RED, lw=0.6, rs=0.05)
txt(5.16, mid + 0.15, 'Delirium', size=6.0, ha='center', color=RED, weight='bold')
rbox(4.86, mid - 0.26, 0.6, 0.22, '#eef5ec', '#4c8b45', lw=0.6, rs=0.05)
txt(5.16, mid - 0.15, 'No delirium', size=6.0, ha='center', color='#3d7337', weight='bold')
# evaluation
ex, ew = 5.64, R - 5.64
ey0, ey1 = 0.6, 2.24
rbox(ex, ey0, ew, ey1 - ey0, EXP_F, EXP_E, lw=1.6, rs=0.06)
lock(ex + ew / 2 - 0.1, ey1 - 0.3, 0.2)
txt(ex + ew / 2, ey1 - 0.47, 'Testing set', weight='bold', ha='center')
txt(ex + ew / 2, ey1 - 0.62, '589 summaries;\nexpert labels are\nthe reference', size=6.1, ha='center', va='top')
txt(ex + ew / 2, ey0 + 0.1, 'Also compared:\nICD codes,\nword-embedding\nmodel', size=5.9, ha='center', va='bottom', color=NOTE)
arrow((5.5, mid), (ex - 0.02, mid))
txt(L, 0.3, 'Testing summaries are never used for training or self-training.', size=5.9, color=NOTE)

for e in EXTS:
    kw = dict(dpi=DPI) if e in ('tif', 'png') else {}
    if e == 'tif':
        kw['pil_kwargs'] = {'compression': 'tiff_lzw'}
    fig.savefig('%s.%s' % (OUT, e), **kw)
print('saved')
