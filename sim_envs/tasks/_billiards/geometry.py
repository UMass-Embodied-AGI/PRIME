"""Billiards table and ball dimensions, matching the assets. Table frame: origin at the centre of the bed, +X along
the long side."""
from __future__ import annotations

import math

import numpy as np

BALL_DIAMETER = 0.030
BALL_RADIUS = BALL_DIAMETER/2
POCKET_MOUTH = 1.8*BALL_DIAMETER

HALF_X = 0.30
HALF_Y = 0.175
CUSHION_WIDTH = 0.03
BED_HEIGHT = 0.06        # bed top above the tabletop
# A ball centre this far above the tabletop or lower has dropped below the bed.
POCKET_REGION_TOP = BED_HEIGHT-0.02
# Round pockets: angled jaws (cushion facings) narrowing from the mouth to a throat at the cushion back line, then a
# round hole in the rail through the throat ends. Facing angles after WPA pool-table specs.
CORNER_FACING_DEG = 142.0   # angle between the cushion nose line and the jaw face, inside the cushion
SIDE_FACING_DEG = 104.0
CORNER_POCKET_RADIUS = 0.026
SIDE_POCKET_RADIUS = 0.022

# Table pose in the robot base frame: centre on the tabletop in front of the robot, long side along base y.
TABLE_POSITION = (0.47, 0.0)
TABLE_YAW = math.pi/2


def _jaw(nose, along, outward, facing):
    """A jaw's nose point and its back point on the cushion back line (the jaw face runs between them)."""
    theta = math.radians(180.0-facing)
    nose, along, outward = (np.asarray(v, float) for v in (nose, along, outward))
    return nose, nose+along*CUSHION_WIDTH/math.tan(theta)+outward*CUSHION_WIDTH


def _outline(jaws, outward, radius, arc_steps=48):
    """A pocket's closed XY outline as the table asset builds it: nose 1, jaw back 1, the arc of the round hole (the
    long way round through the outward side), jaw back 2, nose 2."""
    (n1, b1), (n2, b2) = jaws
    mid, half = (b1+b2)/2, np.linalg.norm(b2-b1)/2
    if radius < half:
        raise ValueError(f"pocket radius {radius} smaller than half the throat {half}")
    centre = mid+outward*math.sqrt(radius*radius-half*half)
    a1 = math.atan2(*(b1-centre)[::-1])
    a2 = math.atan2(*(b2-centre)[::-1])
    ao = math.atan2(outward[1], outward[0])
    span = (a2-a1) % (2*math.pi)
    if not ((ao-a1) % (2*math.pi)) < span:
        span = span-2*math.pi   # clockwise instead
    arc = [centre+radius*np.array([math.cos(a), math.sin(a)]) for a in np.linspace(a1, a1+span, arc_steps)]
    return [n1, *arc, n2]


def _pocket_outlines():
    """Pocket name -> outline: corners c<x sign><y sign> (p/n), sides s<y sign>."""
    hx, hy, cut, w2 = HALF_X, HALF_Y, POCKET_MOUTH/math.sqrt(2.0), POCKET_MOUTH/2
    outlines = {}
    for sx in (-1, 1):
        for sy in (-1, 1):
            jaws = [_jaw((sx*(hx-cut), sy*hy), (sx, 0), (0, sy), CORNER_FACING_DEG),
                    _jaw((sx*hx, sy*(hy-cut)), (0, sy), (sx, 0), CORNER_FACING_DEG)]
            name = f"c{'p' if sx > 0 else 'n'}{'p' if sy > 0 else 'n'}"
            outlines[name] = _outline(jaws, np.array([sx, sy])/math.sqrt(2.0), CORNER_POCKET_RADIUS)
    for sy in (-1, 1):
        jaws = [_jaw((-w2, sy*hy), (1, 0), (0, sy), SIDE_FACING_DEG),
                _jaw((w2, sy*hy), (-1, 0), (0, sy), SIDE_FACING_DEG)]
        outlines[f"s{'p' if sy > 0 else 'n'}"] = _outline(jaws, np.array([0.0, float(sy)]), SIDE_POCKET_RADIUS)
    return outlines


def _pocket_holes():
    """Pocket name -> (x0, x1, y0, y1): XY bounding box of the pocket's hole, table frame. The bed ends at the mouth
    line, so a ball centre inside this box and below POCKET_REGION_TOP has dropped through that pocket."""
    holes = {}
    for name, outline in _pocket_outlines().items():
        points = np.asarray(outline)
        holes[name] = (float(points[:, 0].min()), float(points[:, 0].max()),
                       float(points[:, 1].min()), float(points[:, 1].max()))
    return holes


POCKET_HOLES = _pocket_holes()
