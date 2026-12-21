"""Shared football dimensions in simulation metres.

The playing area is 1.5x V1's area, with the FIFA-recommended 105:68 aspect.
Markings use the same uniform scale as the regulation pitch. Robot-sized
goals, ball, boards and spectators intentionally retain their original size.
"""
from math import sqrt

V1_LENGTH, V1_WIDTH = 3.12, 2.0
AREA_SCALE = 1.5
REFERENCE_LENGTH, REFERENCE_WIDTH = 105., 68.
REFERENCE_GOAL_WIDTH = 7.32
PITCH_SCALE = sqrt(V1_LENGTH * V1_WIDTH * AREA_SCALE /
                   (REFERENCE_LENGTH * REFERENCE_WIDTH))
LENGTH = REFERENCE_LENGTH * PITCH_SCALE
WIDTH = REFERENCE_WIDTH * PITCH_SCALE
END, SIDE = LENGTH / 2, WIDTH / 2

BOX_DEPTH = 16.5 * PITCH_SCALE
BOX_HALF_WIDTH = (REFERENCE_GOAL_WIDTH / 2 + 16.5) * PITCH_SCALE
BOX_X, BOX_Y = END - BOX_DEPTH, BOX_HALF_WIDTH
GOAL_AREA_DEPTH = 5.5 * PITCH_SCALE
GOAL_AREA_HALF_WIDTH = (REFERENCE_GOAL_WIDTH / 2 + 5.5) * PITCH_SCALE
PENALTY_SPOT = 11. * PITCH_SCALE
CIRCLE_RADIUS = 9.15 * PITCH_SCALE
CORNER_RADIUS = PITCH_SCALE
