"""Skill pack: press - Press a key.  A named key of an instrument panel gets pressed (and held, for a long press); no other key of the panel does.

The card only (standard library); the pack's parts are the other files of this folder (rua/skills/_base.py says which).
"""
from .._base import SkillPack

PACK = SkillPack(
    name='press',
    title='Press a key',
    does=(
        'A named key of an instrument panel gets pressed (and held, for a long press); no other key of the panel '
        'does.'),
    chemlab=("instrument panel input (gesture kind 'press')",),
    needs=('reach', 'fingertip_push'),
    primitives=('press', 'move'),
    # the success rule the model reads (rua.xh.facts.check_text fills in the judge's numbers); every sentence must be true of judge.py
    success=(
        "Success: the named key was pressed, by the panel's own rule for its kind, at some moment of the episode, "
        'and no other key of that panel was pressed during it (WRONG_KEY). A key that moves: its own travel reached '
        "{pk_frac:.0f} % AND the pressing end (${press_end}) was then "
        "within {pk_lat:g} mm of the key's centre line, measured across the press axis - pushing the key down from "
        'further off centre does not count. One half of a rocker switch: the rocker turned at least {pk_frac:.0f} % '
        "of the way from its middle to that position and ${rocker_face} covered at least half of that half "
        "when the rocker began to move (where the panel's model gives that half's rectangle; else the {pk_lat:g} mm "
        "rule). A touch zone (a key that does not move): the pressing end inside the zone's box (+- 2 mm in the "
        "panel's plane) and stopped on the face (from 2.5 mm short of it to 3 mm past it), and, where the key's link "
        'has a touch sensor, ${zone_touch}. A step that names several keys needs every one of them pressed '
        '(KEY_MISSED; their order is not checked). A long press (the step gives a hold time) needs the key kept '
        'pressed without a break for at least {pk_hold:.0f} % of that time (SHORT_PRESS). Otherwise NO_PRESS.'),
    codes=('NO_PRESS', 'WRONG_KEY', 'KEY_MISSED', 'SHORT_PRESS'),
    variants=(
        ('press tool', (
            'a held object of class press_tool pushes with its tip'), 'rua.episode.EpisodeBase._tool_end_w'),
    ),
    body_notes=(
        'The pressing end is the closed fingertips of the two-finger gripper (their face is larger than many keys) '
        "or a held press tool's tip; a body with a single fingertip would press with that."),
)
