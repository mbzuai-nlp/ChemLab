"""The G1-D + Dex3-1's words in the skill packs' success rules and step facts (rua/skills/_terms.py), as host2 judges this body
(rua/host2/session.py, rua/host2/bodies.py G1D: the bridges listed in FRANKA_ASSUMPTIONS).  Every value must be true of what the
backend does for this body; None = no wording established from the code yet: the sentence that uses it is withheld.
Standard library only."""

TERMS = {
    # held: executor.held(obj) is bridged to "a hand of the body holds obj" (bodies.G1D.holding = Session.holding: thumb and one more
    # finger each pressing > HOLD_FINGER_N, nothing else carrying it) - the same rule as the state's 'holding' in the manual; the
    # scene's GraspAttach is keyed to the parked Franka and never attaches an item to this body
    "hold_model": "contact",
    # the read-out's 0.5 s hold: TwoHandSession._final -> adapter.hold = n physics steps with every target held
    "still_hold": "every joint target held",
    "pick_held": "held by a hand (one hand's 'holding' in the state names it)",
    "pick_readout_held": "is held: one hand's 'holding' in the state names it",
    "hand_holds_now": "A hand holds",
    "contact_hold": ("{cid} is held by contact alone: nothing in the scene attaches it to this body's hands. It counts as held while "
                     "one hand's 'holding' in the state names it (the holding rule of this body's manual)."),
    # PressWatch end point: session._press_end_env -> bodies.G1D.fingertip_w (the end of the finger's distal link, spec.TIP_IN_DISTAL)
    # of the hand / finger of the last press action; before any press, spec.fingertips[0] = index of the hand nearest the key.  bridges2 U9:
    # a held press tool's tip first (session._press_end_env -> RuaSession._tool_end_w).
    "press_end": ("the tip of a press tool a hand holds (the hand's 'holding' in the state names it: the tool's catalogue tip point "
                  "on its measured pose); else the tip of the pressing finger, i.e. the end of its distal link; the pressing finger "
                  "is that of the hand's last press action, before any press the index finger of the hand nearest the key"),
    # gestures._press_post rocker cover: a fixed rectangle (gestures.TIP_BLOCK_M, the panel model's fingertip face) around the end point
    "rocker_face": "the panel model's fixed fingertip face (its size is in the step's facts) centred on the pressing end",
    # panel_touch sensors bridged to the body's finger links (session._bridge_panel_touch, bodies.G1D.finger_link_paths)
    "zone_touch": "a finger link of this body touching it",
    "tip_face_line": ("The fingertip face the panel's rocker rule centres on the pressing end (a fixed size of the panel model, not "
                      "measured from this hand): %.1f x %.1f mm."),
    "press_tool_rule": ("While a hand holds a press tool (its 'holding' in the state names it), the press rule reads that tool's tip "
                        "(the catalogue's tip point on the tool's measured pose), not the fingertip."),
    # uncap judge: tcp_world = grasp point of the hand nearest the step's container (session._readout), _finger_width = that hand's
    # opening (bodies.G1D.opening = Session.opening, the state's opening_m)
    "cap_in_hand": ("held or gripped by a hand, or within 50 mm of the grasp point of the hand nearest the container and gripped by the thread rule or that hand's "
                    "opening (opening_m in the state) under 35 mm"),
    # bridges2 U2: caps.ScrewCap reads its arm through host2.session.CapHand (bodies.HandBody only): the hand nearest the
    # cap, its grasp point, its turn_angle about the container axis, "closed" = the body's grip rule (gripped) names the cap; the
    # cap gate reduces to the container's GraspAttach hold (off on host2); cap_hold carries a freed cap with that hand.  The live
    # numbers (window, unscrew / screw angles, rule rate) are added by host2.session.facts (host2.manual.cap_rule_lines)
    "thread_grip": ("The scene's thread model (ScrewCap) - grip, for this body: the rule reads one hand per cap, the hand whose grasp "
                    "point is nearest the cap's grasp point (kept while its grip on the cap lasts). Its grip on the cap starts in a step "
                    "of the rule in which this body's grip rule (the hand pressing on the cap with its thumb and one more digit) "
                    "begins to name the cap while that hand's grasp point is inside the rule's window around the cap's grasp point "
                    "(numbers below), and it lasts while the grip rule names the cap. Counted turn for this body: in each step of the "
                    "rule in which that grip is on in that step and in the step before, the hand's turn about the container's axis "
                    "since the step before (the twist of its rotation about that axis: tilting the hand adds nothing), less the "
                    "container's own turn about its axis, is added; nothing else stops the count for this body. A cap that comes off "
                    "the thread is carried by the scene's cap hold with the hand that grips it, following that hand's grasp point "
                    "and turn, until that grip ends; then it is let go where it is."),
    # syringe draw (rua/isaac/syringe_rua.py): reads inner._ee_now() (the Franka's hand) and sess.closed_cmd, which TwoHandSession
    # does not keep during the episode - what this body's pull would count as is not established: withheld
    "syringe_off_disc": None,
    "valve_block_tail": ".",
    "fingers_open": None,                   # the hands' openings are in the body's own manual
    "valve_turns": "The scene has no shortcut for these parts: the part turns only as far as the hand physically turns it.",
    # 12-19 (park the Franka): the hand words of the step facts written by rua/isaac (step_facts hand / wrist lines, the tool
    # episodes *_rua.py): the Franka's TCP, fingers, finger pads, fingertips and wrist joint, the points the scene's hold, pinch and
    # grip-point rules are written for.  For this body no wording of those rules is established from the code (GraspAttach is off
    # on host2, the tool / plug / syringe rules read the Franka's hand): the sentences are withheld.
    "w_tcp": None,
    "w_fingers": None,
    "w_finger_pads": None,
    "w_pads": None,
    "w_fingertips": None,
    "w_fingertip": None,
    "w_wrist": None,
}
