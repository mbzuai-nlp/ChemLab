"""Camera pictures for the model (the trained model must see).  The simulator does not render: it exports the stage's
visible geometry once (export.py), reports where every rigid body is (poses.py, route /rua/vision/poses), and a separate small
program on a card ray-casts the pictures (raycast.py; Warp, no ray-tracing hardware needed).  Low fidelity on purpose: flat
material colours, no textures, no shadows.  A renderer fault can never stop a simulator."""
