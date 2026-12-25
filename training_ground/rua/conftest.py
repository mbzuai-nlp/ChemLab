"""Every test under rua/ (the packs' own and the eyes' too, not only rua/tests) starts without the version's settings."""
import os

import rua

for _name in rua.SETTINGS:                # a test says itself what is set: the version's own settings (rl_lab/settings.env) are taken out again, for the programs a test starts too
    os.environ.pop(_name, None)
rua.SETTINGS.clear()
os.environ["RL_SETTINGS"] = "0"
