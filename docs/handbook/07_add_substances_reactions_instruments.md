# Add substances, reactions and instruments

**English** · [中文](07_add_substances_reactions_instruments_zh.md) · [Map of the handbook](README.md)

Goal of this page: a substance, a reaction and an instrument of your own work in the lab.

*You need: a clone with the instruments' data ([page 1](01_first_ten_minutes.md)), Linux, no graphics card. [Page 6](06_write_a_task.md) helps but is not required.*

The library has 305 substances, 115 reactions and 203 instruments. Sooner or later one is missing. This page adds one of each: citric acid, the fizz of an effervescent tablet, and a thermometer. Everything stays in one folder of your own, [`examples/my_lab/`](examples/my_lab/); the package is not changed. At the end stands a [recipe for your own](#your-own-addition).

## See it work

Go on in the folder `ChemLab/chemlab`, with the environment active; all commands of this page are given there. The first line names the folder with the additions, and every command of the package then knows them. Water goes onto a dry powder of citric acid and sodium bicarbonate, on the balance:

```bash
export CHEMLAB_ADDITIONS=$PWD/../docs/handbook/examples/my_lab
PYTHONPATH=. python $CHEMLAB_ADDITIONS/try_additions.py $CHEMLAB_ADDITIONS/scripts/fizz.sh
```

```text
...
ok: pipetted 10 mL from water into powder (t = 224.0 s, took 20 s)
ok: mt_xpr204e doors closed
234.0 s   26.8619 g
264.0 s   26.771 g
294.0 s   26.7304 g
324.0 s   26.7123 g
354.0 s   26.7043 g
384.0 s   26.7007 g
414.0 s   26.6991 g
```

The vial gets lighter: carbon dioxide leaves it. Neither the acid nor this reaction is in the library.

## 1. A substance

First look whether the library has it already, without our additions:

```bash
env -u CHEMLAB_ADDITIONS python -c "from chemlab.world import substances as S; print([s for s in ('water', 'sodium_bicarbonate', 'citric_acid') if S.known(s)])"
```

```text
['water', 'sodium_bicarbonate']
```

A substance has two records. The first says what it is ([`data/substances.json`](examples/my_lab/data/substances.json), shortened):

```json
"citric_acid": {
 "name_zh": "柠檬酸", "formula": "C6H8O7", "cas": "77-92-9",
 "molar_mass_kg_mol": 0.192123, "phase": "solid", "density_kg_m3": 1665.0,
 "source": "... density: PubChem CID 311, Density, HSDB: '1.665 g/cu cm at 20 °C' (CRC Handbook ...)",
 "ghs": {"hazard_codes": ["H319", "H335"], ...},
 "storage_class": "general"
}
```

The second says how it behaves ([`data/material_properties.json`](examples/my_lab/data/material_properties.json)), here its solubility in water, as pairs of temperature (K) and kilograms per kilogram of water:

```json
"water_solubility_kg_per_kg": {
 "value": [[283.15, 1.174], [293.15, 1.451], [303.15, 1.801], ...],
 "source": "PubChem CID 311, Solubility, HSDB: '54.0% w/w at 10 °C; 59.2% at 20 °C; ...' (The Merck Index, 2013, p. 416)"
}
```

`name_zh` is the Chinese name; the library keeps one for every substance. All units are SI: kilograms, kelvin, cubic metres. What you need depends on what the substance does:

| It should | Give |
|---|---|
| stand in a vessel and be weighed | `formula`, `molar_mass_kg_mol`, `phase` (at 25 °C), `density_kg_m3` |
| dissolve | `water_solubility_kg_per_kg`. Without it, a solid stays undissolved in water, and then it does not react there either |
| melt | `melting_point_K` |
| evaporate, boil, be distilled | `boiling_point_K`, `dhvap_J_mol` (heat of vaporisation) |
| move between water and an organic liquid | `logP` (how much it prefers the organic one); for acids and bases also `acid_base` and `pKa` (the pH at which half of it has given off its acid proton) |
| be stored and handled safely | `ghs` (the hazard codes of the worldwide labelling system GHS, such as H319, irritates the eyes), `storage_class` |

**Unknown is `null`, never a guess.** We found no density for water-free sodium citrate, so its record says `null` and why. Every number has a source that somebody else can open.

## 2. A reaction

One mole of citric acid reacts with three moles of sodium bicarbonate and gives off three moles of carbon dioxide ([`data/reactions.json`](examples/my_lab/data/reactions.json), shortened):

```json
"citric_acid_bicarbonate_fizz": {
 "equation": "C6H8O7(aq) + 3 NaHCO3(aq) -> Na3C6H5O7(aq) + 3 CO2(g) + 3 H2O",
 "reactants": {"citric_acid": 1, "sodium_bicarbonate": 3},
 "products": {"trisodium_citrate": 1, "carbon_dioxide": 3, "water": 3},
 "conditions": {"temperature_K": [273.15, 373.15], "requires_stirring": false, "catalyst": null, "phase": "aqueous"},
 "rate": {"level": 2, "time_constant_s": 30.0, "reference_temperature_K": 298.15, "q10": 2.0, "max_conversion": null},
 "enthalpy_J_per_mol": null,
 "sources": [{"item": "time constant 30 s at 25 °C, ...", "evidence": "assumption", "reference": "not measured: ..."}, ...]
}
```

Nobody calls a reaction. It starts by itself in every vessel that holds all reactants under the right conditions, and runs with the lab clock. Only what is dissolved takes part, so the dry powder can wait for years.

**The rate law** says how fast. There are five kinds; choose by what you know:

| `level` | Kind | Give | Take it when |
|:--:|---|---|---|
| 1 | even, done after a fixed time | `duration_s` | it is practically instant, like acid and lye |
| 2 | fast at first, then slower: each time constant uses up 63 % of what is left | `time_constant_s` at `reference_temperature_K`; `q10` = how many times faster per 10 °C | you know about how long it takes |
| 3 | the same, or with two partners, from a measured rate (Arrhenius law) | `order`, `A`, `Ea_J_mol` | a paper gives rate and activation energy |
| 4 | driven by light | `quantum_yield`, `absorber`, `wavelength_band_m`, ... | photochemistry |
| 5 | driven by current | `n_electrons`, `faradaic_efficiency`, ... | electrolysis |

Ours is level 2, and the 30 s are an assumption, written down as one. If the reaction stops before everything is used up (an equilibrium), give `max_conversion` (a share) or `equilibrium_constant`.

**Does the picture above fit?** The lab is at 22 °C, so the time constant is 30 s × 2^0.3 = 37 s. In 30 s, 44 % of the rest should remain. From the balance, with 26.698 g as the final weight: 0.164 g, 0.073 g, 0.032 g, 0.014 g. Each is 44 % of the one before.

### Prove it

```bash
PYTHONPATH=. python $CHEMLAB_ADDITIONS/test_additions.py
```

```text
.............
----------------------------------------------------------------------
Ran 13 tests in ...

OK
```

Four of these tests are the library's own ([`test_mass_balance.py`](../../chemlab/tests_world/test_mass_balance.py)), run again with your additions in place: atoms and masses must balance in every reaction, on paper and in a vessel. The others ask what the chemistry says: 0.30 g of citric acid releases 0.206 g of gas, and the balance shows exactly that much less; at 35 °C it runs twice as fast; too little bicarbonate stops it early; dry powder does nothing.

See a test catch a mistake. Write 2 instead of 3 bicarbonates into `data/reactions.json` and run it again. Four tests fail; the last of them says it most clearly:

```text
...
FAIL: test_every_template_balances (test_mass_balance.Templates.test_every_template_balances)
...
First list contains 2 additional elements.
First extra element 0:
('citric_acid_bicarbonate_fizz', 'mass', 0.360137, 0.44414000000000003)
```

360 g would turn into 444 g. Put the 3 back.

The library's own balance test alone, for your reactions too: `(cd tests_world && python -m unittest test_mass_balance.Templates)`.

**Limits.** Heat is booked only if `enthalpy_J_per_mol` is given, and it warms the vessel only in the calorimeters. The pressure in a plain closed vial is not worked out: with `scripts/closed_vial.sh` the gas stays in the capped vial and nothing happens. A real vial could burst: with `CHEMLAB_STRICT_PHYSICS=gas` in front of the command the pressure is worked out, about 7 bar here, and it is an accident. Never close a vessel that gives off gas.

## 3. An instrument

A thermometer on a stand: a probe hangs into an open vessel, a display shows the temperature. It is invented for this page; no maker's device is meant.

```bash
PYTHONPATH=. python $CHEMLAB_ADDITIONS/try_additions.py $CHEMLAB_ADDITIONS/scripts/temperature.sh
```

```text
dip_thermometer - Dip thermometer on a stand (ChemLab handbook example)
...
state (2)   chemlab read dip_thermometer [SLOT ...]
  display.temperature_k  NUM(K, 223.15..573.15)|null
  power.enabled          BOOL  writable (chemlab write, or power.set)

class-level verbs   chemlab run dip_thermometer VERB ...
  on               switch it on
  off              switch it off
  measure          wait until the display stands still (at most 2 min) and give the temperature
...
ok: dip_thermometer is on
22.3 °C (stable after 5 s)
...
ok: placed warm_water at dip_thermometer:under_probe; warm_water is open (t = 197.0 s, took 15 s)
57.4 °C (stable after 25 s)
```

`describe`, `read`, the refusals and the record of every call came for free. Four files make the device, and a fifth, short one announces it:

```mermaid
flowchart LR
  A["agent: chemlab run ... measure"] --> C["commands.py<br/>its own commands"]
  C --> R["runtime.py<br/>how the device behaves"]
  K["asset.contract.json<br/>what may be asked and seen"] -.-> C
  K -.-> R
  W["the vessel under the probe"] --> B["bridge.py<br/>its touch with the world"] --> R
```

**The contract** ([`asset.contract.json`](examples/my_lab/dip_thermometer/asset.contract.json)) comes first. It lists the parts, the states and the capabilities (what the device can be told to do), each with unit and range. The most important word in it is `visibility`:

| State | `visibility` | |
|---|---|---|
| `power.enabled` | `agent` | on or off |
| `display.temperature_k` | `agent` | what the display shows, in steps of 0.1 K |
| `probe.temperature_k` | `evaluator` | the true temperature. A checker may read it, the agent never |

Long, but mechanical: copy ours and change it. The names of the text fields end in `_zh` because the library's contracts are written in Chinese; the text itself may be in any language. The validator tells you what is missing:

```bash
python ../skills/chemistry-lab-assets/scripts/asset_tool.py validate $CHEMLAB_ADDITIONS/dip_thermometer/asset.contract.json \
    --asset-root $CHEMLAB_ADDITIONS/dip_thermometer --check-files
```

```text
{
  "valid": true,
  "contract": ".../dip_thermometer/asset.contract.json",
  "errors": [],
  ...
```

It checks the form of the contract, not whether the device works.

**The runtime** ([`runtime.py`](examples/my_lab/dip_thermometer/runtime.py), 94 lines) is the behaviour. Its core are two methods:

```python
def step(self, dt_s):
    """The lab clock moved on by dt_s."""
    tau = TAU_LIQUID_S if self.in_liquid else TAU_AIR_S
    self.probe_K += (self.medium_K - self.probe_K) * (1.0 - math.exp(-dt_s / tau))

def values(self):
    shown = round(self.probe_K - 273.15 + OFFSET_K, 1) + 273.15
    return {'power.enabled': self.powered, 'display.temperature_k': shown if self.powered else None, 'probe.temperature_k': self.probe_K}
```

The probe needs time, the display has steps, and this copy reads 0.3 K too high, as real ones do. A model that shows the truth at once would teach an agent the wrong habits. The rest of the file, the class `Session`, answers `describe`, `read`, `invoke` and `write` in the common form; copy it.

**The bridge** ([`bridge.py`](examples/my_lab/dip_thermometer/bridge.py), 18 lines) ties it to the vessels. It opens a place, `dip_thermometer:under_probe`, refuses a capped vessel, and before every step of the clock tells the device what its probe hangs in. Without a bridge the device works, but it never meets your samples.

**The commands** ([`commands.py`](examples/my_lab/dip_thermometer/commands.py), 34 lines) are the words an agent types. `measure` waits until the display stands still. Without this file, `chemlab call dip_thermometer power.set --enabled true` and `chemlab read dip_thermometer` still work.

A fifth file, [`instrument.json`](examples/my_lab/dip_thermometer/instrument.json), tells the lab how to build the device:

```json
{
 "name": "Dip thermometer on a stand", "brand": "ChemLab handbook", "model": "example", "domain": "example",
 "recipe": {"module": "dip_thermometer.runtime", "cls": "DipThermometerRuntime", "instance_in_ctor": true, "advance": "step_dt"},
 "adapter": "dip_thermometer.commands:DipThermometerCommands",
 "bridge": "dip_thermometer.bridge:DipThermometerBridge",
 "station": "bench"
}
```

`recipe` says how to start the runtime and how to pass it the time. The name of the folder is the device's id. With `CHEMLAB_ADDITIONS` set, it stands beside the library's own:

```bash
python -m chemlab.gserve --only mt_xpr204e dip_thermometer --run 'chemlab run dip_thermometer on; chemlab run dip_thermometer measure'
```

```text
lab: 2 instruments, t = 150.0 s simulated, ready in ... s (run dir ...)
ok: dip_thermometer is on
22.3 °C (stable after 5 s)
```

In a task: `'lab_config': lambda: C.world_config(['mt_xpr204e', 'dip_thermometer'])`.

### Prove it

The tests of the thermometer are in the same `test_additions.py`: the contract is valid; after one time constant the probe has gone 63 % of the way; in the lab the display is within 0.5 °C of the truth; a capped vial is refused; the true temperature is hidden from the agent.

A real device is connected through the same contract; see [Connect your instrument](../connect_your_instrument.md). A 3D model for the robot is a separate step, see [page 8](08_robots.md) and [the instruments page](../instruments.md).

## Your own addition

1. Copy `my_lab` to a folder of your own and name it: `export CHEMLAB_ADDITIONS=/path/to/my_lab`.
2. **A substance.** In `data/substances.json`, copy the record `citric_acid`, give the copy a new name (small letters and underscores, as `tartaric_acid`), and replace every value and its source. In `data/material_properties.json`, the same name again, with what the table in [section 1](#1-a-substance) asks for.
3. **A reaction.** In `data/reactions.json`, copy the record, rename it, and replace the equation, the amounts and the rate. Each substance in it stands in the library or in your file.
4. **An instrument.** Copy the folder `dip_thermometer`; the new folder's name is the new id. Put it into the files as well: `grep -rl dip_thermometer my_thing | xargs sed -i 's/dip_thermometer/my_thing/g'`. Then change contract, runtime, bridge and commands, in this order.
5. Look whether the package finds it all: `python -m chemlab.additions`. A mistake in the folder is named here, for example a reaction with a substance that nobody knows.
6. Try it. A substance: put it into `POWDER` at the top of `try_additions.py` and write a script like `scripts/fizz.sh`. An instrument: `python -m chemlab.gserve --only my_thing --run 'chemlab describe my_thing'`.
7. Prove it: change the tests in `test_additions.py` to your numbers. The four of the library run over your reactions without a change.

```text
/path/to/my_lab
  task files     l4_two_bottles
  substances     citric_acid, disodium_tartrate, tartaric_acid, trisodium_citrate
  properties of  citric_acid, disodium_tartrate, tartaric_acid, trisodium_citrate
  reactions      citric_acid_bicarbonate_fizz, tartaric_fizz
  instruments    dip_thermometer, my_thing
```

This is point 5 after we had done points 2 to 4 with tartaric acid. What you do not need of ours, delete.

## Outside or inside the package

**Outside** (this page). `CHEMLAB_ADDITIONS` names your folder, or several with a colon between them, and every command knows what is in them. A `git pull` never collides with your files. A name that the library has already, with other values, is an error, so you cannot change the library by accident.

**Inside**, if you want to contribute. These files are touched:

| | File |
|---|---|
| substance | `assets/reactions/substances.json` and `assets/reactions/material_properties.json` (add to both) |
| reaction | a new file `assets/reactions/world_template_patches_<yours>.json`: `{"add": {"<id>": {"set": { the record }}}}`. It is found by its name |
| contract | a new folder `assets/<yours>/asset.contract.json`, found by itself |
| runtime | a new file in `scripts/asset_runtime/`, and its recipe in `chemlab/configs/host_recipes.json` under `RECIPES` |
| in the default lab | an entry in `chemlab/configs/all203.json`, a place in `STATIONS` in `chemlab/chemlab/world/layout.py` (without it, the device gets a room of its own) |
| bridge | a new file `chemlab/chemlab/world/bridges_<yours>.py` that ends with `BRIDGES['<id>'] = YourBridge` |
| commands | your adapter, named in the entry; or a place in one of the 30 classes, see [COMPILE_GUIDE.md](../../chemlab/COMPILE_GUIDE.md) |

`assets/` is a download, not part of git: keep a copy of what you change there. Then run the library's tests:

```bash
python -m unittest tests/test_substances_storage.py          # in the top folder: form, hazard and storage data
cd chemlab/tests_world
python -m unittest test_mass_balance.Templates test_mass_balance.KineticsSteps test_plugins_load
```

Each takes a second and ends with `OK`.

→ [Robots](08_robots.md)
