# The asset contract, version 1.0.0

[中文](contract.md)

A contract describes one instrument in one configuration, as UTF-8 JSON, best in `assets/<asset_type_id>/asset.contract.json`. Blender
scenes, collision shapes, programs and evidence are linked through `artifacts`. File paths are relative to the asset's folder and may not
lead out of it, neither with `..` nor through a link. Keep old versions outside the scanned folder: among the active ones an `asset_type_id`
stands once.

| Field | Meaning and rules |
| --- | --- |
| schema_version | version of the contract's structure, now 1.0.0 |
| asset_type_id | lasting name of the model and configuration, such as agilent_7890b_ssl_fid; not the name of an instance, a file or a scene object |
| asset_version | version of this asset, major.minor.patch. Units, the meaning of arguments and bindings never change silently |
| name_zh, category, asset_kind | name, category (open list), and instrument / passive / tool / robot / accessory |
| coverage | full: every working component is listed; subset: a stated part; scaffold: a first description, not implemented |
| coordinate_system | metres and radians. status=defined: known coordinates; assumed: a convention not yet checked; not_applicable: no geometry, model binding or port in space, then handedness, up axis and frame are null |
| artifacts | artifact_id to path, format, available/planned and an optional SHA-256. Formats: blend, usd, urdf, glb, py, json or another real one |
| sources | source_id to the kind of document, a reference one can open, the place in it (page, figure, entry point, measurement) and what it shows |
| components | component_id to function, physical meaning, parent, geometry, physical properties and capabilities. The parent is the assembly tree only; flows, circuits and data go through ports and mechanisms |
| state_slots | lasting state path to type, unit, origin, visibility, access, sampling and binding |
| capabilities | capability_id to input, output, what it acts on, preconditions, changes of state and model, how it runs, and its verification |
| model_bindings | which joint, pose, material, visibility or screen shows a component or state; who is the authority, and in which direction it is synchronised |
| ports | ports with component, medium, direction, frame and what may be connected. What is connected is state of the world, not of the contract |
| mechanisms | the physical or chemical mechanisms to simulate: states, equations, parameters, how far they are implemented and where they hold. Empty for a plain structure |
| limitations | known approximations and what is unfinished |
| extensions | extra fields under a name with a dot, such as chemistry_lab.reaction_model; no private meanings in the standard fields |

Ids begin with a small letter and may hold digits, underscores and paths with dots. A component's id is lasting within its type; instances
are told apart by instance_id. When a model is renamed, change only the selector or target. For exchangeable parts, describe the result with
compatible interfaces and relations; do not turn one part into another by changing what its id means.

A physical property holds value, unit, meaning_zh, evidence, source_ids and uncertainty. With evidence `unknown` the value is usually null. A
photograph supports a visible shape or position, not a flow, heat capacity, friction, inertia, accuracy or response. Mark estimates and
assumed parameters as such and say which layer of the model uses them. A described equation is not a solver.

| Field of a state slot | Rule |
| --- | --- |
| value_schema | structure and type of the value. A number is never true/false; a list says what its elements are; complex data name their fields and axes |
| unit | SI; "1" for counts, fractions and flags. Another unit needs an explicit conversion |
| reference_conditions | for a gas flow: actual, standard or reference state with temperature and pressure; for a pressure: absolute or gauge; for joints and vectors: the frame. Else null |
| origin | setpoint, process_truth, sensor, derived, scene. An ideal temperature without a noise model is not a sensor reading |
| visibility | agent, debug, evaluator. process_truth takes one of the last two. An idealised reading for the agent is a model of its own with its source |
| access | read_only, read_write, internal. Access and visibility are two things |
| read_binding | where the value really comes from: backend, artifact_id, accessor; null when not implemented. The accessor is a description to review; the checker never runs it |
| write_via | a read_write slot names capability_id, argument and fixed arguments; that capability's preconditions, unit, errors and rights hold |
| sampling | instant, interval_mean, integral, series or static, and the time domain simulation / wall / none. Say what the window of a mean, integral or series is |

Inputs and outputs use a portable part of JSON Schema. The input of a capability is an object: `properties` defines the arguments, `required`
the necessary ones, `additionalProperties=false` refuses unknown ones. Usable: type, enum, const, minimum, maximum, exclusiveMinimum,
exclusiveMaximum, items, minItems, maxItems, properties, required, additionalProperties, anyOf and local references; the tool's messages say
what it can check. Every number that is given in carries `x-unit`, a flow also `x-reference-conditions`. `description` explains the
argument; write `default` only when the adapter really uses it. Units of outputs stand in `x-unit` or in the state slot; never leave a list
of numbers without a unit for the caller to guess.

| Field of a capability | Rule |
| --- | --- |
| kind | query, device_command, robot_skill, simulation, analysis, configuration. Keep the initial set-up apart from what is changed while running |
| visibility | whether the capability and its reply are for the agent, debug or the evaluator. An agent's capability never puts out a restricted slot |
| availability | declared: only designed; implemented: there is a function to call; unsupported: said not to exist |
| implementation | process, scene, robot, hardware and host, each absent, declared, implemented, verified or not_applicable. No single tick for all layers |
| binding | backend, file, real entry point and an example call to review. A reference, not run by the contract; usually null for declared/unsupported |
| preconditions | description, slots, the check itself and enforced_by. A check that is not implemented is not_enforced, not a maker's interlock |
| state_effects | for each change state_id, meaning and immediate / on_step / on_completion / external. An empty list when nothing changes |
| observes | the slots the capability really returns or uses to tell that it is done; the same as in output_schema |
| model_effects | none, direct, coupled or host_required, with the visible change or why there is none. With none, binding_ids is empty |
| execution | synchronous or not, time domain, what counts as done, time limit, cancelling, retrying, exclusive resources, and what a partial failure means |
| errors | lasting codes, their physical or practical meaning, and none / partial / unknown side effects |
| example_arguments | at least one set that fits the input's structure and ranges; an example is not a test that ran |
| verification | id, layer, result, method, environment, time, evidence file and note. A passed check makes its own layer verified, no other |

Use the common names again where they mean the same: power.set, thermal.set_temperature, acquisition.start, acquisition.stop,
sample.aspirate. A field of its own may have its own names, such as chromatography.* or electrochemistry.*. Same name only for the same
meaning and unit: a split by mass fraction stays a fraction and is not dressed up as an uncalibrated volume_uL. When tools, consumables and
robots move material, the host records giver, taker, amount, unit and transaction id and handles a partial transfer as declared; a failed call
does not mean that the sample is back where it was.

`sync_status=unbound` goes with direction=none and authority=none: the geometry may exist without synchronisation. process_to_scene,
scene_to_process and host_to_both have process, scene and host as the authority. A door that is opened in the scene only moves a joint and
stays unbound. Animation and contact are verified separately; a URDF or a collision shape is not a contact test.

Versions: a corrected text or another change without effect on behaviour raises patch; a new optional capability raises minor; removing,
renaming, or changing a unit, an argument or an error raises major. schema_version is about the structure, asset_version about the asset; an
instance's log records both and the versions of program and geometry. The state of an instance is never written back into the contract.

The static tool checks types, fields, references, examples, some of the logic and, if asked, files and hashes. It runs no accessor, imports no
driver, does not look for Blender targets and says nothing about physical truth. Before a capability is published as implemented or
verified, check the real call and what it really returns; a correct name for an object that does not exist is a failure too.
