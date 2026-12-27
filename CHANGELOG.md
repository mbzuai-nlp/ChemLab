# Changelog

Repair versions are listed here only; what a feature version brings stands under News in the [README](README.md).

## 2.0.1

**Instruments**

- Agilent 8697 headspace sampler: when an injection was refused, for example with the lid open, the sampler lost its state and every later reading failed. It now logs the failed injection and goes on working. A sequence with a failed injection ends as failed, no longer as completed.
- Agilent 8890B gas chromatograph: a measurement with the flame detector exactly at its ignition minimum of 150 °C is refused with a message. It used to stop with a program error.
- Opentrons Flex: wells given in a wrong form for a quick transfer are refused with a message. They used to stop the program with an error.

**Tasks**

- 34 tasks are mended. In some, the text did not say everything the test asked for; now it does. In others, the test counted only one of several right ways to get or note a result; now it counts the others too.
- Five kinds of these tasks ask for a note on a refused start (`ti02`, `ti04`, `ti06`, `ec02`, `ec06`). The note must name a code the instrument really gave; if nothing was refused, none is needed.
- The tensile task (`me02_tensile_modulus`) gave a wrong size of the specimen and therefore expected a wrong modulus. Both are right now.
- Results on these tasks are not directly comparable with those of 2.0.0. The tables in the README and on the results page were measured on 2.0.0.

**Texts**

- The results page named the wrong figure for the L4 experiments.

**Tests**

- Two test files in `chemlab/tests_world` did not start the way the README says. They do now.
