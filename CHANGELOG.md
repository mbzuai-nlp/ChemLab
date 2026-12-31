# Changelog

Repair versions are listed here only; what a feature version brings stands under News in the [README](README.md).

## 2.0.3

**Instruments**

- Edinburgh FLS1000 (TCSPC): after some hours of lab time a measurement could run for ever, and the whole lab stopped answering. Mended; the counts are the same as before.
- Bruker minispec mq20: a measurement that used up its RF energy could run for ever, with the same effect on the lab. It now ends as failed with `RF_BUDGET_EXHAUSTED`.
- Anton Paar TRB tribometer: a back-and-forth or swinging run started after some days of lab time could stop with a program error. Mended.
- Rigaku MiniFlex 600: a sample with three or more crystalline phases was sometimes refused without a reason, about one mixture in six. Its rounded weight fractions added up to a little more than 1; the largest now gives way.
- Microtrac Turbiscan LAB: waiting for a long measurement took minutes of real time. The wait is several times shorter; the readings are the same.
- BUCHI Lyovapor L-250 Pro: the longer the freeze dryer had been switched on, the more slowly the lab answered. The dryer's part of every time step is about three times quicker now; the readings are the same.
- The tasks and their reference solutions are unchanged.

**Shell**

- A command in the agent's shell had a time limit but no memory limit: one run-away program could take all the memory of the machine. Now a program gets at most 2 GB, and one shell with all its programs at most 4 GB and 64 programs at a time. A program that asks for more gets "cannot allocate memory" from the kernel, and the shell and the lab go on. The three limits are settings (`CHEMLAB_SHELL_PROGRAM_MEM_MB`, `CHEMLAB_SHELL_MEM_MB`, `CHEMLAB_SHELL_PROGRAMS`; 0 = no limit), see "Limits" in `chemlab/README.md`. They need Linux.

**Tests**

- New tests for measurements started late in the lab's day, for the phases of a mixture, and for the memory limits of the shell.

## 2.0.2

**Sandbox**

- The agent's shell could start programs outside its list, such as Python, in a roundabout way, and could reach other programs of the same user. Both are closed. The shell now reaches its text tools and the lab, nothing else.

**Unknown samples**

- A look at a waste bottle and the messages of some instruments named what a vessel really holds. The lab now shows the label and what you put in.
- An entry in the waste log may name the vessel the waste came from.
- Results on tasks with an unknown sample may differ from those of 2.0.0 and 2.0.1. `CHEMLAB_NAME_CONTENTS=1` brings the old messages back.

**Tests**

- New tests for the closed ways out of the sandbox, and for whether the lab names an unknown sample.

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
