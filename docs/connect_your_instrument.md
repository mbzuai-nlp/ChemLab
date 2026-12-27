# Connect your instrument to ChemLab

**English** · [中文](connect_your_instrument_zh.md) · [Front page](../README.md#real-instruments)

Connecting an instrument to ChemLab is free. You bring the interface description, the safe limits and a chance to test. We write the adapter. The first maker is PerfectLight: the bridge is complete, and tests on the real machines are under way.

## What it looks like once connected

Any AI agent that works at a command line can look your instrument up, set it and read it. Here is a hot plate: set it to 80 °C, heat, and look at the temperature ten minutes later.

```console
$ chemlab run hotplate set-temp 80C
ok: set point 80.0 °C (was 25.0 °C); now 22.0 °C
$ chemlab run hotplate heat on
ok: hotplate heating on (set point 80.0 °C, now 22.0 °C)
$ chemlab wait 10min
$ chemlab run hotplate status
  80.2 °C (set point 80.0 °C)
  heating on; safety limit 370.0 °C; stirring off
```

A command outside the range is never sent to the instrument. The agent is told why, and how to fix it:

```console
$ chemlab run hotplate set-temp 900C
error[usage/OUT_OF_RANGE]: set point 900.0 °C is outside the range of hotplate (0.0 °C to 310.0 °C).
fix: give a set point from 0.0 °C to 310.0 °C.
instrument changed: no
```

This output comes from the simulated hot plate in ChemLab, with a few lines of hints left out. A real instrument uses the same form of command.

## What you bring

### 1. The interface description

There is one principle: whatever a person can do on the screen, a program must be able to do too. Find your interface in the table and send what stands beside it.

| Interface | Please send |
|---|---|
| Modbus (TCP or RTU) | The register map: what each address holds, its data type, unit and scale, and whether it is read-only or writable |
| Serial (RS-232, RS-485, USB to serial) | The command list, the baud rate and other settings, the reply format, and one real exchange for each command |
| SDK | The library files, the operating systems it supports, a description of the functions, and a short example that runs |
| File import and export | The parameter template and one real result file, with the meaning and unit of every column, where the file is saved and when it is written |

Whichever interface it is, please make three things clear:

- **How to start and stop.** This matters most. If the interface can only read, an agent can watch the data but cannot run an experiment.
- **What each status and alarm code means.** The agent uses them to decide whether to keep waiting or to stop and call a person.
- **How to get the results, and how they match the samples.**

### 2. The safe limits

- The lowest and highest value of every parameter that can be set
- Which operations a program must not carry out
- How the instrument stops itself on over-temperature, over-pressure or a leak
- Whether the instrument keeps running or stops when the connection is lost

### 3. A chance to test

A real instrument we can connect to, or a test version of the software that runs without hardware. Please also name an engineer who can answer questions about the interface.

You do not need to give us source code or change the instrument's own firmware.

## What we do

- **Write the adapter.** It translates your instrument's own interface into `chemlab` commands such as `set-temp 80C` and `status`.
- **Use one set of words and units.** Instruments of the same kind share the same commands and units, so there is no separate set to learn for each model.
- **Add the checks.** A value outside your limits is not sent. When something goes wrong, the agent is told why and how to fix it.
- **Test with you.** We start with reading only and go step by step to a full run. Every exchange with the instrument is logged.
- **Show it.** Once the tests pass and you agree, your instrument and brand go on the ChemLab front page on GitHub.

## How it goes

1. **Write to us.** Tell us the model and the type of interface. There is a template at the end of this page.
2. **One call.** We agree on the few operations of the first version, and on what stays off limits.
3. **Send the material.** The interface description and the safe limits.
4. **Code.** We write the adapter and get it running on your test software or on a simulated instrument.
5. **Real instrument, reading only.** We compare every status and reading with the instrument's own screen.
6. **Real instrument, settings.** We change parameters within the safe limits and confirm that the instrument received the right values.
7. **Real instrument, full run.** Start, stop and collect the results, then test alarms and a lost connection on purpose.
8. **Release.** Once you confirm, we update the list and publish the code.

In steps 5 to 7, each step has to pass before the next one begins.

## Who is responsible for safety

The instrument's own protection always comes first. ChemLab does not go around it and cannot replace it.

| What | Who |
|---|---|
| Look up and change parameters within the limits | The agent |
| Stop a command that is outside the limits | The adapter, before it is sent |
| Press "start" during the tests | The agent proposes, a person on site confirms |
| Shut down on over-temperature, over-pressure or a leak | The instrument itself |
| Resume after an alarm | Only a person |

If your instrument has no shutdown protection of its own, please say so in your first message. We will then start with reading only.

## Cost, documents and names

- **Cost:** connecting is free, and so is the adapter.
- **Your documents:** we use manuals, register maps and SDKs only to write the adapter. We do not publish them or pass them on.
- **The adapter:** it is open source as part of ChemLab, under the MIT license, so you and your customers can use it directly. You see it before it is released, to make sure it holds nothing you want to keep private.
- **Your name and logo:** we use them only after you agree in writing, and take them down whenever you ask.

## Your first message

Write to **[zirui.song@mbzuai.ac.ae](mailto:zirui.song@mbzuai.ac.ae?subject=Connect%20our%20instrument%20to%20ChemLab)**, in English or Chinese. If you are not sure about something, just write "not sure". There is no need to wait until you have everything.

```text
Subject: Connect our instrument to ChemLab

Company:
Instrument name and model:
Interface (Modbus / serial / SDK / files / other):
Can an outside program start and stop it: yes / read only / not sure
Shutdown protection of the instrument itself:
How we could test (real instrument / test software / remotely):
Who answers questions about the interface:
The one operation an agent should learn first:
```
