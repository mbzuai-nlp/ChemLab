# The ChemLab handbook

**English** · [中文](README_zh.md)

ChemLab is a simulated chemistry laboratory. Everything in it is done with one command, `chemlab`: with it a person, a language model or a robot runs 203 instruments, carries bottles, mixes, heats, weighs, and gets a score for what is really in the flask at the end. The [front page](../../README.md) shows what it is and what came of it. This handbook shows how to use it.

Begin with [the first ten minutes](01_first_ten_minutes.md): from nothing to a scored experiment. Most of the other pages build on it.

## Where do you want to go?

| You want to | Read | You need | First result after |
|---|---|---|--:|
| try it out | [1. The first ten minutes](01_first_ten_minutes.md) | Linux, Python 3.12 | 6 minutes, 5½ of them download |
| understand what the lab answers | [2. How the lab works](02_how_the_lab_works.md) | page 1 | 10 seconds |
| find the command for something | [3. Command book](03_command_book.md) | page 1 | at once |
| let a language model work in it, and say how good it is | [4. Run your own agent](04_run_your_own_agent.md) | page 1; a model, on your card or at a service. The first game goes without | 10 seconds |
| make a language model better | [5. Train a language agent](05_train_a_language_agent.md) | pages 1 and 4, graphics cards | 1 minute, to see the reward at work; a training takes a day and more |
| ask a question of your own | [6. Write a task](06_write_a_task.md) | page 1, some Python | 10 seconds |
| add a substance, a reaction, an instrument | [7. Add substances, reactions and instruments](07_add_substances_reactions_instruments.md) | page 1, some Python | 10 seconds |
| see a robot with hands do it, train one, bring your own | [8. A robot in the lab](08_robots.md) | the first part: Python only. Then a graphics card and Isaac Sim | 1 minute; before the robot moves, 17 more of download |
| stand in the lab yourself, or make pictures of it | [9. Stand in a lab, and make pictures of it](09_vr_and_pictures.md) | the first part: Python only. Then Windows and a headset, or Unreal Engine | 18 minutes, 17 of them download |
| go on, with an error on the screen | [10. When something goes wrong](10_when_something_goes_wrong.md) | | |

The times were measured with a clock while these pages were written, on a server with a fast line. "First result" means the first command of the page that shows something, with the pages before it done.

## Before you begin

| You ask | |
|---|---|
| Can I look without installing? | Yes: a [film and examples](https://mbzuai-nlp.github.io/ChemLab/research/#video), and the [instruments in 3D](https://huggingface.co/spaces/Ziruibest/ChemLab-Explorer), both in the browser |
| I have Windows | The lab runs on Linux. On Windows there is WSL 2, a Linux inside Windows; its kernel 6.6 and newer brings what the lab's locked shell needs. We have not tried it. The headset part of page 9 is the other way round, it needs Windows |
| How much disk does it take? | Pages 1 to 4, 6 and 7: 3 GB. The rooms for the robot and the headset: 2.3 GB more. Training a language model: 15 GB, and 110 GB for every saved state of the model. All of it lies in the folder `ChemLab`, beside it, or where you say; delete the folders and it is gone |
| How far can I trust the numbers? | The books balance: nothing appears or disappears, and that is tested. The values behind them come from handbooks and papers, or are marked as assumptions. Small random errors of real instruments are not imitated everywhere: the density on page 1 agrees with the table to the last digit. Do not plan real work with it. [What was checked, and the limits](../results.md#material-world) |
| Can I have a lab without a task? | Open any task and leave its question alone, as on [page 2](02_how_the_lab_works.md). `session start l6_lab1_gc_monitored_ester` opens a whole laboratory with its store. Some instruments without a robot: `gserve`, on [page 3](03_command_book.md) |
| Which substances and reactions are there? | 305 and 115. After step 1 of page 1 they stand in `assets/reactions/`: `substances.json`, and 103 of the reactions in `reaction_templates.json`, the other 12 in `world_template_patches.json` |

To list the substances with formula and CAS number, in the folder `chemlab/`:

```bash
python -c "
import json
for name, s in json.load(open('../assets/reactions/substances.json'))['substances'].items():
    print(name, s['formula'], s.get('cas', ''), sep='\t')"
```

## Four ways through

- **You test language models.** 1, 4. Then [the results of our own models](../results.md) to compare with.
- **You train them.** 1, 2, 4, 5, and 6 for tasks that are missing.
- **You work with robots.** The first part of 8 needs nothing before it. 2 explains the rules that the robot's judge applies.
- **You are a chemist, or you build instruments.** 1, 2, 7. To connect a real device: [Connect your instrument](../connect_your_instrument.md).

## Words that mean one thing here

| Word | |
|---|---|
| **lab** | one running laboratory with its own clock. Every task gets a fresh one |
| **lab time** | the time on the lab's clock. An hour of it can pass in a tenth of a second on yours |
| **task** | a question, a lab, and a check. Level 1 is a single command, level 6 a whole experiment in a whole laboratory |
| **checker** | the program that looks at the lab when the work is handed in. It reads what is in the vessels, not what the report says about it |
| **agent** | whoever types the commands: usually a language model |
| **reference solution** | commands that are known to solve a task (`--gold`) |
| **job** | a long measurement that runs while you do something else: `job-1` |
| **reward** | the number a training learns from. Not the same as "passed" |

And a few from computing:

| Word | |
|---|---|
| **terminal, shell** | the window in which you type commands, and the program in it that reads them |
| **repository** | the folder with the code, as it lies on GitHub. Your copy of it is the *clone* |
| **exit code** | the number a command leaves behind: 0 means it worked. The table: [page 2](02_how_the_lab_works.md#replies-and-exit-codes) |
| **sandbox** | the locked shell in which an agent works. From it one reaches the lab, not your files and not the internet |

Everything on these pages was run before it was printed, and the replies are the real ones, shortened with `...`. What needs a graphics card, a paid model, a headset or Unreal comes from the repository's own records and documents.
