"""Do a task yourself, in this terminal:   PYTHONPATH=. python $CHEMLAB_ADDITIONS/by_hand.py l4_two_bottles_s1

Type chemlab commands (and any other shell command). 'submit' hands in and shows the checker's verdict.
"""
import sys

from chemlab.rl.env import ChemLabEnv

if len(sys.argv) != 2:
    sys.exit(__doc__)
env = ChemLabEnv(max_turns=10000)
print(env.reset(sys.argv[1]))
done = False
while not done:
    try:
        line = input('\nlab> ').strip()
    except EOFError:
        line = 'submit'
    if line:
        text, reward, done, info = env.step(line)
        print(text)
for x in info['result']['checks']:
    print('PASS' if x['ok'] else 'FAIL', x['check'], x['detail'])
print('score', info['result']['score'])
env.close()
