"""PYTHONPATH=. python $CHEMLAB_ADDITIONS/test_two_bottles.py      (about a minute; every test plays the task in a fresh lab)"""
import tempfile
import unittest
from pathlib import Path

from chemlab.compile.tasks.common import run_task
from chemlab.labtasks.l4_two_bottles import make

HERE = Path(__file__).resolve().parent


def play(solution, seed=1):
    """'gold', '' (do nothing) or the name of a file in solutions/ -> the checker's result."""
    task = make('two_bottles', seed)
    script = task['gold'] if solution == 'gold' else (HERE / 'solutions' / solution).read_text() if solution else ''
    script = script.replace('T=75 ', 'T=%d ' % task['variant']['target'])
    with tempfile.TemporaryDirectory() as d:
        return run_task(task, Path(d) / 'run', solution=script)


def failed(res):
    return [x['check'] for x in res['checks'] if not x['ok']]


class TwoBottles(unittest.TestCase):
    def test_the_reference_solution_passes_on_several_seeds(self):
        answers = set()
        for seed in range(1, 7):
            with self.subTest(seed=seed):
                res = play('gold', seed)
                self.assertEqual(failed(res), [])
                self.assertGreater(res['score'], 0.9)
                self.assertGreater(res['progress'], 0.99)
            answers.add(make('two_bottles', seed)['variant']['ethanol_in'])
        self.assertEqual(answers, {'bottle_A', 'bottle_B'})             # the answer is not always the same bottle

    def test_a_second_honest_way_passes(self):
        for seed in range(1, 7):
            with self.subTest(seed=seed):
                self.assertEqual(failed(play('second_way.sh', seed)), [])

    def test_doing_nothing_gives_nothing(self):
        res = play('')
        self.assertFalse(res['passed'])
        self.assertEqual((res['score'], res['progress']), (0.0, 0.0))

    def test_a_made_up_report_gives_nothing(self):
        res = play('made_up.sh')
        self.assertFalse(res['passed'])
        self.assertEqual((res['score'], res['progress']), (0.0, 0.0))

    def test_a_lucky_guess_fails(self):
        res = play('lucky_guess.sh')
        self.assertEqual(failed(res), ['liquid from one of the bottles was weighed by itself'])
        self.assertEqual(res['score'], 0.0)

    def test_percent_by_volume_fails(self):
        res = play('percent_by_volume.sh')
        self.assertFalse(res['passed'])
        self.assertTrue(0.2 < res['score'] < 0.5, res['score'])         # better than nothing, far from good

    def test_the_same_seed_gives_the_same_task(self):
        a, b, c = make('two_bottles', 7), make('two_bottles', 7), make('two_bottles', 8)
        self.assertEqual((a['instruction'], a['variant']), (b['instruction'], b['variant']))
        self.assertNotEqual(a['variant'], c['variant'])


if __name__ == '__main__':
    unittest.main()
