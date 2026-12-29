import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from blockblast_rl import __main__ as cli


class TrainingCommandTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(dir=Path.cwd())
        self.addCleanup(self.directory.cleanup)
        self.models = Path(self.directory.name)
        model_dir = patch.object(cli, 'MODELS_DIR', self.models)
        model_dir.start()
        self.addCleanup(model_dir.stop)

    def run_cli(self, *args):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            cli.main(list(args))
        return out.getvalue()

    def read(self, name):
        return json.loads((self.models / (name + '.json')).read_text())

    def test_split_training_resumes_exactly_and_plays_selected_agent(self):
        settings = ('--seed', '33', '--max-steps', '18', '--alpha', '0.02', '--gamma', '0.9', '--epsilon-decay', '5')
        self.run_cli('train', '--agent', 'split', '--episodes', '2', *settings)
        before = self.read('split')
        self.run_cli('train', '--agent', 'split', '--resume', '--episodes', '3')
        resumed = self.read('split')
        self.run_cli('train', '--agent', 'full', '--episodes', '5', *settings)
        self.assertEqual(resumed, self.read('full'))
        self.assertEqual(resumed['metadata']['episodes'], 5)
        self.assertGreater(resumed['metadata']['training_moves'], before['metadata']['training_moves'])
        self.assertNotEqual(resumed['weights'], before['weights'])
        self.assertIn('split.json', self.run_cli('play', '--agent', 'split', '--headless', '--max-steps', '2'))

    def test_move_budget_and_named_fresh_training_do_not_overwrite(self):
        self.run_cli('train', '--agent', 'starter', '--from-scratch', '--steps', '13', '--max-steps', '7')
        original = self.read('starter')
        self.assertGreaterEqual(original['metadata']['training_moves'], 13)
        self.assertLessEqual(original['metadata']['training_moves'], 19)
        self.run_cli('train', '--agent', 'starter', '--episodes', '1')
        self.assertEqual(self.read('starter')['metadata']['episodes'], original['metadata']['episodes'] + 1)
        current = self.read('starter')
        for args in (('starter', '--from-scratch'), ('missing', '--resume'), ('../escape', '--from-scratch')):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                self.run_cli('train', '--agent', args[0], args[1], '--episodes', '1')
        self.assertEqual(self.read('starter'), current)

    def test_fork_keeps_source_and_supports_legacy_checkpoint(self):
        self.run_cli('train', '--agent', 'base', '--episodes', '2', '--max-steps', '8')
        legacy = self.read('base')
        legacy['metadata'].pop('rng_state')
        original = json.dumps(legacy)
        (self.models / 'base.json').write_text(original)
        self.assertIn('Legacy checkpoint:', self.run_cli('train', '--agent', 'fork', '--init-from', 'base', '--episodes', '2'))
        self.assertEqual((self.models / 'base.json').read_text(), original)
        self.assertEqual(self.read('fork')['metadata']['episodes'], 4)

    def test_bundled_checkpoint_is_protected(self):
        path = self.models / 'pretrained.json'
        path.write_text('bundled checkpoint')
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.run_cli('train', '--agent', 'pretrained', '--episodes', '1')
        self.assertEqual(path.read_text(), 'bundled checkpoint')

    def test_evaluate_compares_multiple_agents_on_same_seeds(self):
        self.run_cli('train', '--agent', 'alpha-td', '--episodes', '2', '--max-steps', '8', '--seed', '11')
        self.run_cli('train', '--agent', 'alpha-sarsa', '--init-from', 'alpha-td', '--algorithm', 'sarsa',
                     '--episodes', '2', '--max-steps', '8')
        output = self.run_cli('evaluate', '--agent', 'alpha-td', 'alpha-sarsa', '--seed', '100', '--games', '3',
                              '--max-steps', '10')
        lines = output.strip().splitlines()
        self.assertEqual(len(lines), 4)
        self.assertTrue(lines[0].startswith('alpha-td'))
        self.assertTrue(lines[1].startswith('alpha-sarsa'))
        self.assertTrue(lines[2].startswith('score-greedy'))
        self.assertTrue(lines[3].startswith('random'))
        copy_path = self.models / 'alpha-td-copy.json'
        copy_path.write_text((self.models / 'alpha-td.json').read_text())
        mixed = self.run_cli('evaluate', '--agents', 'alpha-td', '--model', str(copy_path),
                             '--seed', '100', '--games', '3', '--max-steps', '10').strip().splitlines()
        self.assertEqual(mixed[0].split(maxsplit=1)[1], mixed[1].split(maxsplit=1)[1])
