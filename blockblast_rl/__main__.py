"""Train, play, or evaluate a linear Block Blast agent from the command line."""
import argparse
import math
import re
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from statistics import mean, median

from .policy import LinearPolicy, play_episode
from .training import Trainer

MODELS_DIR = Path(__file__).resolve().parents[1] / 'models'


def agent_name(text):
    if not re.fullmatch(r'[a-z0-9][a-z0-9_-]{0,63}', text):
        raise argparse.ArgumentTypeError('use 1–64 lowercase letters, digits, underscores or hyphens, starting with a letter or digit')
    return text


def agent_path(name):
    return MODELS_DIR / f'{name}.json'


def positive(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError('must be at least 1')
    return value


def score_line(results):
    scores = [game.score for game in results]
    return (f'n={len(scores)}  mean={mean(scores):.1f}  median={median(scores):.1f}  '
            f'best={max(scores)}  mean moves={mean(game.steps for game in results):.1f}  '
            f'capped={sum(not game.terminated for game in results)}')


def show_move(delay):
    def draw(action, result):
        if sys.stdout.isatty():
            print('\033[H\033[2J', end='')
        obs = result.observation
        print(f'Score {obs.score} (+{result.reward}) | combo {obs.combo} | tray {obs.pieces}')
        print(f'Played slot {action.slot + 1} → row {action.row + 1}, column {action.col + 1}')
        for row in obs.board:
            print(' '.join('■' if cell else '·' for cell in row))
        print(flush=True)
        if delay:
            time.sleep(delay)
    return draw


def command_parser():
    parser = argparse.ArgumentParser(prog='python3 -m blockblast_rl', description=__doc__)
    subs = parser.add_subparsers(dest='command')
    subs.add_parser('gui', help='open the unified GUI dashboard (default when no command is given)')
    mirror = subs.add_parser('mirror', help='auto-play Block Blast on macOS iPhone Mirroring')
    mirror.add_argument('mirror_action', choices=('status', 'inspect', 'play'), default='play', nargs='?',
                        help='status, inspect board/plan, or play live (default: play)')
    mirror.add_argument('--agent', default='pretrained',
                        help='checkpoint name in models/ (default: pretrained; "none" for built-in heuristic)')
    mirror.add_argument('--rounds', type=int, default=1, help='number of 3-piece rounds (0 = until game over)')
    mirror.add_argument('--until-game-over', action='store_true', help='keep playing until game over or fail-safe')
    training = subs.add_parser('train', help='create or resume a named agent')
    target = training.add_mutually_exclusive_group()
    target.add_argument('--agent', type=agent_name, help='checkpoint name in models/ (default: trained)')
    target.add_argument('--output', type=Path, help='explicit checkpoint path instead of an agent name')
    mode = training.add_mutually_exclusive_group()
    mode.add_argument('--resume', action='store_true', help='require an existing checkpoint')
    mode.add_argument('--from-scratch', action='store_true', help='require a new name or output path')
    mode.add_argument('--init-from', type=agent_name, metavar='AGENT', help='continue another agent under a new name')
    budget = training.add_mutually_exclusive_group()
    budget.add_argument('--episodes', type=positive, help='additional games to train (default: 200)')
    budget.add_argument('--steps', type=positive, help='minimum additional moves; finishes the last episode')
    training.add_argument('--seed', type=int, help='initial training RNG seed (default: 42)')
    training.add_argument('--max-steps', type=positive, help='per-episode move cap (default: 300)')
    training.add_argument('--algorithm', choices=('td', 'sarsa'), help='update rule for a new agent (default: td); resume inherits it')
    training.add_argument('--features', dest='feature_set', choices=('v1', 'v2'),
                          help='feature set: v1 (10 features) or v2 (12 features with isolated holes & near-full lines)')
    training.add_argument('--tray-search', action=argparse.BooleanOptionalAction, default=None,
                          help='plan across remaining pieces in the current tray using beam search')
    training.add_argument('--alpha', type=float, help='base learning rate (default: 0.035)')
    training.add_argument('--alpha-count-c', type=float, help='C in alpha * C / (C + prior visits); 0 uses constant alpha (default)')
    training.add_argument('--gamma', type=float, help='reward discount (default: 0.95)')
    training.add_argument('--reward-scale', type=float, help='points per model value unit (default: 30)')
    training.add_argument('--epsilon-start', type=float, help='initial exploration probability (default: 0.35)')
    training.add_argument('--epsilon-end', type=float, help='final exploration probability (default: 0.05)')
    training.add_argument('--epsilon-decay', type=positive, help='total episodes for exploration decay (default: 400)')
    training.add_argument('--visualize', action='store_true', help='show the live game and weight changes in the Mac GUI')
    training.add_argument('--viz-delay', type=float, default=0.20, help='seconds per move while visualizing')
    play = subs.add_parser('play', help='watch a checkpoint play in a native window')
    play_source = play.add_mutually_exclusive_group()
    play_source.add_argument('--agent', type=agent_name, help='checkpoint name in models/ (default: pretrained)')
    play_source.add_argument('--model', type=Path, help='explicit checkpoint path instead of an agent name')
    evaluate = subs.add_parser('evaluate', help='compare one or more checkpoints with greedy and random')
    evaluate.add_argument('--agent', '--agents', dest='agents', action='extend', nargs='+', type=agent_name,
                          help='one or more checkpoint names in models/ (default: pretrained)')
    evaluate.add_argument('--model', '--models', dest='models', action='extend', nargs='+', type=Path,
                          help='one or more explicit checkpoint paths')
    for action in (play, evaluate):
        action.add_argument('--seed', type=int, default=101, help='first game seed')
        action.add_argument('--games', type=positive, default=1 if action is play else 20)
        action.add_argument('--tray-search', action='store_true',
                            help='plan across remaining pieces in the current tray using beam search')
    play_limit = play.add_mutually_exclusive_group()
    play_limit.add_argument('--max-steps', type=positive, default=300, help='per-game move cap (default: 300)')
    play_limit.add_argument('--no-move-limit', dest='max_steps', action='store_const', const=None,
                            help='play until game over without a move cap')
    evaluate.add_argument('--max-steps', type=positive, default=300, help='per-game move cap')
    play.add_argument('--headless', action='store_true', help='play without opening a window')
    play.add_argument('--watch', action='store_true', help='show each move in the terminal instead of opening a window')
    play.add_argument('--delay', type=float, default=0.45, help='seconds between visible moves')
    return parser


def load_training_window():
    try:
        from .training_gui import TrainingWindow
    except ModuleNotFoundError as exc:
        if exc.name != 'pygame':
            raise
        raise ValueError('Pygame is not installed. Use the project .venv or install requirements-gui.txt.') from exc
    return TrainingWindow


def load_dashboard():
    try:
        from .dashboard import run_dashboard
    except ModuleNotFoundError as exc:
        if exc.name != 'pygame':
            raise
        raise ValueError('Pygame is not installed. Use the project .venv or install requirements-gui.txt.') from exc
    return run_dashboard


def run_training(args):
    if not math.isfinite(args.viz_delay) or not 0 <= args.viz_delay <= 5:
        raise ValueError('viz-delay must be between 0 and 5 seconds')
    path = args.output or agent_path(args.agent or 'trained')
    pretrained = agent_path('pretrained')
    if path.resolve() == pretrained.resolve() or (path.exists() and pretrained.exists() and path.samefile(pretrained)):
        raise ValueError('The bundled pretrained agent is read-only. Choose a new --agent name with --init-from pretrained.')
    exists = path.exists()
    if args.resume and not exists:
        raise ValueError(f'No checkpoint to resume at {path}; omit --resume to create it')
    if exists and (args.from_scratch or args.init_from):
        raise ValueError(f'Checkpoint already exists at {path}; choose a new agent name')
    settings = {key: getattr(args, key) for key in ('seed', 'alpha', 'gamma', 'reward_scale', 'max_steps', 'algorithm',
                                                    'alpha_count_c', 'epsilon_start', 'epsilon_end', 'epsilon_decay',
                                                    'feature_set', 'tray_search')
                if getattr(args, key) is not None}
    source = agent_path(args.init_from) if args.init_from else path if exists else None
    trainer = Trainer.resume(source, **settings) if source else Trainer(**settings)
    if source:
        print(f'Resuming {source} at {trainer.episodes} episodes and {trainer.steps} moves', flush=True)
        if trainer.legacy_rng:
            print('Legacy checkpoint: weights and totals restored; starting a new deterministic RNG stream.', flush=True)
    else:
        print(f'Training new agent: {path.stem}', flush=True)
    schedule = f', visit decay C={trainer.alpha_count_c:g}' if trainer.alpha_count_c else ', constant alpha'
    tray = ' | tray-search=on' if trainer.tray_search else ''
    print(f'Algorithm: {trainer.algorithm} | features={trainer.model.feature_set} | alpha={trainer.alpha:g}{schedule} | gamma={trainer.model.gamma:g}{tray}', flush=True)
    initial_episodes, initial_steps = trainer.episodes, trainer.steps
    episodes = (args.episodes or 200) if args.steps is None else None
    interval = max(1, (episodes or 100) // 5)

    def progress(i, result):
        if i % interval == 0 or i == episodes:
            print(f'episode {initial_episodes + i}: score={result.score}, moves={result.steps}, '
                  f'additional moves={trainer.steps - initial_steps}', flush=True)

    monitor = load_training_window()(path.stem, args.viz_delay, trainer.algorithm) if args.visualize else nullcontext()
    with monitor as window:
        results = trainer.run(episodes=episodes, steps=args.steps, on_episode=progress,
                              on_move=window.show_move if window else None)
        trainer.save(path)
        print(f'This run: {score_line(results)}')
        print(f'Saved {path} ({trainer.episodes} total episodes, {trainer.steps} total training moves)', flush=True)
        if window:
            window.finish()


def main(argv=None):
    parser = command_parser()
    args = parser.parse_args(argv)
    try:
        if args.command in (None, 'gui'):
            load_dashboard()(MODELS_DIR)
        elif args.command == 'mirror':
            from .mirror import main as mirror_main
            m_argv = [args.mirror_action]
            if args.mirror_action == 'play':
                m_argv.extend(['--agent', args.agent, '--rounds', '0' if args.until_game_over else str(args.rounds)])
            mirror_main(m_argv)
        elif args.command == 'train':
            run_training(args)
        elif args.command == 'play':
            checkpoint = args.model or agent_path(args.agent or 'pretrained')
            policy = LinearPolicy.load(checkpoint)
            seeds = range(args.seed, args.seed + args.games)
            if not math.isfinite(args.delay) or args.delay < 0:
                raise ValueError('delay must be nonnegative and finite')
            if not (args.headless or args.watch):
                if args.games != 1:
                    raise ValueError('Use Next seed in the window, or --headless with --games')
                try:
                    from .gui import run
                except ModuleNotFoundError as exc:
                    if exc.name != 'pygame':
                        raise
                    raise ValueError('Pygame is not installed. Use the project .venv or install requirements-gui.txt; use --headless for no window.') from exc
                run(policy, args.seed, args.max_steps, args.delay, checkpoint.stem, tray_search=args.tray_search)
                return
            print(f'Loaded {checkpoint}', flush=True)
            callback = show_move(args.delay) if args.watch else None
            for seed in seeds:
                result = play_episode(policy, seed, args.max_steps, callback, tray_search=args.tray_search)
                outcome = 'game over' if result.terminated else 'move cap reached'
                print(f'Seed {seed}: score={result.score}, moves={result.steps}, {outcome}', flush=True)
        else:
            checkpoints = [agent_path(name) for name in (args.agents or ())] + list(args.models or ())
            if not checkpoints:
                checkpoints = [agent_path('pretrained')]
            stems = [path.stem for path in checkpoints]
            contestants = [
                (str(path) if stems.count(path.stem) > 1 else path.stem, LinearPolicy.load(path))
                for path in checkpoints
            ]
            contestants.extend((('score-greedy', 'greedy'), ('random', 'random')))
            seeds = range(args.seed, args.seed + args.games)
            width = max(13, max(len(name) for name, _ in contestants))
            for name, agent in contestants:
                use_tray = args.tray_search and isinstance(agent, LinearPolicy)
                results = [play_episode(agent, seed, args.max_steps, tray_search=use_tray) for seed in seeds]
                print(f'{name:<{width}} {score_line(results)}')
    except (ValueError, OSError, KeyError, TypeError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
