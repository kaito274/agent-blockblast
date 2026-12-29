"""Train, play, or evaluate a linear Block Blast agent from the command line."""
import argparse
import math
import sys
import time
from pathlib import Path
from statistics import mean, median

from .policy import LinearPolicy, play_episode, train

PRETRAINED = Path(__file__).resolve().parents[1] / 'models' / 'pretrained.json'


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
    subs = parser.add_subparsers(dest='command', required=True)
    training = subs.add_parser('train', help='learn from new episodes and save weights')
    training.add_argument('--episodes', type=positive, default=200)
    training.add_argument('--seed', type=int, default=42, help='training RNG seed')
    training.add_argument('--max-steps', type=positive, default=300, help='per-episode move cap')
    training.add_argument('--alpha', type=float, default=0.035, help='learning rate')
    training.add_argument('--gamma', type=float, default=0.95, help='reward discount')
    training.add_argument('--output', type=Path, default=Path('models/trained.json'))
    play = subs.add_parser('play', help='watch a checkpoint play in a native window')
    evaluate = subs.add_parser('evaluate', help='compare a checkpoint with greedy and random')
    for action in (play, evaluate):
        action.add_argument('--model', type=Path, default=PRETRAINED)
        action.add_argument('--seed', type=int, default=101, help='first game seed')
        action.add_argument('--games', type=positive, default=1 if action is play else 20)
        action.add_argument('--max-steps', type=positive, default=300, help='per-game move cap')
    play.add_argument('--headless', action='store_true', help='play without opening a window')
    play.add_argument('--watch', action='store_true', help='show each move in the terminal instead of opening a window')
    play.add_argument('--delay', type=float, default=0.45, help='seconds between visible moves')
    return parser


def main(argv=None):
    parser = command_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == 'train':
            def progress(i, episode):
                if i % max(1, args.episodes // 5) == 0 or i == args.episodes:
                    print(f'episode {i}/{args.episodes}: score={episode.score}, moves={episode.steps}', flush=True)
            model, results = train(args.episodes, args.seed, args.max_steps, args.alpha, args.gamma, progress)
            model.save(args.output, {'episodes': args.episodes, 'training_seed': args.seed,
                                     'max_steps': args.max_steps, 'alpha': args.alpha,
                                     'training_moves': sum(r.steps for r in results)})
            print(f'Training: {score_line(results)}')
            print(f'Saved {args.output}')
        else:
            policy = LinearPolicy.load(args.model)
            seeds = range(args.seed, args.seed + args.games)
            if args.command == 'play':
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
                    run(policy, args.seed, args.max_steps, args.delay, args.model.stem)
                    return
                print(f'Loaded {args.model}', flush=True)
                callback = show_move(args.delay) if args.watch else None
                for seed in seeds:
                    result = play_episode(policy, seed, args.max_steps, callback)
                    outcome = 'game over' if result.terminated else 'move cap reached'
                    print(f'Seed {seed}: score={result.score}, moves={result.steps}, {outcome}', flush=True)
            else:
                for name, agent in (('learned', policy), ('score-greedy', 'greedy'), ('random', 'random')):
                    results = [play_episode(agent, seed, args.max_steps) for seed in seeds]
                    print(f'{name:<13} {score_line(results)}')
    except (ValueError, OSError, KeyError, TypeError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
