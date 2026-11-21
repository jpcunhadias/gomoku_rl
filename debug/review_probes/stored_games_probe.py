"""Check stored real games for missed wins and unblocked threats (2026-11-21 review).

Reads a games file written by scripts/xai_attributions.py (default:
checkpoints/xai/games.json), dedupes identical move sequences, and counts for every ply
whether the mover had a win-in-one and played it, and whether a single immediate opponent
threat was blocked. Read-only.

Usage (from the project root):
    PYTHONPATH=. uv run python debug/review_probes/stored_games_probe.py [games.json]
"""

import json
import sys
from collections import Counter

from game.gomoku import GomokuBoard


def winning_moves(board):
    wins = []
    for row, col in board.get_legal_moves():
        nxt = board.clone()
        nxt.apply_move(row, col)
        if nxt.check_win()[0]:
            wins.append((row, col))
    return wins


def analyse_game(moves, game):
    """Return (missed_wins, wins_available, wins_taken, unblocked, threats, blocked)."""
    board = GomokuBoard()
    missed, unblocked = [], []
    available = taken = threats_faced = blocked = 0
    for ply, move in enumerate(moves):
        mover = game["black"] if board.current_player == 1 else game["white"]
        wins = winning_moves(board)
        if wins:
            available += 1
            if tuple(move) in wins:
                taken += 1
            else:
                missed.append((ply, mover, len(wins)))
        else:
            flipped = board.clone()
            flipped.current_player = 3 - flipped.current_player
            threats = winning_moves(flipped)
            if len(threats) == 1:
                threats_faced += 1
                if tuple(move) == threats[0]:
                    blocked += 1
                else:
                    unblocked.append((ply, mover))
        board.apply_move(*move)
    return missed, available, taken, unblocked, threats_faced, blocked


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "checkpoints/xai/games.json"
    with open(path) as f:
        games = json.load(f)

    unique = {}
    for game in games:
        unique.setdefault(tuple(map(tuple, game["moves"])), game)
    print(f"games: {len(games)}   unique trajectories: {len(unique)}")
    print("outcomes (black, winner):", Counter((g["black"], g["winner"]) for g in games))

    tot_available = tot_taken = tot_threats = tot_blocked = 0
    for i, (moves, game) in enumerate(unique.items()):
        missed, available, taken, unblocked, threats, blocked = analyse_game(moves, game)
        tot_available += available
        tot_taken += taken
        tot_threats += threats
        tot_blocked += blocked

        before_last = GomokuBoard()
        for move in moves[:-1]:
            before_last.apply_move(*move)
        n_legal = len(before_last.get_legal_moves())
        n_win = len(winning_moves(before_last))

        winner = game["winner"]
        name = "draw" if winner == 0 else (game["black"] if winner == 1 else game["white"])
        print(f"\ngame {i}: black={game['black']} winner={name} plies={len(moves)}")
        print(
            f"   final move: {n_legal} legal, {n_win} winning"
            f" (non-winning alternatives: {n_legal - n_win})"
        )
        print(f"   win-in-one available but not played: {len(missed)} times, e.g. {missed[:6]}")
        print(f"   single opponent threat left unblocked: {len(unblocked)} times, {unblocked[:6]}")

    print(f"\nTOTAL: win-in-one available {tot_available} times, played {tot_taken} times")
    print(f"TOTAL: single opponent threat faced {tot_threats} times, blocked {tot_blocked} times")


if __name__ == "__main__":
    main()
