"""The demo page's numbers: read out of the search correctly, and the same as the agent's."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from demo.boards import (
    MAX_MARKED_STOPS,
    boards_payload,
    credit_panel,
    empty_model,
    fact_marks,
    model_payload,
)
from demo.engine import (
    BLACK,
    WHITE,
    Analysis,
    analyse,
    board_from_moves,
    game_result,
    move_name,
    parse_move,
    value_for_black,
    winning_moves,
)
from demo.models import (
    BUNDLED_WEIGHTS,
    CARD_PATH,
    ModelInfo,
    find_models,
    load_card,
    load_evaluator,
    training_stages,
)
from game.threats import Facts, position_facts
from mcts.evaluators import UniformEvaluator
from mcts.mcts import MCTS
from model.policy_value_net import PolicyValueNet
from scripts.build_demo_model_card import build

EXAMPLES = json.loads((Path(__file__).parent.parent / "demo" / "examples.json").read_text())

# Black has four in a row on row 4 (A4-D4), open at E4; White's stones are scattered.
BLACK_WINS_AT_E4 = [parse_move(s) for s in ("A4", "A8", "B4", "C8", "C4", "E8", "D4", "G8")]


def test_square_names_run_a_to_h_and_count_rows_from_the_bottom():
    assert move_name((0, 0)) == "A8" and move_name((7, 7)) == "H1" and move_name((3, 4)) == "E5"
    for row in range(8):
        for col in range(8):
            assert parse_move(move_name((row, col))) == (row, col)
    assert parse_move(" e5 ") == (3, 4)
    for bad in ("", "E", "E9", "E0", "Z3", "44"):
        with pytest.raises(ValueError):
            parse_move(bad)


def test_positions_are_rebuilt_from_moves_and_illegal_games_are_refused():
    board = board_from_moves([(3, 3), (4, 4), (3, 4)])
    assert board.board[3, 3] == BLACK and board.board[4, 4] == WHITE
    assert board.current_player == WHITE and game_result(board) is None
    with pytest.raises(ValueError):
        board_from_moves([(3, 3), (3, 3)])
    finished = [*BLACK_WINS_AT_E4, parse_move("E4")]
    assert game_result(board_from_moves(finished)) == "black"
    with pytest.raises(ValueError):
        board_from_moves([*finished, (7, 7)])


def test_winning_moves_come_from_the_rules():
    board = board_from_moves(BLACK_WINS_AT_E4)
    assert winning_moves(board, BLACK) == [parse_move("E4")]
    assert winning_moves(board, WHITE) == []
    # The same square is what White would have to block if it were White's turn.
    white_to_move = board_from_moves([*BLACK_WINS_AT_E4[:-1]])
    assert winning_moves(white_to_move, BLACK) == [parse_move("E4")]


def test_value_for_black_flips_for_white_to_move():
    assert value_for_black(0.4, BLACK) == 0.4
    assert value_for_black(0.4, WHITE) == -0.4
    assert value_for_black(None, WHITE) is None


def test_snapshot_before_any_search_has_the_prior_and_nothing_else():
    moves = BLACK_WINS_AT_E4[:4]
    first = next(analyse(UniformEvaluator(), moves, simulations=40, chunk=10))
    board = board_from_moves(moves)
    assert first.simulations == 0 and not first.done
    assert first.prior.sum() == pytest.approx(1.0)
    assert (first.prior[board.board != 0] == 0).all() and (first.prior[board.board == 0] > 0).all()
    assert first.visits.sum() == 0 and np.isnan(first.move_value).all()
    assert first.search_value is None and first.line == () and first.choice is None
    assert first.to_move == board.current_player


def test_search_is_recorded_in_steps_up_to_the_budget():
    frames = list(analyse(UniformEvaluator(), BLACK_WINS_AT_E4[:4], simulations=45, chunk=20))
    assert [f.simulations for f in frames] == [0, 20, 40, 45]
    assert frames[-1].done and not frames[-2].done
    for frame in frames[1:]:
        # The first simulation only expands the root, so one fewer reaches a move.
        assert frame.visits.sum() == frame.simulations - 1
    analysis = Analysis(UniformEvaluator(), BLACK_WINS_AT_E4[:4], simulations=10)
    assert analysis.step(1000).simulations == 10


def test_the_page_shows_exactly_what_the_agent_would_play():
    """Same evaluator, same budget: the demo's counts are the match player's counts."""
    evaluator, simulations = UniformEvaluator(), 300
    final = Analysis(evaluator, BLACK_WINS_AT_E4, simulations).step(simulations)

    player = MCTS(evaluator, c_puct=1.5, n_simulations=simulations, use_rave=False)
    chosen = player.get_action_probs(board_from_moves(BLACK_WINS_AT_E4), temp=1e-3)
    for move, count in player.last_root_visit_counts.items():
        assert final.visits[move] == count
    assert chosen[final.choice] == 1.0

    # And it is the right move: the search takes the win the rules say is there.
    assert final.choice == parse_move("E4") == final.line[0]
    assert final.move_value[final.choice] == pytest.approx(1.0)
    assert final.search_value > 0
    assert final.visit_share.sum() == pytest.approx(1.0)


def test_move_values_are_for_the_side_to_move():
    final = Analysis(UniformEvaluator(), BLACK_WINS_AT_E4, 300).step(300)
    analysis = Analysis(UniformEvaluator(), BLACK_WINS_AT_E4, 300)
    analysis.step(300)
    for move, child in analysis.mcts.root.children.items():
        if child.n_visits:
            assert final.move_value[move] == pytest.approx(-child.Q)
        else:
            assert np.isnan(final.move_value[move])


def test_expected_line_is_a_legal_continuation_and_stops_on_thin_evidence():
    moves = BLACK_WINS_AT_E4[:2]
    analysis = Analysis(UniformEvaluator(), moves, 400, min_line_visits=5, max_line_length=4)
    final = analysis.step(400)
    assert 1 <= len(final.line) <= 4
    board_from_moves([*moves, *final.line])  # raises if a square is used twice
    node = analysis.mcts.root
    for depth, move in enumerate(final.line):
        child = node.children[move]
        assert child.n_visits == max(c.n_visits for c in node.children.values())
        if depth:
            assert child.n_visits >= 5
        node = child


def test_candidates_are_ordered_by_search_then_by_prior():
    final = Analysis(UniformEvaluator(), BLACK_WINS_AT_E4, 200).step(200)
    rows = final.candidates(5)
    assert rows[0]["move"] == final.choice and len(rows) == 5
    assert [r["visits"] for r in rows] == sorted((r["visits"] for r in rows), reverse=True)
    assert rows[0]["visit_share"] == pytest.approx(rows[0]["visits"] / final.visits.sum())


def test_a_finished_game_cannot_be_analysed():
    with pytest.raises(ValueError):
        Analysis(UniformEvaluator(), [*BLACK_WINS_AT_E4, parse_move("E4")], 10)


@pytest.mark.parametrize("example", EXAMPLES, ids=lambda e: e["title"])
def test_example_positions_are_legal_games(example):
    moves = [parse_move(name) for name in example["moves"]]
    board_from_moves(moves)
    assert 0 <= example["ply"] <= len(moves)
    assert game_result(board_from_moves(moves[: example["ply"]])) is None


def test_example_captions_state_what_the_rules_say():
    def facts(title):
        board = board_from_moves(example_position(title))
        found = position_facts(board)
        return (
            board.current_player,
            found.kind,
            sorted(move_name(m) for m in found.squares),
            found.moves,
            [move_name(m) for m in found.line],
        )

    assert facts("A win the first guess misses") == (BLACK, "win", ["F1"], 1, [])
    assert facts("A threat that has to be blocked") == (WHITE, "block", ["C6"], None, [])
    assert facts("A forced win in three moves") == (
        BLACK, "forced_win", ["F2"], 3, ["F2", "F1", "D2", "C2", "H2"]
    )  # fmt: skip
    assert facts("An open position, nothing forced") == (BLACK, "none", [], None, [])
    assert facts("A threat the agent does not see") == (WHITE, "block", ["D8"], None, [])
    assert facts("A deeper threat it misses") == (
        WHITE, "defend", ["B4"], 2, ["B4", "F8", "A3"]
    )  # fmt: skip


def test_facts_become_marks_with_a_word_and_a_tooltip():
    marks = fact_marks(Facts("forced_win", squares=((6, 5),), moves=3), to_move=BLACK)
    assert marks == [
        {
            "square": [6, 5],
            "word": "forced",
            "tip": "Black can force a win with fours starting here",
        }
    ]
    block = fact_marks(Facts("block", squares=((0, 3),)), to_move=WHITE)
    assert block[0]["word"] == "block" and block[0]["tip"].startswith("Black wins here")
    assert [m["word"] for m in fact_marks(Facts("defend", squares=((1, 1),)), WHITE)] == ["stops"]
    many = tuple((0, c) for c in range(MAX_MARKED_STOPS + 1))
    assert fact_marks(Facts("defend", squares=many), WHITE) == []  # described, not marked
    assert fact_marks(Facts("defend"), WHITE) == fact_marks(Facts("none"), WHITE) == []


def test_board_payload_describes_the_position_and_changes_with_it():
    snapshots = list(analyse(UniformEvaluator(), BLACK_WINS_AT_E4, simulations=30, chunk=10))
    panels = [{"model": 0, "show": "search", "hue": "search", "title": "After search"}]
    marks = fact_marks(position_facts(board_from_moves(BLACK_WINS_AT_E4)), BLACK)
    payload = boards_payload(
        "main", BLACK_WINS_AT_E4, [model_payload(snapshots)], panels, marks=marks
    )
    json.dumps(payload)  # everything in it has to survive the trip to the browser
    assert payload["to_move"] == BLACK and payload["last"] == list(BLACK_WINS_AT_E4[-1])
    assert len(payload["stones"]) == 8 and [m["square"] for m in payload["marks"]] == [[4, 4]]
    model = payload["models"][0]
    assert [f["sims"] for f in model["frames"]] == [0, 10, 20, 30]
    assert model["frames"][0]["value"] == [None] * 64  # NaN is not valid JSON
    assert sum(model["frames"][-1]["visits"]) == 29
    assert model["first_guess"] == list(snapshots[0].first_guess)

    again = boards_payload(
        "main", BLACK_WINS_AT_E4, [model_payload(snapshots)], panels, marks=marks
    )
    other = boards_payload("main", BLACK_WINS_AT_E4[:6], [empty_model()], panels)
    assert again["id"] == payload["id"] != other["id"]


def test_checkpoints_are_found_by_name_and_loaded(tmp_path):
    torch.manual_seed(0)
    state = {"model_state_dict": PolicyValueNet(board_size=8).state_dict()}
    for number in (101, 108, 204, 201):
        torch.save(state, tmp_path / f"c1_cycle{number}_last.pth")
    torch.save(state, tmp_path / "c1_cycle101_best.pth")  # not the one the next cycle uses
    (tmp_path / "notes.txt").write_text("not a checkpoint")

    models = find_models(tmp_path)
    assert [m.name for m in models] == ["s1c1", "s1c8", "s2c1", "s2c4"]
    assert find_models(tmp_path / "missing") == []

    evaluator = load_evaluator(models[0].path)
    priors, value = evaluator(board_from_moves([(3, 3)]))
    assert len(priors) == 63 and sum(p for _, p in priors) == pytest.approx(1.0)
    assert -1.0 <= value <= 1.0


def test_training_stages_are_the_first_a_middle_and_the_last_cycle():
    models = [ModelInfo(f"s2c{c}", 2, c, Path(f"c{c}.pth")) for c in range(1, 9)]
    models += [ModelInfo("s3c1", 3, 1, Path("x.pth"))]
    assert [m.cycle for m in training_stages(models, seed=2)] == [1, 4, 8]
    assert [m.cycle for m in training_stages(models[:2], seed=2)] == [1, 2]
    assert [m.name for m in training_stages(models, seed=3)] == ["s3c1"]


def test_model_card_is_built_from_the_result_files():
    summary = {
        "matches": [{"games": 200}, {"games": 120}],
        "ratings": {
            "random": {"elo": 0.0, "lo": 0.0, "hi": 0.0},
            "s2c7": {"elo": 1610.0, "lo": 1566.0, "hi": 1662.0},
            "s2c8": {"elo": 1784.0, "lo": 1751.0, "hi": 1832.0},
        },
    }
    value_rows = [
        {
            "cycle": 208, "model_cycle": 207, "games": 400, "positions": 10688,
            "concordance": 0.79, "concordance_lo": 0.76, "concordance_hi": 0.82,
            "skill": 0.15, "skill_lo": 0.07, "skill_hi": 0.21,
        }
    ]  # fmt: skip
    card = build(summary, value_rows, "a run")
    assert card["source"] == {"run": "a run", "matches": 2, "games": 320}
    assert set(card["anchors"]) == {"random"} and set(card["models"]) == {"s2c7", "s2c8"}
    assert card["models"]["s2c7"]["value"]["concordance"] == 0.79
    assert card["models"]["s2c7"]["value"]["games_from_cycle"] == 8
    # The last cycle has no later games to be scored on.
    assert card["models"]["s2c8"]["value"] is None
    assert (card["models"]["s2c8"]["seed"], card["models"]["s2c8"]["cycle"]) == (2, 8)


def test_the_committed_model_card_covers_the_baseline_run():
    card = load_card(CARD_PATH)
    assert set(card["anchors"]) == {"random", "search", "tactical"}
    assert len(card["models"]) == 24
    for name, entry in card["models"].items():
        assert entry["rating_lo"] <= entry["rating"] <= entry["rating_hi"], name
        assert (entry["value"] is None) == (entry["cycle"] == 8), name
    assert load_card(Path("does/not/exist.json"))["models"] == {}


def bundled(cycle):
    model = next(m for m in find_models(BUNDLED_WEIGHTS) if m.cycle == cycle)
    return load_evaluator(model.path)


def example_position(title):
    example = next(e for e in EXAMPLES if e["title"] == title)
    return [parse_move(m) for m in example["moves"]][: example["ply"]]


def searched(cycle, title, simulations=400):
    final = Analysis(bundled(cycle), example_position(title), simulations).step(simulations)
    return move_name(final.first_guess), move_name(final.choice)


def test_the_repository_ships_three_stages_of_one_seed_weights_only():
    models = find_models(BUNDLED_WEIGHTS)
    assert [m.name for m in models] == ["s2c1", "s2c4", "s2c8"]
    assert training_stages(models, seed=2) == models
    card = load_card(CARD_PATH)
    for model in models:
        assert model.name in card["models"]
        assert list(torch.load(model.path, map_location="cpu")) == ["model_state_dict"]
        assert model.path.stat().st_size < 2_000_000


def test_example_captions_state_what_the_shipped_models_do():
    """The captions in demo/examples.json make claims about models; these are those claims."""
    win = "A win the first guess misses"
    assert searched(8, win) == ("G4", "F1")
    assert searched(8, win, simulations=100) == ("G4", "G4")
    assert searched(1, win)[1] != "F1"

    block = "A threat that has to be blocked"
    assert searched(8, block) == ("G7", "C6")
    assert searched(1, block)[1] != "C6"

    assert searched(8, "An open position, nothing forced") == ("F6", "D5")

    unseen = "A threat the agent does not see"
    position = example_position(unseen)
    for simulations in (400, 1600):
        final = Analysis(bundled(8), position, simulations).step(simulations)
        assert move_name(final.choice) != "D8"
        assert move_name(final.line[1]) != "D8"  # nor does it expect Black to take the win

    forced = "A forced win in three moves"
    assert searched(8, forced) == ("D6", "F2")
    assert searched(1, forced)[1] != "F2"

    two_move = "A deeper threat it misses"
    assert searched(8, two_move)[1] == "H4"
    assert searched(8, two_move, simulations=1600)[1] == "B4"


def test_credit_panel_carries_the_map_and_the_answer_key():
    grid = np.zeros((8, 8))
    grid[3, 1], grid[0, 0] = 0.5, -0.25
    panel = credit_panel("Shapley values", "credit for F5", grid, [(3, 1), (3, 2)])
    assert panel["show"] == "credit" and len(panel["credit"]) == 64
    assert panel["credit"][3 * 8 + 1] == 0.5 and panel["credit"][0] == -0.25
    assert panel["key"] == [[3, 1], [3, 2]]
    json.dumps(boards_payload("why", BLACK_WINS_AT_E4, [empty_model()], [panel]))


def test_the_committed_attribution_scores_match_the_evaluation():
    path = Path(__file__).parent.parent / "demo" / "attribution_scores.json"
    scores = json.loads(path.read_text())
    assert set(scores["networks"]) == {"s2c1", "s2c4", "s2c8", "random"}
    assert scores["source"]["positions"] == {
        "win": 150, "block": 150, "forced_win": 150, "defend": 150
    }  # fmt: skip
    methods = {
        "gradient_x_input", "integrated_gradients", "expected_gradients", "occlusion",
        "shapley", "random", "nearest",
    }  # fmt: skip
    for network, entry in scores["networks"].items():
        assert set(entry) == methods, network
        for stat in entry.values():
            assert stat["auroc"]["lo"] <= stat["auroc"]["mean"] <= stat["auroc"]["hi"]
            assert set(stat["by_kind"]) == {"win", "block", "forced_win", "defend"}
    # The headline numbers quoted in docs/current/ATTRIBUTION_EVAL.md.
    assert round(scores["networks"]["s2c8"]["shapley"]["auroc"]["mean"], 2) == 0.95
    assert round(scores["networks"]["s2c8"]["nearest"]["auroc"]["mean"], 2) == 0.78
    assert round(scores["networks"]["random"]["shapley"]["auroc"]["mean"], 2) == 0.49


def tree_nodes(node):
    for child in node["children"]:
        if "rest" not in child:
            yield child
            yield from tree_nodes(child)


def test_the_tree_is_the_busiest_part_of_the_real_search():
    moves = BLACK_WINS_AT_E4[:6]
    analysis = Analysis(UniformEvaluator(), moves, simulations=300)
    final = analysis.step(300)
    tree = final.tree
    assert tree["visits"] == 300
    # Below every node, children are the most visited first, and what is left out is counted.
    root = analysis.mcts.root

    def check(entry, node, depth, widths=(5, 3, 2, 2)):
        kids = entry["children"]
        real = [k for k in kids if "rest" not in k]
        assert len(real) <= widths[depth] if depth < 4 else not real
        visits = [k["visits"] for k in real]
        assert visits == sorted(visits, reverse=True)
        for k in real:
            child = node.children[tuple(k["move"])]
            assert k["visits"] == child.n_visits and k["visits"] >= 6  # 2% of 300
            assert k["value"] == pytest.approx(-child.Q, abs=1e-3)
            check(k, child, depth + 1)
        rest = [k for k in kids if "rest" in k]
        if rest:
            shown = sum(visits)
            assert rest[0]["visits"] == sum(c.n_visits for c in node.children.values()) - shown

    check(tree, root, 0)
    # The first branch at every level is the expected line, as far as the tree goes.
    branch, path = tree, []
    while [k for k in branch["children"] if "rest" not in k]:
        branch = branch["children"][0]
        path.append(tuple(branch["move"]))
    assert tuple(path) == final.line[: len(path)] and path


def test_the_tree_grows_with_the_search_and_travels_with_each_frame():
    snapshots = list(analyse(UniformEvaluator(), BLACK_WINS_AT_E4[:6], simulations=200, chunk=50))
    sizes = [sum(1 for _ in tree_nodes(s.tree)) for s in snapshots]
    assert sizes[0] == 0 and sizes[-1] > 0
    assert [s.tree["visits"] for s in snapshots] == [0, 50, 100, 150, 200]
    payload = model_payload(snapshots)
    assert [f["tree"]["visits"] for f in payload["frames"]] == [0, 50, 100, 150, 200]
    json.dumps(payload)
