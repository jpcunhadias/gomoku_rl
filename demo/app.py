"""
A page that shows how the Gomoku agent arrives at a move.

Run it from the project root:

    make demo            (or: uv run --group demo streamlit run demo/app.py)

It reads trained checkpoints (``*cycle{N}_last.pth``) from
checkpoints/server_baseline_2026-11-21/models, then checkpoints/models, then the three files
kept in demo/weights. Set GOMOKU_DEMO_MODELS to point somewhere else.
"""

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:  # `streamlit run demo/app.py` puts demo/ on the path, not the root
    sys.path.insert(0, str(ROOT))

import altair as alt  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from demo.boards import (  # noqa: E402
    boards,
    boards_payload,
    credit_panel,
    empty_model,
    fact_marks,
    model_payload,
)
from demo.engine import (  # noqa: E402
    BLACK,
    WHITE,
    analyse,
    board_from_moves,
    game_result,
    move_name,
    parse_move,
    value_for_black,
)
from demo.models import (  # noqa: E402
    MODELS_ENV,
    ModelInfo,
    find_models,
    load_card,
    load_evaluator,
    models_dir,
    training_stages,
)
from game.threats import (  # noqa: E402
    DEFAULT_MAX_MOVES,
    Facts,
    position_facts,
    winning_squares,
)

EXAMPLES_PATH = Path(__file__).resolve().parent / "examples.json"
SCORES_PATH = Path(__file__).resolve().parent / "attribution_scores.json"
# Attribution methods offered on the page, best measured first (docs/current/ATTRIBUTION_EVAL.md).
WHY_METHODS = {
    "shapley": "Shapley values",
    "expected_gradients": "Expected gradients (SHAP)",
    "occlusion": "One stone removed at a time",
    "integrated_gradients": "Integrated Gradients",
    "gradient_x_input": "Gradient × input",
}
WHY_KINDS = {
    "win": "one-move wins",
    "block": "forced blocks",
    "forced_win": "forced wins with fours",
    "defend": "threats to stop",
}
EMPTY_BOARD = "An empty board"
SIMULATION_CHOICES = (100, 400, 1600)
TRAINED_SIMULATIONS = 400
FRAMES = 16  # steps the search is recorded in, for the replay
REPLAY_SECONDS = 1.4  # must match REPLAY_MS in board.js
AUTO_CHOICES = ("Off", "Black", "White", "Both")
# Streamlit leaves a tall empty band above the first element. Pulling it in keeps both
# boards on a laptop screen without scrolling. Checked on Streamlit 1.67.
PAGE_CSS = "<style>.stMainBlockContainer{padding-top:2.5rem}</style>"
SIDE = {BLACK: "Black", WHITE: "White"}
# Series colours: the network is blue and the search is orange everywhere on the page.
SERIES = {"light": ("#2a78d6", "#eb6834"), "dark": ("#3987e5", "#d95926")}
CHROME = {
    "light": {"axis": "#c3c2b7", "muted": "#6f6d68", "ink": "#0b0b0b"},
    "dark": {"axis": "#383835", "muted": "#a3a199", "ink": "#f0efec"},
}


def signed(value: float) -> str:
    """A value on the agent's own scale, two decimals, with a real minus sign."""
    text = f"{abs(value):.2f}"
    if text == "0.00":
        return text
    return ("+" if value > 0 else "−") + text


def names(moves) -> str:
    return ", ".join(move_name(m) for m in moves)


# --------------------------------------------------------------------------- state


@st.cache_resource(show_spinner=False)
def evaluator_for(path: str):
    return load_evaluator(Path(path))


@st.cache_data(show_spinner=False)
def examples() -> list[dict]:
    if not EXAMPLES_PATH.is_file():
        return []
    with open(EXAMPLES_PATH) as f:
        return json.load(f)


def load_position(title: str) -> None:
    """Put the chosen starting position on the board."""
    state = st.session_state
    chosen = next((e for e in examples() if e["title"] == title), None)
    if chosen is None:
        state.moves, state.ply, state.about = [], 0, None
    else:
        state.moves = [parse_move(name) for name in chosen["moves"]]
        state.ply = int(chosen["ply"])
        state.about = chosen.get("about")
    state.auto = "Off"


def play(move) -> None:
    """Play ``move`` in the position on screen, dropping any later moves it replaces."""
    state = st.session_state
    move = (int(move[0]), int(move[1]))
    if state.ply < len(state.moves) and tuple(state.moves[state.ply]) == move:
        state.ply += 1
        return
    state.moves = [*state.moves[: state.ply], move]
    state.ply = len(state.moves)
    state.about = None


def go_to(ply: int) -> None:
    st.session_state.ply = max(0, min(len(st.session_state.moves), int(ply)))
    st.session_state.auto = "Off"


def new_game() -> None:
    st.session_state.update(moves=[], ply=0, about=None, start=EMPTY_BOARD)


def analysis(model: ModelInfo, prefix: tuple, simulations: int):
    """The recorded search of one position by one model (snapshots, seconds), cached."""
    cache = st.session_state.setdefault("analyses", {})
    key = (model.name, simulations, prefix)
    if key not in cache:
        started = time.perf_counter()
        chunk = max(1, simulations // FRAMES)
        snapshots = list(analyse(evaluator_for(str(model.path)), prefix, simulations, chunk))
        cache[key] = (snapshots, time.perf_counter() - started)
    return cache[key]


def is_analysed(model: ModelInfo, prefix: tuple, simulations: int) -> bool:
    return (model.name, simulations, prefix) in st.session_state.get("analyses", {})


# --------------------------------------------------------------------------- pieces


def rating_text(card: dict, name: str) -> str | None:
    entry = card["models"].get(name)
    if not entry:
        return None
    return f"rating {entry['rating']:.0f} ({entry['rating_lo']:.0f} to {entry['rating_hi']:.0f})"


def sidebar(models: list[ModelInfo], card: dict):
    state = st.session_state
    with st.sidebar:
        st.subheader("Agent")
        seeds = sorted({m.seed for m in models})
        if len(seeds) > 1:
            seed = st.segmented_control(
                "Training run",
                seeds,
                default=2 if 2 in seeds else seeds[0],
                format_func=lambda s: f"Seed {s}",
                required=True,
                help="Runs with the same settings and different random seeds.",
            )
        else:
            seed = seeds[0]
        cycles = [m.cycle for m in models if m.seed == seed]
        if len(cycles) > 1:
            cycle = st.select_slider(
                "Training cycle",
                cycles,
                value=cycles[-1],
                help="Each cycle is 400 games of self-play followed by training on them.",
            )
        else:
            cycle = cycles[0]
        model = next(m for m in models if m.seed == seed and m.cycle == cycle)
        rating = rating_text(card, model.name)
        if rating:
            anchors = card["anchors"]
            st.caption(
                f"{rating.capitalize()}. On the same scale, random play is 0 and a bot that "
                f"only takes wins and blocks losses is {anchors['tactical']['rating']:.0f}."
            )

        simulations = st.segmented_control(
            "Simulations per move",
            SIMULATION_CHOICES,
            default=TRAINED_SIMULATIONS,
            required=True,
            help=f"How many lines the search tries before moving. It was trained and rated "
            f"with {TRAINED_SIMULATIONS}.",
        )
        st.selectbox(
            "Agent plays by itself as",
            AUTO_CHOICES,
            key="auto",
            help="Off: you step through by hand. Black or White: it answers your moves "
            "with that colour. Both: it plays a whole game against itself.",
        )

        st.subheader("Position")
        st.selectbox(
            "Start from",
            [e["title"] for e in examples()] + [EMPTY_BOARD],
            key="start",
            on_change=lambda: load_position(state.start),
        )
        if state.get("about"):
            st.caption(state.about)
    return model, simulations


def headline(final) -> None:
    side = SIDE[final.to_move]
    choice, guess = move_name(final.choice), move_name(final.first_guess)
    if choice == guess:
        verdict = f"The agent plays **{choice}**, which was also its first guess."
    else:
        verdict = f"The agent plays **{choice}**; its first guess was **{guess}**."
    st.markdown(f"#### {side} to move. {verdict}")


def conclusion(final, model: ModelInfo, card: dict, simulations: int, seconds: float) -> None:
    side = SIDE[final.to_move]
    st.markdown(
        f"After searching it values the position at **{signed(final.search_value)}** for "
        f"{side}; the network alone said {signed(final.net_value)}. The scale runs from "
        "−1 (sure to lose) to +1 (sure to win). It is the agent's own estimate, not a "
        "probability."
    )
    parts = [f"Model {model.name}: seed {model.seed}, cycle {model.cycle}"]
    rating = rating_text(card, model.name)
    if rating:
        parts.append(rating)
    parts.append(f"{simulations} simulations, searched in {seconds:.1f} s")
    st.caption(" · ".join(parts))


@st.cache_data(show_spinner=False, max_entries=1024)
def facts_for(prefix: tuple) -> Facts:
    """What the rules settle about the position after ``prefix`` (game/threats.py)."""
    return position_facts(board_from_moves(prefix))


def line_text(board, line, attacker: int) -> str:
    """A forced line in words: each four with the reply it forces, then the five."""
    state = board.clone()
    state.current_player = attacker
    defender = SIDE[3 - attacker]
    steps = []
    for i in range(0, len(line), 2):
        move = line[i]
        state.apply_move(*move)
        if i == len(line) - 1:
            steps.append(f"**{move_name(move)}** makes five")
            break
        if len(winning_squares(state, attacker)) >= 2:
            steps.append(f"**{move_name(move)}** makes two threats at once")
        else:
            steps.append(f"**{move_name(move)}** ({defender} must answer {move_name(line[i + 1])})")
        state.apply_move(*line[i + 1])
    if len(steps) == 1:
        return steps[0]
    return ", ".join(steps[:-1]) + ", then " + steps[-1]


def rules_check(board, facts: Facts, choice) -> None:
    """Say what the rules alone settle about this position, and whether the agent agrees."""
    mover, other = board.current_player, 3 - board.current_player
    side, them = SIDE[mover], SIDE[other]
    agrees = choice in facts.squares

    def badge(good: str, bad: str, bad_colour: str = "red") -> str:
        if agrees:
            return f":green-badge[:material/check: {good}]"
        icon = "close" if bad_colour == "red" else "remove"
        return f":{bad_colour}-badge[:material/{icon}: {bad}]"

    if facts.kind == "win":
        text = f"{side} wins at once at **{names(facts.squares)}**."
        text += " " + badge("the agent takes it", "the agent does not take it")
    elif facts.kind == "lost":
        text = (
            f"{them} threatens to win at **{names(facts.squares)}**. One move cannot block "
            "both, so the position is lost against correct play."
        )
    elif facts.kind == "block":
        text = (
            f"{them} wins next move at **{names(facts.squares)}** unless {side} plays there. "
            + badge("the agent blocks it", "the agent does not block it")
        )
    elif facts.kind == "forced_win":
        text = (
            f"{side} can force a win in {facts.moves} moves with fours: "
            f"{line_text(board, facts.line, mover)}."
        )
        if len(facts.squares) > 1:
            text += f" Moves that start a forced win: {names(facts.squares)}."
        started = "the agent starts one" if len(facts.squares) > 1 else "the agent starts it"
        text += " " + badge(started, "the agent plays a different move", "orange")
    elif facts.kind == "defend":
        text = (
            f"if it were {them}'s turn, {them} could force a win in {facts.moves} moves with "
            f"fours: {line_text(board, facts.line, other)}."
        )
        if not facts.squares:
            text += " No move stops it, so the position is lost against correct play."
        else:
            count = len(facts.squares)
            listed = f": **{names(facts.squares)}**" if count <= 8 else ""
            text += f" {count} {'move stops' if count == 1 else 'moves stop'} it{listed}. "
            text += badge("the agent's move stops it", "the agent's move does not stop it")
    else:
        st.caption(
            "By the rules alone, neither side can force a win with fours within "
            f"{DEFAULT_MAX_MOVES} moves. Slower threats, such as open threes, are not checked."
        )
        return
    st.markdown("By the rules alone, " + text)


AGREEMENT_COLUMN = {
    "win": "Takes the win",
    "block": "Blocks it",
    "forced_win": "Starts a forced win",
    "defend": "Stops the threat",
}


def candidates_table(final) -> None:
    side = SIDE[final.to_move]
    rows = [
        {
            "Square": move_name(c["move"]),
            "First guess": round(100 * c["prior"]),
            "Search": round(100 * c["visit_share"]),
            "Value": "not searched" if c["value"] is None else signed(c["value"]),
        }
        for c in final.candidates(6)
        if c["visits"] or c["prior"] >= 0.01
    ]
    theme = st.context.theme.type or "light"
    st.dataframe(
        rows,
        hide_index=True,
        column_config={
            "Square": st.column_config.TextColumn(width="small"),
            "First guess": st.column_config.ProgressColumn(
                format="%d%%",
                min_value=0,
                max_value=100,
                width="small",
                color=SERIES[theme][0],
                help="Share of the network's guess on this square, before any search.",
            ),
            "Search": st.column_config.ProgressColumn(
                format="%d%%",
                min_value=0,
                max_value=100,
                width="small",
                color=SERIES[theme][1],
                help="Share of the simulations that started with this move. The agent "
                "plays the square with the most.",
            ),
            "Value": st.column_config.TextColumn(
                width="small",
                alignment="right",
                help=f"What the search thinks the position is worth to {side} after this "
                "move, from −1 (sure to lose) to +1 (sure to win).",
            ),
        },
    )
    st.caption(
        f"The squares the search tried most, six at the most. Value is for {side}, after the move."
    )


def value_chart(points: list[dict], ply: int) -> alt.Chart:
    theme = st.context.theme.type or "light"
    chrome, (net_colour, search_colour) = CHROME[theme], SERIES[theme]
    frame = pd.DataFrame(points)
    last = max(1, int(frame["Moves played"].max()))
    x = alt.X(
        "Moves played:Q",
        scale=alt.Scale(domain=[0, last], nice=False),
        title="Moves played",
        axis=alt.Axis(
            tickMinStep=1, grid=False, domainColor=chrome["axis"], tickColor=chrome["axis"]
        ),
    )
    y = alt.Y(
        "Value for Black:Q",
        scale=alt.Scale(domain=[-1, 1]),
        axis=alt.Axis(
            values=[-1, -0.5, 0, 0.5, 1],
            labelExpr="datum.value == 1 ? '+1 Black wins' : datum.value == -1 ? "
            "'−1 White wins' : datum.value == 0 ? '0' : ''",
            title=None,
            domain=False,
            ticks=False,
            gridColor=chrome["axis"],
            gridOpacity=0.45,
        ),
    )
    colour = alt.Color(
        "Estimate:N",
        scale=alt.Scale(
            domain=["Network alone", "After search"], range=[net_colour, search_colour]
        ),
        legend=alt.Legend(orient="top", title=None, symbolType="stroke", symbolStrokeWidth=3),
    )
    tooltip = [
        alt.Tooltip("Moves played:Q"),
        alt.Tooltip("To move:N"),
        alt.Tooltip("Estimate:N"),
        alt.Tooltip("Value for Black:Q", format="+.2f"),
        alt.Tooltip("Agent plays:N"),
    ]
    base = alt.Chart(frame)
    lines = base.mark_line(strokeWidth=2, strokeJoin="round", strokeCap="round").encode(
        x, y, colour
    )
    dots = base.mark_point(size=50, filled=True, opacity=1).encode(x, y, colour)
    targets = base.mark_point(size=500, opacity=0).encode(x, y, tooltip=tooltip)
    zero = (
        alt.Chart(pd.DataFrame({"y": [0]}))
        .mark_rule(color=chrome["muted"], strokeWidth=1)
        .encode(y="y:Q")
    )
    here = (
        alt.Chart(pd.DataFrame({"x": [ply]}))
        .mark_rule(color=chrome["ink"], strokeWidth=1)
        .encode(x=alt.X("x:Q", title="Moves played"))
    )
    return (zero + here + lines + dots + targets).properties(height=250)


def value_section(model: ModelInfo, simulations: int, slot) -> None:
    """Fill ``slot`` with the value estimates over the game, searching positions as needed."""
    state = st.session_state
    moves = state.moves
    plies = [p for p in range(len(moves) + 1) if not board_from_moves(moves[:p]).is_terminal()]
    missing = [p for p in plies if not is_analysed(model, tuple(moves[:p]), simulations)]
    with slot.container():
        st.markdown("##### Value estimate over the game")
        if missing:
            bar = st.progress(
                0.0, text=f"Searching the other {len(missing)} positions of this game…"
            )
            for done, p in enumerate(missing, start=1):
                analysis(model, tuple(moves[:p]), simulations)
                bar.progress(
                    done / len(missing), text=f"Searched {done} of {len(missing)} positions…"
                )
            bar.empty()
        points = []
        for p in plies:
            final = analysis(model, tuple(moves[:p]), simulations)[0][-1]
            for label, value in (
                ("Network alone", final.net_value),
                ("After search", final.search_value),
            ):
                points.append(
                    {
                        "Moves played": p,
                        "Estimate": label,
                        "Value for Black": value_for_black(value, final.to_move),
                        "To move": SIDE[final.to_move],
                        "Agent plays": move_name(final.choice),
                    }
                )
        st.altair_chart(
            value_chart(points, state.ply),
            alt="Line chart of the agent's value estimate for Black after each move, "
            "from the network alone and after search.",
        )
        st.caption(
            "Each point is the agent's estimate of the position before that move, turned "
            "so that up is good for Black. The vertical line is the position on the board."
        )


@st.cache_data(show_spinner=False)
def attribution_scores() -> dict:
    if not SCORES_PATH.is_file():
        return {"networks": {}}
    with open(SCORES_PATH) as f:
        return json.load(f)


@st.cache_resource(show_spinner=False)
def why_background():
    """Real positions to compare against, for expected gradients: every position of the
    example games, 32 of them picked with a fixed seed."""
    import numpy as np
    import torch

    from game.encoder import board_to_tensor

    prefixes = []
    for example in examples():
        moves = [parse_move(m) for m in example["moves"]]
        prefixes += [moves[:ply] for ply in range(2, len(moves))]
    rng = np.random.default_rng(0)
    chosen = rng.choice(len(prefixes), size=min(32, len(prefixes)), replace=False)
    boards_ = [board_from_moves(prefixes[i]) for i in sorted(chosen)]
    return torch.stack([board_to_tensor(b, b.current_player).float() for b in boards_])


def credit_for(model: ModelInfo, prefix: tuple, targets: tuple, method: str):
    """One attribution map, cached per model, position, target set and method."""
    from explain.attribution import METHODS, problem

    cache = st.session_state.setdefault("credits", {})
    key = (model.name, prefix, targets, method)
    if key not in cache:
        network = evaluator_for(str(model.path)).model
        p = problem(network, board_from_moves(prefix), list(targets))
        grid = METHODS[method](p, background=why_background(), seed=0)
        cache[key] = (grid, float(p.value(p.x.unsqueeze(0))[0]), p.stones)
    return cache[key]


def percent_interval(stat) -> str:
    return f"{stat['mean']:.0%} ({stat['lo']:.0%} to {stat['hi']:.0%})"


def why_section(model: ModelInfo, prefix: tuple, board, facts: Facts, marks) -> None:
    """The network's reasons for the right move, as one attribution method sees them, with
    how far that method was measured to agree with the rules."""
    import numpy as np

    from explain.metrics import localisation

    if facts.kind not in WHY_KINDS or not facts.squares or not facts.evidence:
        return
    st.markdown("##### Why the network wants the right move")
    left, right = st.columns([5, 6], gap="large")
    with right:
        options: list[str] = list(WHY_METHODS)
        chosen = st.selectbox(
            "Explanation method",
            options,
            format_func=lambda name: WHY_METHODS[name],
            key="why_method",
            help="Each method gives every stone a share of the credit for the move. They were "
            "scored against the rules on 600 positions; the best measured is first.",
        )
        method: str = chosen or options[0]
    targets = tuple(sorted(facts.squares))
    with st.spinner(f"Working out {WHY_METHODS[method].lower()} for the stones on the board…"):
        grid, log_p, stones = credit_for(model, prefix, targets, method)
    right_moves = names(facts.squares)
    with left:
        boards(
            boards_payload(
                "why",
                prefix,
                [empty_model(board.board_size)],
                [
                    credit_panel(
                        WHY_METHODS[method],
                        f"credit for {right_moves}",
                        grid,
                        facts.evidence,
                    )
                ],
                compact=True,
                marks=marks,
            )
        )
    with right:
        st.markdown(
            f"The network gives the right {'move' if len(facts.squares) == 1 else 'moves'} "
            f"({right_moves}) **{np.exp(log_p):.0%}** of its first guess. Violet stones push it "
            "towards them, grey stones away; the dashed rings are the stones the rules say "
            "the threat is built from."
        )
        scores = attribution_scores()["networks"].get(model.name)
        if scores and method in scores:
            mine, nearest = scores[method], scores["nearest"]
            kind_stat = mine["by_kind"].get(facts.kind)
            text = (
                f"**How far to trust it, measured.** On 600 positions with this checkpoint, "
                f"this method ranked a stone of the threat above another stone "
                f"{percent_interval(mine['auroc'])} of the time"
            )
            if kind_stat:
                text += f"; in {WHY_KINDS[facts.kind]} like this one, {kind_stat['mean']:.0%}"
            text += (
                f". Ranking stones by distance to the move, without looking at the network, "
                f"scores {nearest['auroc']['mean']:.0%}; a coin flip, 50%."
            )
            st.markdown(text)
        else:
            tested = ", ".join(sorted(n for n in attribution_scores()["networks"] if n != "random"))
            st.markdown(
                f"**Not measured for this checkpoint.** The methods were scored with {tested} "
                "(seed 2 at cycles 1, 4 and 8); pick one of those to see how far to trust the map."
            )
        here = localisation(grid, stones, facts.evidence)
        k = len(facts.evidence)
        hits = round(here["top_k"] * k)
        st.caption(
            f"In this position, {hits} of the {k} stones it credits most are part of the "
            f"threat. Credit describes what this network responds to, not whether it is right: "
            "at cycle 1 the maps are faithful to the network and still agree with the rules "
            "less than the distance ranking does."
        )


def stages_section(models, model, card, prefix, simulations, board, facts, marks) -> None:
    stages = training_stages(models, model.seed)
    if len(stages) < 2:
        return
    st.markdown("##### The same position at different stages of training")
    with st.spinner(f"Searching this position with {len(stages)} checkpoints…"):
        finals = [analysis(m, prefix, simulations)[0] for m in stages]
    side = SIDE[board.current_player]
    panels = []
    for index, stage in enumerate(stages):
        entry = card["models"].get(stage.name)
        panels.append(
            {
                "model": index,
                "show": "search",
                "hue": "search",
                "line": False,
                "title": f"Cycle {stage.cycle}",
                "subtitle": f"rating {entry['rating']:.0f}" if entry else "",
            }
        )
    boards(
        boards_payload(
            "stages",
            prefix,
            [model_payload(snapshots[-1:]) for snapshots in finals],
            panels,
            compact=True,
            marks=marks,
        )
    )
    rows = []
    for stage, snapshots in zip(stages, finals, strict=True):
        final = snapshots[-1]
        row = {
            "Checkpoint": f"Cycle {stage.cycle}",
            "First guess": move_name(final.first_guess),
            "Plays": move_name(final.choice),
            "Value, network alone": signed(final.net_value),
            "Value, after search": signed(final.search_value),
        }
        column = AGREEMENT_COLUMN.get(facts.kind)
        if column and facts.squares:
            row[column] = "yes" if final.choice in facts.squares else "no"
        rows.append(row)
    st.dataframe(
        rows,
        hide_index=True,
        column_config={
            "Value, network alone": st.column_config.TextColumn(alignment="right"),
            "Value, after search": st.column_config.TextColumn(alignment="right"),
        },
    )
    st.caption(
        f"Each checkpoint of seed {model.seed} searched this position with {simulations} "
        f"simulations. Values are for {side}, who is to move."
    )


def about_section(models, model, card, simulations) -> None:
    with st.expander("About these models and numbers"):
        st.markdown(
            f"""
**What the page shows.** A small residual network (5 blocks, 64 channels) looks at the board
and returns two things: a guess at where to play, drawn in blue, and a value for the
position. A tree search then tries {simulations} lines of play, steered by those two
outputs, and the agent plays the square the search went through most, drawn in orange. These
are the numbers the move is chosen from, not an explanation worked out afterwards, so they
cannot disagree with what the agent does. Whether the agent is *right* is a separate
question: the marks on the squares (win, block, forced, stops) come from the rules alone,
for comparison.

**Training.** Self-play only, with no human games: three runs with different random seeds,
each 8 cycles of 400 games at {TRAINED_SIMULATIONS} simulations per move, on an 8×8 board
where five in a row wins. The checkpoints and every number below come from the run
"{card.get("source", {}).get("run", "unknown")}".
"""
        )
        source = card.get("source", {})
        rated = [m for m in models if m.seed == model.seed and m.name in card["models"]]
        if rated:
            rows = [
                {
                    "Player": {
                        "random": "Random moves",
                        "search": "Search with no network",
                        "tactical": "Takes wins, blocks losses, else random",
                    }.get(name, name),
                    "Rating": round(entry["rating"]),
                    "Low": round(entry["rating_lo"]),
                    "High": round(entry["rating_hi"]),
                }
                for name, entry in card["anchors"].items()
            ]
            for m in rated:
                entry = card["models"][m.name]
                rows.append(
                    {
                        "Player": f"Seed {m.seed}, cycle {m.cycle}"
                        + (" (shown)" if m.name == model.name else ""),
                        "Rating": round(entry["rating"]),
                        "Low": round(entry["rating_lo"]),
                        "High": round(entry["rating_hi"]),
                    }
                )
            st.markdown(
                f"**Strength.** Ratings fitted to {source.get('matches', 'all')} matches "
                f"({source.get('games', 0):,} games) between every checkpoint and three fixed "
                "opponents, on one scale with random play at 0. A gap of 200 points means "
                "scoring about three games in four."
            )
            st.dataframe(rows, hide_index=True, width="content", height=35 * (len(rows) + 1) + 3)
            st.caption(
                "Low and High are a 95% interval from resampling the openings. Where one "
                "player won nearly every game against another, the gap is a lower bound."
            )
        measured = [
            (m, card["models"][m.name]["value"])
            for m in rated
            if card["models"][m.name].get("value")
        ]
        if measured:
            own = next((v for m, v in measured if m.name == model.name), None)
            reference, value = (model, own) if own else measured[-1]
            lead = (
                "this checkpoint"
                if own
                else f"the checkpoint before it (cycle {reference.cycle}; the last cycle has "
                "no later games to be tested on)"
            )
            st.markdown(
                f"**How far to trust the value.** On {value['games']} games it had not "
                f"trained on, {lead} was shown pairs of positions with the same colour to "
                f"move whose games ended differently, and gave the higher value to the better "
                f"one {value['concordance']:.0%} of the time "
                f"({value['concordance_lo']:.0%} to {value['concordance_hi']:.0%}; a coin "
                "flip is 50%). It is overconfident: its values sit further from 0 than the "
                "results justify. Read the value as a ranking of positions, not as a chance "
                "of winning."
            )
        st.markdown(
            f"""
**Limits.** Each position is searched from an empty tree here; in a match the agent also
keeps the part of its previous search that still applies. The marks from the rules come from
a solver that knows only wins forced by a chain of fours, up to {DEFAULT_MAX_MOVES} moves:
what it reports is certain, but a position it calls quiet may still hold a slower forced win,
for instance one built with open threes. The expected line stops where the search looked
fewer than a handful of times, and its later moves rest on little evidence.
"""
        )


# --------------------------------------------------------------------------- page


def main() -> None:
    st.set_page_config(page_title="How a Gomoku agent chooses its move", layout="wide")
    state = st.session_state
    directory = models_dir()
    models = find_models(directory)
    card = load_card()

    st.html(PAGE_CSS)
    st.header("How a Gomoku agent chooses its move", anchor=False)
    st.caption(
        "An agent that learned five-in-a-row on an 8×8 board only by playing against itself. "
        "Blue is where its network guesses at a glance; orange is where it ends up after "
        "searching ahead. Click a square to play a move yourself."
    )

    if not models:
        st.warning(
            f"No trained models were found in `{directory}`.\n\n"
            "The page needs checkpoint files named like `c1_cycle208_last.pth`. Copy them "
            f"there, or start the page with `{MODELS_ENV}=/path/to/models make demo`."
        )
        return

    if "moves" not in state:
        titles = [e["title"] for e in examples()]
        state.start = titles[0] if titles else EMPTY_BOARD
        load_position(state.start)

    model, simulations = sidebar(models, card)
    prefix = tuple(tuple(m) for m in state.moves[: state.ply])
    board = board_from_moves(prefix)
    result = game_result(board)

    try:
        evaluator_for(str(model.path))
    except Exception as error:  # a damaged or foreign checkpoint file
        st.error(
            f"The checkpoint `{model.path.name}` could not be loaded. Pick another training "
            "cycle in the sidebar, or replace the file."
        )
        with st.expander("Details"):
            st.code(str(error))
        return

    if result is None:
        fresh = not is_analysed(model, prefix, simulations)
        with st.spinner(f"Searching {simulations} simulations with {model.name}…"):
            snapshots, seconds = analysis(model, prefix, simulations)
        final = snapshots[-1]
        headline(final)
    else:
        final, fresh = None, False
        outcome = {
            "black": "Black has five in a row and wins.",
            "white": "White has five in a row and wins.",
            "draw": "The board is full: a draw.",
        }[result]
        st.markdown(f"#### {outcome}")
        st.caption("Step back to see how the agent judged the positions before this one.")

    with st.container(horizontal=True, vertical_alignment="bottom"):
        if final is not None:
            st.button(
                f"Play {move_name(final.choice)} for {SIDE[final.to_move]}",
                icon=":material/play_arrow:",
                on_click=play,
                args=(final.choice,),
                help="Play the agent's choice.",
            )
        st.button("Step back", on_click=go_to, args=(state.ply - 1,), disabled=state.ply == 0)
        st.button(
            "Step forward",
            on_click=go_to,
            args=(state.ply + 1,),
            disabled=state.ply >= len(state.moves),
        )
        st.button("New game", on_click=new_game, disabled=not state.moves)
        played_text = (
            f"{state.ply} of {len(state.moves)} moves on the board"
            if state.moves
            else "No moves yet"
        )
        st.caption(played_text)

    facts, marks = Facts("none"), []
    if final is not None:
        facts = facts_for(prefix)
        marks = fact_marks(facts, board.current_player)
        payload = boards_payload(
            "main",
            prefix,
            [model_payload(snapshots)],
            [
                {
                    "model": 0,
                    "show": "prior",
                    "hue": "net",
                    "title": "First guess",
                    "subtitle": "the network alone, before any search",
                    "scale": "of its guess",
                },
                {
                    "model": 0,
                    "show": "search",
                    "hue": "search",
                    "progress": True,
                    "title": "After search",
                    "scale": "of the simulations",
                },
                {
                    "model": 0,
                    "show": "tree",
                    "title": "The search tree",
                    "alt": "The busiest branches of the search, as a tree from the current "
                    "position: one column per move ahead, node size by simulations.",
                },
            ],
            interactive=True,
            animate=True,
            marks=marks,
        )
    else:
        payload = boards_payload(
            "main",
            prefix,
            [empty_model(board.board_size)],
            [{"model": 0, "show": "prior", "hue": "net", "title": "Final position", "plain": True}],
        )
    clicked = boards(payload)
    if clicked is not None and result is None and board.is_legal_move(*clicked):
        play(clicked)
        st.rerun()

    if final is not None:
        rules_check(board, facts, final.choice)

    if final is not None:
        left, right = st.columns(2, gap="large")
        with left:
            st.markdown("##### What it concluded")
            conclusion(final, model, card, simulations, seconds)
            candidates_table(final)
        with right:
            chart_slot = st.empty()
    else:
        chart_slot = st.empty()
    if state.moves:
        value_section(model, simulations, chart_slot)

    auto = state.get("auto", "Off")
    at_end = state.ply == len(state.moves)
    if final is not None and at_end and auto in ("Both", SIDE[final.to_move]):
        # Let the replay of this search finish on screen before the next move replaces it.
        time.sleep((REPLAY_SECONDS if fresh else 0.0) + 0.6)
        play(final.choice)
        st.rerun()

    if final is not None:
        why_section(model, prefix, board, facts, marks)
        stages_section(models, model, card, prefix, simulations, board, facts, marks)
    about_section(models, model, card, simulations)


# Streamlit runs this file as __main__. The guard matters for anything that re-imports the
# main module under another name, as multiprocessing's spawned workers do.
if __name__ == "__main__":
    main()
