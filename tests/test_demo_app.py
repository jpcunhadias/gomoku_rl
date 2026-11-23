"""The demo page runs end to end: with models, with none, and through a few moves."""

import sys
from pathlib import Path

import pytest
import torch

from model.policy_value_net import PolicyValueNet

pytest.importorskip("streamlit", reason="the demo page needs the 'demo' dependency group")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(Path(__file__).parent.parent / "demo" / "app.py")


@pytest.fixture(autouse=True)
def keep_main_module():
    """Streamlit runs the page as ``__main__`` and leaves it there.

    Anything that later spawns worker processes (the parallel self-play tests) would have
    them import the page as their main module, so put the real one back.
    """
    original = sys.modules.get("__main__")
    yield
    if original is not None:
        sys.modules["__main__"] = original


@pytest.fixture
def models_dir(tmp_path, monkeypatch):
    torch.manual_seed(0)
    for number in (201, 204, 208):
        torch.save(
            {"model_state_dict": PolicyValueNet(board_size=8).state_dict()},
            tmp_path / f"c1_cycle{number}_last.pth",
        )
    monkeypatch.setenv("GOMOKU_DEMO_MODELS", str(tmp_path))
    return tmp_path


def headings(app):
    return [m.value for m in app.markdown if m.value.startswith("####")]


def test_page_says_where_models_belong_when_there_are_none(tmp_path, monkeypatch):
    monkeypatch.setenv("GOMOKU_DEMO_MODELS", str(tmp_path / "nothing-here"))
    app = AppTest.from_file(APP, default_timeout=60).run()
    assert not app.exception
    assert "No trained models were found" in app.warning[0].value
    assert "GOMOKU_DEMO_MODELS" in app.warning[0].value


def test_page_opens_on_an_analysed_example(models_dir):
    app = AppTest.from_file(APP, default_timeout=120).run()
    assert not app.exception
    assert app.session_state.ply == 20 and len(app.session_state.moves) == 21
    assert any("Black to move. The agent plays" in h for h in headings(app))
    # The rules line names the win that is on the board in the first example.
    assert any("wins at once at **F1**" in m.value for m in app.markdown)
    # Every position of the example game was searched for the value chart.
    assert len(app.session_state.analyses) >= 21
    # The "why" section explains the right move and says how far to trust the method.
    assert any("Why the network wants the right move" in m.value for m in app.markdown)
    assert any("How far to trust it, measured" in m.value for m in app.markdown)
    assert app.selectbox(key="why_method").value == "shapley"


def test_why_section_says_when_a_checkpoint_was_not_measured(tmp_path, monkeypatch):
    torch.manual_seed(0)
    torch.save(
        {"model_state_dict": PolicyValueNet(board_size=8).state_dict()},
        tmp_path / "c1_cycle305_last.pth",
    )
    monkeypatch.setenv("GOMOKU_DEMO_MODELS", str(tmp_path))
    app = AppTest.from_file(APP, default_timeout=120).run()
    assert not app.exception
    assert any("Not measured for this checkpoint" in m.value for m in app.markdown)


def test_playing_and_stepping_through_a_game(models_dir):
    app = AppTest.from_file(APP, default_timeout=120).run()
    new_game = next(b for b in app.button if b.label == "New game")
    app = new_game.click().run()
    assert app.session_state.moves == [] and app.session_state.ply == 0

    play = next(b for b in app.button if b.label.startswith("Play "))
    app = play.click().run()
    assert not app.exception
    assert len(app.session_state.moves) == 1 and app.session_state.ply == 1
    assert any("White to move" in h for h in headings(app))

    back = next(b for b in app.button if b.label == "Step back")
    app = back.click().run()
    assert app.session_state.ply == 0 and len(app.session_state.moves) == 1
    assert any("Black to move" in h for h in headings(app))


def test_a_damaged_checkpoint_gets_a_plain_message(models_dir):
    (models_dir / "c1_cycle208_last.pth").write_text("not a checkpoint")
    app = AppTest.from_file(APP, default_timeout=60).run()
    assert not app.exception
    assert "could not be loaded" in app.error[0].value
