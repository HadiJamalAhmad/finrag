"""The default model is written once (finrag.models.DEFAULT_MODEL); everything that names
it follows. A default that differs between the API, the Modal deploy and the page would
answer the public with a model the README does not describe."""

import re
from pathlib import Path

from finrag import models
from finrag.config import Settings

ROOT = Path(__file__).resolve().parents[1]


def test_the_default_is_a_registered_self_hosted_model_pinned_in_the_lock():
    p = models.get(models.DEFAULT_MODEL)
    assert p.provider == "ollama", "the public default must not send questions to a vendor"
    assert p.model_id in (ROOT / "deploy" / "models.lock").read_text(encoding="utf-8")


def test_settings_default_to_it(monkeypatch):
    monkeypatch.delenv("FINRAG_MODEL", raising=False)
    assert Settings(sec_user_agent="x y@z").model == models.DEFAULT_MODEL


def test_the_modal_deploy_serves_it():
    # Read, not imported: importing modal_app needs the modal package and builds an image.
    src = (ROOT / "deploy" / "modal_app.py").read_text(encoding="utf-8")
    assert re.search(r'^DEFAULT_MODEL = "([^"]+)"', src, re.M).group(1) == models.DEFAULT_MODEL


def test_the_page_preselects_it():
    html = (ROOT / "web" / "index.html").read_text(encoding="utf-8")
    assert re.search(r'<option value="([^"]+)" selected>', html).group(1) == models.DEFAULT_MODEL
