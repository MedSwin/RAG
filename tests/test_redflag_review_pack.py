import importlib.util
from pathlib import Path

from app.safety import redflags

spec = importlib.util.spec_from_file_location("pack", Path(__file__).resolve().parents[1] / "scripts" / "export_redflag_review.py")
pack = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pack)


def test_the_pack_lists_every_rule_and_reminder_and_never_marks_it_reviewed():
    text = pack.render()
    for rule in redflags.RULES:
        assert f"## {rule.rule_id}:" in text
        for name, _ in rule.diagnoses:
            assert name in text
    assert "Reviewed flag: False" in text
    assert redflags.REVIEWED is False
