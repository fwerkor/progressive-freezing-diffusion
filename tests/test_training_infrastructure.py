from pathlib import Path


def test_final_step_quality_probe_is_not_disabled():
    source = Path('v1/train_progressive.py').read_text()
    assert "and (step % args.quality_every == 0 or step == args.steps)" in source
    assert "step % args.quality_every == 0 and step != args.steps" not in source


def test_instruction_row_length_is_checked():
    source = Path('v1/train_progressive.py').read_text()
    assert "len(row['ids']) != args.length" in source
    assert "len(row['supervised']) != args.length" in source
