"""Preserve alignment diagnostics in the verified FunASR installation."""

from pathlib import Path
import sysconfig
from textwrap import indent


def instrument_ctc_alignment(root: Path):
    nano = root / "funasr/models/fun_asr_nano"
    greedy_alignment = '''            target_ids = torch.tensor(
                self.ctc_tokenizer.encode(result["ctc_text"]), dtype=torch.int64
            )
            result["ctc_timestamps"] = forced_align(
                ctc_result["ctc_logits"], target_ids, self.blank_id
            )
'''
    updates = {
        nano / "tools/utils.py": [
            ("def forced_align(log_probs: torch.Tensor, targets: torch.Tensor, blank: int = 0):",
             "def forced_align(log_probs: torch.Tensor, targets: torch.Tensor, blank: int = 0, *, diagnostics=None):"),
            ("        assert log_probs.shape[1] >= targets.shape[1]\n",
             "        if log_probs.shape[1] < targets.shape[1]:\n"
             "            if diagnostics is not None:\n"
             "                diagnostics['reason'] = 'insufficient_ctc_frames'\n"
             "            return items\n"),
            ("    except Exception:\n        pass\n    return items\n",
             "    except Exception as error:\n"
             "        if diagnostics is not None:\n"
             "            diagnostics['reason'] = ('insufficient_ctc_frames'\n"
             "                                     if 'targets length is too long for CTC' in str(error)\n"
             "                                     else 'forced_alignment_exception')\n"
             "            diagnostics['error_type'] = type(error).__name__\n"
             "    if not items and diagnostics is not None and not diagnostics:\n"
             "        diagnostics['reason'] = 'no_aligned_tokens'\n"
             "    return items\n"),
        ],
        nano / "model.py": [
            (greedy_alignment, '            result["ctc_timestamps"] = []\n'
             '            if kwargs.get("output_ctc_timestamps", True):\n' + indent(greedy_alignment, "    ")),
            ('            result["timestamps"] = forced_align(ctc_result["ctc_logits"], target_ids, self.blank_id)\n',
             '            diagnostics = {}\n'
             '            result["timestamps"] = forced_align(ctc_result["ctc_logits"], target_ids, self.blank_id, diagnostics=diagnostics)\n'
             '            if not result["timestamps"]:\n'
             '                result["timestamp_alignment_failure"] = diagnostics\n'),
        ],
    }
    for file, replacements in updates.items():
        source = file.read_text()
        for before, after in replacements:
            if source.count(before) != 1:
                raise ValueError(f"Pinned Nano alignment source differs in {file.name}")
            source = source.replace(before, after, 1)
        file.write_text(source)


if __name__ == "__main__":
    instrument_ctc_alignment(Path(sysconfig.get_path("purelib")))
