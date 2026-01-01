"""Direct logit attribution, and the readout positions shared with repetition.ablate.

  capture.py    ComponentCapture: one teacher-forced pass -> per-head / attn-bias / MLP / embedding components
                of x_L at chosen positions (olmo2: post-norm with frozen rms), identities asserted in float32.
  positions.py  readouts (natural k=0..3, icl k=1..3, cycle_icl, nocycle, null) from stored behaviour rows.
  dla.py        frozen final-norm DLA (+ optional exact direct effect) -> long DataFrame per readout x component.

Typical use:
    rows, meta = positions.load_run(run_dir)
    prompts = positions.prompt_ids(tok, pool, ["raw32", "raw64", "icl"], spec.add_bos)
    ro = positions.build_readouts(rows, prompts, eos_id=tok.eos_token_id, bos=bos, vocab_size=V)
    df = dla.run_dla(model, spec, tok, ro.seqs, ro.table)
"""
from .capture import ComponentCapture, Components, component_labels, pad_batch
from .dla import FinalNorm, final_norm_params, readout_table, run_dla
from .positions import Readouts, build_readouts, load_run, prompt_ids, token_counts

__all__ = ["ComponentCapture", "Components", "component_labels", "pad_batch", "FinalNorm", "final_norm_params",
           "readout_table", "run_dla", "Readouts", "build_readouts", "load_run", "prompt_ids", "token_counts"]
