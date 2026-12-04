"""Optional early stop during decoding (model.loop_stop: true).

Every `every` new tokens, decode the text so far, parse the events and run the
stage-1 loop detector in truncate mode. Stop as soon as it fires, so the tokens
a loop would burn (up to max_new_tokens) are saved. The output then still goes
through the same parser; stage 1 removes the partial looped event(s).
Report tokens and seconds saved against the plain baseline.
"""

from __future__ import annotations

from ..method.loops import LoopSettings, detect_and_truncate
from ..method.pipeline import _settings
from ..parsing import parse_caption


def make_loop_stop(tokenizer, cfg: dict, every: int = 24):
    from transformers import StoppingCriteria, StoppingCriteriaList

    st = _settings(LoopSettings, (cfg.get("method") or {}).get("loops"))
    st.mode = "truncate"

    class LoopStop(StoppingCriteria):
        def __init__(self, n_prompt: int):
            self.n_prompt = n_prompt
            self.fired = None

        def __call__(self, input_ids, scores, **kwargs):
            import torch

            done = torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
            n_new = input_ids.shape[1] - self.n_prompt
            if n_new <= 0 or n_new % every:
                return done
            text = tokenizer.decode(input_ids[0, self.n_prompt:], skip_special_tokens=True)
            _, events, _, _ = parse_caption(text)
            _, log = detect_and_truncate(events, st)
            if log["fired"]:
                self.fired = log["fired"][0]
                done[:] = True
            return done

    def factory(n_prompt: int):
        return StoppingCriteriaList([LoopStop(n_prompt)])

    return factory
