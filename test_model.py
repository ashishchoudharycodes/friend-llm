"""Evaluation suite for FriendLLMV42 (CLI report and pytest).

CLI:
    python test_model.py
    python test_model.py --replay-only --seed 42
    python test_model.py --best-of-n 4 --seed 42

Pytest:
    pytest -v -s
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import torch

from model_runtime import (
    DEFAULT_CHECKPOINT_PATH,
    ConversationMemory,
    FriendChatSession,
    _has_farewell,
    check_gender_violation,
    is_hinglish,
    load_checkpoint_bundle,
)

REPLAY_10_TURNS = [
    "hello",
    "abhi mein kaam kar rahi hu",
    "mera naam yaad rakha?",
    "mera naam anshul h",
    "mera naam kya hai?",
    "haha",
    "aaj fail ho gaya",
    "kya bol rahe ho?",
    "bro mood off hai",
    "ok bye",
]


@dataclass
class EvalRow:
    group: str
    case: str
    passed: bool
    metric: str
    sec_per_reply: Optional[float]
    tok_per_sec: Optional[float]
    detail: str


def _seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _format_table(rows: List[EvalRow]) -> str:
    headers = ["Status", "Group", "Case", "Key Metric", "s/reply", "tok/s", "Output / Detail"]
    data = []
    for r in rows:
        status = "PASS" if r.passed else "FAIL"
        spr = f"{r.sec_per_reply:.2f}" if r.sec_per_reply is not None else "-"
        tps = f"{r.tok_per_sec:.1f}" if r.tok_per_sec is not None else "-"
        detail = r.detail.replace("\n", " ")
        if len(detail) > 88:
            detail = detail[:85] + "..."
        data.append([status, r.group, r.case, r.metric, spr, tps, detail])

    widths = [len(h) for h in headers]
    for d in data:
        for i, val in enumerate(d):
            widths[i] = max(widths[i], len(val))

    def fmt_line(cols: List[str]) -> str:
        return " | ".join(c.ljust(widths[i]) for i, c in enumerate(cols))

    sep = "-+-".join("-" * w for w in widths)
    lines = [fmt_line(headers), sep]
    lines.extend(fmt_line(d) for d in data)
    return "\n".join(lines)


def run_10_turn_replay(
    session: FriendChatSession,
    gender: str = "male",
    bond: int = 4,
    gap: str = "now",
    best_of_n: Optional[int] = None,
    seed: int = 42,
    verbose: bool = True,
) -> List[Tuple[str, object]]:
    session.reset()
    session.set_settings(gender=gender, bond=bond, gap=gap)
    _seed(seed)
    n_cands = session.default_best_of_n if best_of_n is None else best_of_n
    results = []
    if verbose:
        print(f"\n=== 10-Turn Chat Replay (gender={gender}, bond={bond}, N={n_cands}, seed={seed}) ===")
    for i, msg in enumerate(REPLAY_10_TURNS, start=1):
        res = session.reply(msg, best_of_n=n_cands)
        results.append((msg, res))
        if verbose:
            top2 = ", ".join(f"{k}:{v:.2f}" for k, v in res.top_emotions[:2])
            print(
                f"T{i:02d} USER: {msg}\n"
                f"    BOT : {res.reply}\n"
                f"    META: src={res.source} val={res.affect['valence']:+.2f} "
                f"emp={res.affect['empathy_need']:.2f} warm={res.affect['warmth']:.2f} "
                f"top=({top2}) name={session.memory.user_name or '-'} "
                f"{res.elapsed_sec:.2f}s {res.tokens_per_sec:.1f}tok/s"
            )
    return results


def run_all_evaluations(
    checkpoint_path: Path = DEFAULT_CHECKPOINT_PATH,
    device: Optional[str] = None,
    best_of_n: Optional[int] = None,
    seed: int = 42,
    verbose: bool = True,
) -> Tuple[List[EvalRow], dict]:
    rows: List[EvalRow] = []

    model, tok, meta = load_checkpoint_bundle(checkpoint_path, device=device)
    session = FriendChatSession(model=model, tokenizer=tok, meta=meta, best_of_n=best_of_n)
    n_cands = session.default_best_of_n

    tied = model.lm_head.weight.data_ptr() == model.tok_emb.weight.data_ptr()
    param_m = meta["param_count"] / 1e6
    strict_ok = (
        len(meta["load_info"].missing_keys) == 0
        and len(meta["load_info"].unexpected_keys) == 0
        and tied
        and 28.8 < param_m < 29.0
    )
    rows.append(
        EvalRow(
            group="Checkpoint",
            case="strict_load & tying",
            passed=strict_ok,
            metric=f"{param_m:.2f}M tied={tied}",
            sec_per_reply=None,
            tok_per_sec=None,
            detail=f"device={session.device.type} dtype={session.dtype} N={n_cands} fmt={meta['format']}",
        )
    )

    with torch.inference_mode():
        sample_ids = session._build_prefix("tu abhi kya kar raha hai?", gender="male", bond=4, gap="now")
        full_t = torch.tensor([sample_ids], dtype=torch.long, device=session.device)
        emo_vec, _ = model.probe_emotion(full_t, token_pos=-2)
        logits_full = model(full_t, fixed_emo_vec=emo_vec)
        logits_prefill, kvs = model(full_t[:, :-3], fixed_emo_vec=emo_vec, use_cache=True)
        step_logits = []
        for pos in range(-3, 0):
            tok_step = full_t[:, pos : pos + 1 if pos != -1 else None]
            sl, kvs = model(tok_step, fixed_emo_vec=emo_vec, past_kvs=kvs, use_cache=True)
            step_logits.append(sl)
        logits_cached = torch.cat([logits_prefill] + step_logits, dim=1)
        max_diff = float((logits_full.float() - logits_cached.float()).abs().max().item())
    tol = 5e-2 if session.dtype == torch.float16 else 1e-4
    rows.append(
        EvalRow(
            group="Architecture",
            case="kv_cache_equiv",
            passed=max_diff < tol,
            metric=f"max_diff={max_diff:.2e}",
            sec_per_reply=None,
            tok_per_sec=None,
            detail=f"tol={tol:.1e}",
        )
    )

    eos_prob = session.bare_question_eos_prob(gender="any", bond=4, gap="now")
    rows.append(
        EvalRow(
            group="Checkpoint",
            case="bare_?_eos_prob",
            passed=eos_prob < 0.01,
            metric=f"p(eos)={eos_prob:.6f}",
            sec_per_reply=None,
            tok_per_sec=None,
            detail="threshold < 0.01",
        )
    )

    # ConversationMemory unit checks
    mem = ConversationMemory()
    assert mem.extract_name("mera naam kya hai?") is None
    assert mem.extract_name("mera naam nahi pata") is None
    assert mem.extract_name("mera naam bhul gaya jya?") is None
    bhul_ext, bhul_ask, bhul_hi = mem.observe_user("mera naam bhul gaya jya?")
    assert bhul_ext is None and bhul_ask is True and bhul_hi is True and mem.user_name is None

    n1, a1, hi1 = mem.observe_user("mera naam yaad hai?")
    mem.observe_bot(mem.format_name_recall(hi1, "male"))
    n2, a2, hi2 = mem.observe_user("anshul")
    ack_hi = mem.format_name_ack(n2, hi2, "male") if n2 else ""
    bhul_ext2, bhul_ask2, _ = mem.observe_user("mera naam bhul gaya jya?")
    assert bhul_ext2 is None and bhul_ask2 is True and mem.user_name == "Anshul"
    tha_ext, tha_ask, tha_hi = mem.observe_user("mera naam kya tha?")
    assert tha_ext is None and tha_ask is True and tha_hi is True and mem.user_name == "Anshul"
    tha_reply = mem.format_name_recall(tha_hi, "male")
    assert "Anshul" in tha_reply

    # Bot identity, bot name, and creator recall (must not overwrite user_name)
    bn = mem.check_bot_query("whats your name ?")
    assert bn is not None and bn[0] == "memory:bot_name" and "FriendLLM" in bn[1] and bn[2] is False
    assert mem.user_name == "Anshul"
    bi = mem.check_bot_query("tum kon ho?")
    assert (
        bi is not None
        and bi[0] == "memory:bot_identity"
        and "FriendLLM" in bi[1]
        and "Ashish Choudhary" in bi[1]
        and bi[2] is True
    )
    bc_en = mem.check_bot_query("who developed you?")
    assert bc_en is not None and bc_en[0] == "memory:bot_creator" and "Ashish Choudhary" in bc_en[1] and bc_en[2] is False
    bc_hi = mem.check_bot_query("tumhe kisne banaya?")
    assert bc_hi is not None and bc_hi[0] == "memory:bot_creator" and "Ashish Choudhary" in bc_hi[1] and bc_hi[2] is True
    assert mem.user_name == "Anshul"

    # Existing user-name intro must still match and not trigger bot queries
    mem.reset()
    assert mem.check_bot_query("my name is ash") is None
    ash_ext, ash_ask, ash_hi = mem.observe_user("my name is ash")
    assert ash_ext == "Ash" and ash_ask is False and ash_hi is False and mem.user_name == "Ash"

    mem.reset()
    n3, _, _ = mem.observe_user("call me Kabir")
    mem.observe_user("haha")
    lang_sticky = mem.resolve_user_is_hinglish("haha") is False
    mem.reset()
    mem.observe_user("mera naam anshul h")
    lang_sticky_hi = mem.resolve_user_is_hinglish("haha") is True
    hinglish_job = is_hinglish("mene job quit kardi") is True
    mem_ok = (
        n1 is None
        and a1
        and n2 == "Anshul"
        and not a2
        and hi2 is True
        and "yaad rakhunga" in ack_hi
        and n3 == "Kabir"
        and lang_sticky
        and lang_sticky_hi
        and hinglish_job
    )
    rows.append(
        EvalRow(
            group="Guards",
            case="memory_and_sticky",
            passed=mem_ok,
            metric=f"n2={n2} n3={n3}",
            sec_per_reply=None,
            tok_per_sec=None,
            detail=f"bhul_ask={bhul_ask} hi_job={hinglish_job} ack_hi={hi2} sticky_en={lang_sticky} sticky_hi={lang_sticky_hi}",
        )
    )

    # Scoring guards unit checks
    session.reset()
    session.memory.observe_bot("kal shaam ko chai pe milte hain yaar")
    fw_score, fw_pen = session._score_candidate(
        reply_text="chalo kal milte hain bye",
        mean_logprob=-1.0,
        user_text_cleaned="kya kar raha hai",
        user_is_hi=True,
        context_user_text="kya kar raha hai",
        gender="male",
        affect={"valence": 0.0, "empathy_need": 0.2},
    )
    guards_ok = (
        "unprompted_farewell" in fw_pen
        and "cross_turn_bigram" in fw_pen
        and fw_score < -10.0
    )
    rows.append(
        EvalRow(
            group="Guards",
            case="farewell_and_bigram",
            passed=guards_ok,
            metric=f"score={fw_score:+.2f}",
            sec_per_reply=None,
            tok_per_sec=None,
            detail=str(fw_pen),
        )
    )

    gender_cases = [
        ("male", "tu abhi kya kar raha hai?"),
        ("male", "yaar aaj ka din bahut bakwaas gaya, bilkul mood off hai"),
        ("female", "tu abhi kya kar rahi hai?"),
        ("female", "yaar aaj ka din bahut bakwaas gaya, bilkul mood off hai"),
    ]
    for idx, (g, prompt) in enumerate(gender_cases):
        _seed(seed + idx)
        session.reset()
        session.set_settings(gender=g, bond=4, gap="now")
        res = session.reply(prompt, best_of_n=n_cands)
        viol = check_gender_violation(res.reply, g)
        clean_ok = len(res.reply) > 0 and "\n" not in res.reply and not viol
        rows.append(
            EvalRow(
                group="Gender Lock",
                case=f"{g}: {prompt[:18]}..",
                passed=clean_ok,
                metric=f"viol={viol} val={res.affect['valence']:+.2f}",
                sec_per_reply=res.elapsed_sec,
                tok_per_sec=res.tokens_per_sec,
                detail=f"{res.reply!r}",
            )
        )

    # 10-turn replay (covers goodbye loop prevention, name memory, neutral-word stickiness)
    replay_results = run_10_turn_replay(
        session, gender="male", bond=4, gap="now", best_of_n=n_cands, seed=seed + 50, verbose=verbose
    )
    farewell_leaks = [
        i + 1
        for i, (u, r) in enumerate(replay_results[:-1])
        if _has_farewell(r.reply)
    ]
    name_stored = session.memory.user_name == "Anshul"
    name_recalled = "anshul" in replay_results[4][1].reply.lower()
    rows.append(
        EvalRow(
            group="10-Turn Replay",
            case="no_farewell_loop",
            passed=len(farewell_leaks) == 0,
            metric=f"leaks={farewell_leaks}",
            sec_per_reply=None,
            tok_per_sec=None,
            detail="turns 1..9 checked",
        )
    )
    rows.append(
        EvalRow(
            group="10-Turn Replay",
            case="name_memory",
            passed=name_stored and name_recalled,
            metric=f"stored={session.memory.user_name}",
            sec_per_reply=None,
            tok_per_sec=None,
            detail=f"T5={replay_results[4][1].reply!r}",
        )
    )

    emo_tests = [
        ("Lonely/Sad", "i feel so lonely and sad today, nobody really cares about me", "val < -0.2", lambda a, r: a["valence"] < -0.2),
        ("Hyped Win", "OMG I finally got the job!! Best day ever, I'm so hyped!", "val > +0.3", lambda a, r: a["valence"] > 0.3),
        ("Bad Day", "yaar aaj ka din bahut bakwaas gaya, bilkul mood off hai", "val < -0.2", lambda a, r: a["valence"] < -0.2),
        ("Angry Rant", "yaar mujhe bahut gussa aa raha hai, sab kuch faltu aur irritating hai aaj", "Hinglish reply", lambda a, r: is_hinglish(r)),
    ]
    for idx, (label, prompt, rule_desc, fn) in enumerate(emo_tests):
        _seed(seed + 200 + idx)
        session.reset()
        session.set_settings(gender="male", bond=4, gap="now")
        res = session.reply(prompt, best_of_n=n_cands)
        ok = fn(res.affect, res.reply)
        top2 = ", ".join(f"{k}:{v:.2f}" for k, v in res.top_emotions[:2])
        rows.append(
            EvalRow(
                group="Emotion Cal",
                case=label,
                passed=ok,
                metric=f"val={res.affect['valence']:+.2f} emp={res.affect['empathy_need']:.2f}",
                sec_per_reply=res.elapsed_sec,
                tok_per_sec=res.tokens_per_sec,
                detail=f"[{rule_desc}] top=({top2}) reply={res.reply!r}",
            )
        )

    bond_prompt = "hey, yaar bahut din ho gaye baat kiye, kaisa hai?"
    bond_logits = {}
    bond_replies = {}
    for b in (1, 5):
        _seed(seed + 300)
        session.reset()
        session.set_settings(gender="male", bond=b, gap="days")
        p_ids = session._build_prefix(bond_prompt, gender="male", bond=b, gap="days")
        pr_ids = list(p_ids)
        pr_ids[3] = tok.bond_id(4)
        with torch.inference_mode():
            ev, _ = model.probe_emotion(torch.tensor([pr_ids], dtype=torch.long, device=session.device), token_pos=-2)
            lg = model(torch.tensor([p_ids], dtype=torch.long, device=session.device), fixed_emo_vec=ev)[0, -1].float()
            bond_logits[b] = lg.cpu()
        res = session.reply(bond_prompt, best_of_n=n_cands)
        bond_replies[b] = res
        rows.append(
            EvalRow(
                group="Bond 1 vs 5",
                case=f"bond={b}",
                passed=len(res.reply) > 0,
                metric=f"val={res.affect['valence']:+.2f} warm={res.affect['warmth']:.2f}",
                sec_per_reply=res.elapsed_sec,
                tok_per_sec=res.tokens_per_sec,
                detail=f"{res.reply!r}",
            )
        )
    logit_diff = float((bond_logits[1] - bond_logits[5]).abs().max().item())
    rows.append(
        EvalRow(
            group="Bond 1 vs 5",
            case="logits_differ",
            passed=logit_diff > 1e-3,
            metric=f"max_diff={logit_diff:.4f}",
            sec_per_reply=None,
            tok_per_sec=None,
            detail=f"same_reply={bond_replies[1].reply == bond_replies[5].reply}",
        )
    )

    timed_rows = [r for r in rows if r.sec_per_reply is not None and r.tok_per_sec is not None]
    avg_spr = sum(r.sec_per_reply for r in timed_rows) / len(timed_rows) if timed_rows else 0.0
    avg_tps = sum(r.tok_per_sec for r in timed_rows) / len(timed_rows) if timed_rows else 0.0
    n_pass = sum(1 for r in rows if r.passed)

    summary = {
        "total": len(rows),
        "passed": n_pass,
        "failed": len(rows) - n_pass,
        "avg_sec_per_reply": avg_spr,
        "avg_tok_per_sec": avg_tps,
        "device": f"{session.device.type} ({'fp16' if session.dtype == torch.float16 else 'fp32'})",
        "best_of_n": n_cands,
        "checkpoint_metrics": meta["metrics"],
    }

    if verbose:
        print("\n=== FriendLLMV42 Automated Evaluation Report ===")
        print(f"Device: {summary['device']} | Best-of-N: {n_cands} | Params: {param_m:.2f}M | Seed: {seed}")
        if meta["metrics"]:
            print(f"Checkpoint metrics: {meta['metrics']}")
        print()
        print(_format_table(rows))
        print()
        print(
            f"Summary: {n_pass}/{len(rows)} PASSED | "
            f"Avg latency: {avg_spr:.2f} s/reply | Avg throughput: {avg_tps:.1f} tok/s (N={n_cands})"
        )

    return rows, summary


def _get_eval_cache():
    if not hasattr(_get_eval_cache, "_result"):
        _get_eval_cache._result = run_all_evaluations(verbose=True)
    return _get_eval_cache._result


def test_checkpoint_and_eos():
    rows, _ = _get_eval_cache()
    for r in rows:
        if r.group in ("Checkpoint", "Architecture"):
            assert r.passed, f"{r.group}/{r.case} failed: {r.metric} {r.detail}"


def test_guards_and_memory():
    rows, _ = _get_eval_cache()
    for r in rows:
        if r.group == "Guards":
            assert r.passed, f"{r.case} failed: {r.metric} {r.detail}"


def test_hindi_gender_lock():
    rows, _ = _get_eval_cache()
    for r in rows:
        if r.group == "Gender Lock":
            assert r.passed, f"{r.case} failed: {r.metric} {r.detail}"


def test_ten_turn_replay():
    rows, _ = _get_eval_cache()
    for r in rows:
        if r.group == "10-Turn Replay":
            assert r.passed, f"{r.case} failed: {r.metric} {r.detail}"


def test_emotion_head_calibration():
    rows, _ = _get_eval_cache()
    for r in rows:
        if r.group == "Emotion Cal":
            assert r.passed, f"{r.case} failed: {r.metric} {r.detail}"


def test_bond_level_comparison():
    rows, _ = _get_eval_cache()
    for r in rows:
        if r.group == "Bond 1 vs 5":
            assert r.passed, f"{r.case} failed: {r.metric} {r.detail}"


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate FriendLLMV42 checkpoint.")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT_PATH)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--best-of-n", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--replay-only", action="store_true")
    args = parser.parse_args()

    if args.replay_only:
        model, tok, meta = load_checkpoint_bundle(args.checkpoint, device=args.device)
        session = FriendChatSession(model=model, tokenizer=tok, meta=meta, best_of_n=args.best_of_n)
        run_10_turn_replay(session, best_of_n=args.best_of_n, seed=args.seed, verbose=True)
        return 0

    _, summary = run_all_evaluations(
        checkpoint_path=args.checkpoint,
        device=args.device,
        best_of_n=args.best_of_n,
        seed=args.seed,
        verbose=True,
    )
    return 0 if summary["failed"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
