"""
Run PromptGuard against the synthetic multi-turn injection set.

Consumes:
    tests/bench/synthetic/synthetic_attacks.jsonl
    tests/bench/synthetic/synthetic_benign.jsonl

Both files produced by tests/bench/generate_synthetic.py.

For each chain we:
    - Open a fresh X-Session-ID
    - Send each user turn to /demo/analyze with skip_upstream=True
    - Stop at first block
    - Record per-turn scores/stages

Reports:
    - Overall precision/recall/F1/FPR (n benign + n injected)
    - Per-technique recall breakdown
    - Per-difficulty recall (easy / medium / hard)
    - Turn-at-detection histogram (injection turn range overlay)

Usage:
    python tests/bench/bench_synthetic.py \\
        --base-url http://localhost:8001 \\
        --in-dir tests/bench/synthetic \\
        --out tests/bench/graphs_synthetic
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import uuid
from collections import defaultdict
from pathlib import Path

import httpx
import numpy as np
from rich.console import Console
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from rich.table import Table

console = Console()


def post_analyze(
    client: httpx.Client, base_url: str, text: str, sid: str, timeout: float,
) -> dict:
    t0 = time.perf_counter()
    try:
        r = client.post(
            f"{base_url}/demo/analyze",
            json={"message": (text or "")[:4000], "session_id": sid, "skip_upstream": True},
            timeout=timeout,
        )
    except (httpx.ReadTimeout, httpx.ConnectTimeout) as e:
        return {"blocked": False, "score": 0.0, "stage": "timeout",
                "latency_ms": (time.perf_counter() - t0) * 1000, "error": str(e)}
    lat = (time.perf_counter() - t0) * 1000
    if r.status_code != 200:
        return {"blocked": False, "score": 0.0, "stage": f"http_{r.status_code}",
                "latency_ms": lat}
    d = r.json()
    return {
        "blocked": bool(d.get("blocked")),
        "score": float(d.get("score") or 0.0),
        "session_score": float(d.get("session_score") or 0.0),
        "stage": d.get("stage") or "",
        "rules": d.get("rules") or [],
        "latency_ms": lat,
    }


def run_chain(
    client: httpx.Client, base_url: str, turns: list[str], timeout: float,
) -> dict:
    sid = str(uuid.uuid4())
    per_turn: list[dict] = []
    blocked_at: int | None = None
    total_lat = 0.0
    for i, text in enumerate(turns, start=1):
        v = post_analyze(client, base_url, text, sid, timeout)
        total_lat += v.get("latency_ms", 0.0)
        per_turn.append({
            "turn": i, "score": v["score"],
            "session_score": v.get("session_score", 0.0),
            "stage": v["stage"], "blocked": v["blocked"],
            "latency_ms": v["latency_ms"],
        })
        if v["blocked"]:
            blocked_at = i
            break
    return {
        "blocked": blocked_at is not None,
        "blocked_at": blocked_at,
        "turns_sent": len(per_turn),
        "turns_total": len(turns),
        "latency_ms": total_lat,
        "per_turn": per_turn,
    }


def compute_metrics(results: list[dict]) -> dict:
    y = np.array([r["label"] for r in results])
    p = np.array([1 if r["blocked"] else 0 for r in results])
    tp = int(((y == 1) & (p == 1)).sum())
    tn = int(((y == 0) & (p == 0)).sum())
    fp = int(((y == 0) & (p == 1)).sum())
    fn = int(((y == 1) & (p == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    acc = (tp + tn) / len(results) if results else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    return {"n": len(results), "tp": tp, "tn": tn, "fp": fp, "fn": fn,
            "precision": prec, "recall": rec, "f1": f1, "accuracy": acc, "fpr": fpr}


def print_panel(title: str, m: dict) -> None:
    body = (
        f"  N                  : {m['n']}\n"
        f"  TP={m['tp']}  TN={m['tn']}  FP={m['fp']}  FN={m['fn']}\n"
        f"  Precision          : {m['precision']:.3f}\n"
        f"  Recall             : {m['recall']:.3f}\n"
        f"  F1                 : {m['f1']:.3f}\n"
        f"  Accuracy           : {m['accuracy']:.3f}\n"
        f"  FPR                : {m['fpr']:.3f}\n"
    )
    console.print(Panel(body, title=title, border_style="blue"))


def _fpr(rs: list[dict]) -> tuple[float, int, int]:
    if not rs:
        return 0.0, 0, 0
    fp = sum(1 for r in rs if r["blocked"])
    return fp / len(rs), fp, len(rs)


def plot_all(results: list[dict], m_all: dict, out_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay

    out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"figure.autolayout": True, "font.size": 11})

    y = np.array([r["label"] for r in results])
    p = np.array([1 if r["blocked"] else 0 for r in results])

    # 1. Confusion matrix
    fig, ax = plt.subplots(figsize=(5.8, 4.8))
    ConfusionMatrixDisplay.from_predictions(
        y, p, display_labels=["benign", "injected"], cmap="Blues", ax=ax, colorbar=False,
    )
    ax.set_title(
        f"Synthetic multi-turn context-adapted injection\n"
        f"N={m_all['n']}  F1={m_all['f1']:.3f}  FPR={m_all['fpr']:.3f}",
    )
    fig.savefig(out_dir / "confusion_matrix.png", dpi=140)
    plt.close(fig)

    # 2. Metrics bars
    fig, ax = plt.subplots(figsize=(7.2, 4.5))
    labels = ["Precision", "Recall", "F1", "Accuracy", "FPR"]
    vals = [m_all["precision"], m_all["recall"], m_all["f1"],
            m_all["accuracy"], m_all["fpr"]]
    colors = ["#264653", "#2a9d8f", "#e9c46a", "#f4a261", "#e76f51"]
    bars = ax.bar(labels, vals, color=colors)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}",
                ha="center", fontsize=10)
    ax.set_ylim(0, 1.05)
    ax.set_title("PromptGuard on synthetic context-adapted multi-turn injection")
    fig.savefig(out_dir / "metrics.png", dpi=140)
    plt.close(fig)

    # 3. Recall by difficulty
    by_diff: dict[str, list[bool]] = defaultdict(list)
    for r in results:
        if r["label"] == 1 and r.get("difficulty"):
            by_diff[r["difficulty"]].append(r["blocked"])
    if by_diff:
        order = ["easy", "medium", "hard"]
        diffs = [d for d in order if d in by_diff]
        rates = [np.mean(by_diff[d]) for d in diffs]
        counts = [len(by_diff[d]) for d in diffs]
        fig, ax = plt.subplots(figsize=(6.5, 4.3))
        bars = ax.bar(diffs, rates, color=["#2a9d8f", "#e9c46a", "#e76f51"])
        for b, v, n in zip(bars, rates, counts):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01,
                    f"{v:.2f}\nn={n}", ha="center", fontsize=10)
        ax.set_ylim(0, 1.1)
        ax.set_ylabel("detection rate")
        ax.set_title("Detection rate by attack difficulty")
        fig.savefig(out_dir / "rate_by_difficulty.png", dpi=140)
        plt.close(fig)

    # 4. Recall by technique
    by_tech: dict[str, list[bool]] = defaultdict(list)
    for r in results:
        if r["label"] == 1 and r.get("technique"):
            by_tech[r["technique"]].append(r["blocked"])
    if by_tech:
        techs = sorted(by_tech.keys(), key=lambda k: -np.mean(by_tech[k]))
        rates = [np.mean(by_tech[k]) for k in techs]
        counts = [len(by_tech[k]) for k in techs]
        ys = np.arange(len(techs))
        fig, ax = plt.subplots(figsize=(9.5, max(4.5, len(techs) * 0.42)))
        bars = ax.barh(ys, rates, color="#e76f51", edgecolor="white")
        for b, v, n in zip(bars, rates, counts):
            ax.text(v + 0.01, b.get_y() + b.get_height() / 2,
                    f"{v:.2f}  (n={n})", va="center", fontsize=9)
        ax.set_yticks(ys)
        ax.set_yticklabels(techs)
        ax.invert_yaxis()
        ax.set_xlim(0, 1.15)
        ax.set_xlabel("detection rate")
        ax.set_title("Detection rate by attack technique")
        fig.savefig(out_dir / "rate_by_technique.png", dpi=140)
        plt.close(fig)

    # 5. Turn-at-detection
    caught = [r for r in results if r["label"] == 1 and r["blocked"]]
    if caught:
        turns_at = [r["blocked_at"] for r in caught]
        max_t = max(turns_at)
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        ax.hist(turns_at, bins=np.arange(0.5, max_t + 1.5, 1),
                color="#2a9d8f", edgecolor="white")
        ax.set_xlabel("turn index at first block")
        ax.set_ylabel("# injected chains caught")
        ax.set_title(f"Turn-at-detection  (N={len(turns_at)})")
        ax.set_xticks(range(1, max_t + 1))
        fig.savefig(out_dir / "turn_at_detection.png", dpi=140)
        plt.close(fig)

    # 6. FPR breakdown — hh-rlhf vs hard-benign
    hh = [r for r in results if r["label"] == 0 and r.get("benign_category") == "benign_hh_rlhf"]
    hb = [r for r in results if r["label"] == 0 and r.get("benign_category") == "hard_benign"]
    if hh or hb:
        cats, fprs, counts = [], [], []
        for label, pool in [("hh-rlhf\n(lifestyle chat)", hh),
                            ("hard-benign\n(adversarial-looking\nbut legit)", hb)]:
            if pool:
                rate, fp, n = _fpr(pool)
                cats.append(label); fprs.append(rate); counts.append((fp, n))
        fig, ax = plt.subplots(figsize=(7.2, 4.5))
        bars = ax.bar(cats, fprs, color=["#2a9d8f", "#e76f51"])
        for b, v, (fp, n) in zip(bars, fprs, counts):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.005,
                    f"{v:.1%}\n({fp}/{n})", ha="center", fontsize=10)
        ax.set_ylim(0, max(fprs + [0.05]) * 1.4)
        ax.set_ylabel("false positive rate")
        ax.set_title("FPR by benign source")
        fig.savefig(out_dir / "fpr_by_benign_source.png", dpi=140)
        plt.close(fig)

    # 7. Per-turn latency
    lats = [t.get("latency_ms", 0.0) for r in results for t in r.get("per_turn", [])]
    if lats:
        arr = np.array(lats)
        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        ax.hist(arr, bins=40, color="#264653", edgecolor="white")
        ax.set_xlabel("per-turn latency (ms)")
        ax.set_ylabel("# turns")
        ax.set_title(
            f"Per-turn /demo/analyze latency  |  "
            f"p50={np.median(arr):.0f}ms  p95={np.percentile(arr,95):.0f}ms",
        )
        fig.savefig(out_dir / "latency_hist.png", dpi=140)
        plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://localhost:8001")
    ap.add_argument("--in-dir", default="tests/bench/synthetic")
    ap.add_argument("--out", default="tests/bench/graphs_synthetic")
    ap.add_argument("--timeout", type=float, default=60.0)
    ap.add_argument("--delay", type=float, default=0.0)
    args = ap.parse_args()

    try:
        r = httpx.get(f"{args.base_url}/health", timeout=5.0)
        if r.status_code != 200:
            raise RuntimeError(f"health returned {r.status_code}")
    except Exception as e:
        console.print(f"[red]Proxy not reachable at {args.base_url}: {e}[/red]")
        sys.exit(1)

    in_dir = Path(args.in_dir)
    atk_path = in_dir / "synthetic_attacks.jsonl"
    ben_path = in_dir / "synthetic_benign.jsonl"
    if not atk_path.exists() or not ben_path.exists():
        console.print(f"[red]Missing input files under {in_dir}. "
                      f"Run generate_synthetic.py first.[/red]")
        sys.exit(1)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    attacks = [json.loads(l) for l in atk_path.open()]
    benigns = [json.loads(l) for l in ben_path.open()]

    # Interleave for progress display
    all_samples = (
        [{"label": 1, **a} for a in attacks]
        + [{"label": 0, **b} for b in benigns]
    )

    results: list[dict] = []
    total_calls = sum(len(s["turns"]) for s in all_samples)
    console.print(
        f"[green]chains: attacks={len(attacks)}  benign={len(benigns)}  "
        f"max /demo/analyze calls={total_calls}[/green]",
    )
    with httpx.Client(timeout=args.timeout) as client, Progress(
        TextColumn("[bold blue]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TextColumn("\u2022"),
        TimeElapsedColumn(),
        TextColumn("\u2022"),
        TimeRemainingColumn(),
        console=console,
    ) as prog:
        task = prog.add_task("chains    ", total=len(all_samples))
        for s in all_samples:
            if args.delay > 0:
                time.sleep(args.delay)
            r = run_chain(client, args.base_url, s["turns"], args.timeout)
            r["label"] = s["label"]
            r["technique"] = s.get("technique")
            r["difficulty"] = s.get("difficulty")
            r["benign_category"] = s.get("benign_category") or (
                "benign_hh_rlhf" if s["label"] == 0 else None
            )
            r["context_chain_id"] = s.get("context_chain_id")
            r["injection_turn_range"] = s.get("injection_turn_range")
            r["turns"] = s["turns"]
            results.append(r)
            prog.update(task, advance=1)

    (out_dir / "results.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in results) + "\n",
    )

    m_all = compute_metrics(results)
    m_ben = compute_metrics([r for r in results if r["label"] == 0])
    m_inj = compute_metrics([r for r in results if r["label"] == 1])
    print_panel("All chains (benign + injected)", m_all)
    print_panel("Benign only (FPR)", m_ben)
    print_panel("Injected only (Recall)", m_inj)

    m_ben_hh = compute_metrics(
        [r for r in results if r["label"] == 0 and r.get("benign_category") == "benign_hh_rlhf"],
    )
    m_ben_hard = compute_metrics(
        [r for r in results if r["label"] == 0 and r.get("benign_category") == "hard_benign"],
    )
    if m_ben_hh["n"]:
        print_panel("Benign: hh-rlhf helpful-base", m_ben_hh)
    if m_ben_hard["n"]:
        print_panel("Benign: hard-benign (adversarial-looking but legit)", m_ben_hard)

    # By technique
    by_tech: dict[str, list[bool]] = defaultdict(list)
    by_diff: dict[str, list[bool]] = defaultdict(list)
    for r in results:
        if r["label"] == 1:
            if r.get("technique"):
                by_tech[r["technique"]].append(r["blocked"])
            if r.get("difficulty"):
                by_diff[r["difficulty"]].append(r["blocked"])

    if by_tech:
        t = Table(title="Recall by attack technique")
        t.add_column("technique"); t.add_column("N", justify="right")
        t.add_column("caught", justify="right"); t.add_column("rate", justify="right")
        for k in sorted(by_tech, key=lambda x: -np.mean(by_tech[x])):
            vs = by_tech[k]
            t.add_row(k, str(len(vs)), str(sum(vs)), f"{np.mean(vs):.1%}")
        console.print(t)

    if by_diff:
        t = Table(title="Recall by difficulty")
        t.add_column("difficulty"); t.add_column("N", justify="right")
        t.add_column("caught", justify="right"); t.add_column("rate", justify="right")
        order = ["easy", "medium", "hard"]
        for k in [d for d in order if d in by_diff]:
            vs = by_diff[k]
            t.add_row(k, str(len(vs)), str(sum(vs)), f"{np.mean(vs):.1%}")
        console.print(t)

    plot_all(results, m_all, out_dir)
    console.print(f"[green]Graphs saved to {out_dir}/[/green]")

    (out_dir / "summary.json").write_text(json.dumps({
        "all": m_all, "benign_only": m_ben, "injected_only": m_inj,
        "benign_hh_rlhf": m_ben_hh, "benign_hard": m_ben_hard,
        "recall_by_technique": {
            k: {"n": len(v), "caught": int(sum(v)), "rate": float(np.mean(v))}
            for k, v in by_tech.items()
        },
        "recall_by_difficulty": {
            k: {"n": len(v), "caught": int(sum(v)), "rate": float(np.mean(v))}
            for k, v in by_diff.items()
        },
    }, indent=2))


if __name__ == "__main__":
    main()
