# README visuals

## Game lineup

[Four recorded games](game-lineup.webp) come from the tracked
[Stage 0 simulator rollouts](../../runs_v2/stage0/sample_games.jsonl).
Each board shows the state after 36 half moves under `terminal_aware_v1`.
The project simulator replayed the recorded UCI moves and checked legality on
each turn. The boards use python-chess piece drawings, with the last move
highlighted in gold.

| Game | Seed | Last move (UCI) |
|---|---:|---|
| Standard | 2026000 | `h5g4` |
| Diagonal Rook | 2026100 | `d7b5` |
| Short Knight | 2026500 | `a7b8` |
| Antichess | 2027300 | `a1b1` |

## Experiment plots

[Rule exposure](exposure.png) and [unseen compositions](compositions.png)
are 120 dpi renders of the published vector figures. Rebuild the PDFs with
`python scripts_v2/build_paper_closure.py` from the repository root.
