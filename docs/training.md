# Training the bundled network

How `clever/ml/pretrained/clever-v1.pt` (the `neural` agent) was made, with every command, so it
can be reproduced or improved. The design of `clever.ml` is in [architecture.md](architecture.md)
(*The learned agent*). Hardware: an Intel i5-12400F (6 cores, 12 threads) and an RTX 3060;
about 70 minutes in all, December 2026. Training needs PyTorch: `pip install -e ".[ml]"`.

Every number below is on the benchmark's seeds (`clever bench`, seed 0): solo, 500 games on the
same dice for every agent; at the table, the stated number of games with the seats rotating.

## The recipe

Run from a scratch folder (`runs/` in the repository is ignored by git).

**1. Record the teacher** (11 minutes on 12 processes): `lookahead` alone, 6,000 games, 215,050
decisions.

```
clever train collect -n 6000 -t lookahead -s 1 -p 12 -o data-solo.pt
```

**2. Clone it** (15 seconds on the GPU): 82% of held-out decisions match the teacher's, and the
value head is off by 17.8 points on average (most of that is the dice still to come). The clone
scores **200.9** solo: more than `heuristic` (197.3), less than its teacher `lookahead` (207.5).

```
clever train imitate data-solo.pt --epochs 20 -o im-solo.pt
```

**3. PPO, solo** (13 minutes): first 300 iterations at a constant learning rate (3.1M learner
steps; **247.2**), then 1,200 more with a linear decay (14.7M steps at ~29,000 steps/s; **259.1**).

```
clever train ppo --init im-solo.pt --tables 1 --envs 80 --envs-per-worker 8 -n 300 --lr 1e-4 -o ppo-solo-a.pt
clever train ppo --init ppo-solo-a.pt --tables 1 --envs 96 --envs-per-worker 8 -n 1200 --lr 1e-4 \
    --lr-schedule linear -s 1 -o ppo-solo-b.pt
```

Without ever having seen a table, this network already wins 84% (95% interval 78–88%) of 200
two-player games against `lookahead`.

**4. PPO at tables of 1–4** (45 minutes, 12.3M learner steps at ~4,500 steps/s; the opponents play
in the worker processes): a quarter of the envs stay solo, the rest are tables of 2, 3 and 4. The
other seats are drawn from `heuristic`, the network of step 3 and a league of the learner's newest
four snapshots, one every 50 iterations.

```
clever train ppo --init ppo-solo-b.pt --tables 1,2,3,4 --opponents heuristic,neural:ppo-solo-b.pt \
    --league --snapshot-every 50 --league-dir league --envs 96 --envs-per-worker 8 -n 1000 \
    --lr 1e-4 --lr-schedule linear -s 2 -o ppo-table.pt
```

It wins 66.9% (62–71%) of 400 two-player games against the network of step 3, and its solo score
is unchanged (257.7; paired difference −1.4 ± 2.9). Training win rates fall while the league fills
with stronger copies of the learner, so only head-to-head games show the progress: the snapshot at
iteration 200 already won 61.5% against step 3, and the final network 54.0% (49–59%) against that
snapshot.

**5. Bundle it:** the network of step 4, re-saved with metadata that names this recipe instead of
the local paths of its opponents.

## Results

| | `neural` | `neural-search` | `lookahead` | `heuristic` |
|---|---|---|---|---|
| Solo mean (95%) | 257.7 ± 2.3 | 260.5 ± 2.3 | 207.5 ± 2.3 | 197.3 ± 2.8 |
| Solo games at 280 or more | 16% | 21% | 0 | 0.4% |
| Best solo game | 301 | 299 | 279 | 285 |

Against `lookahead` at the table, the network wins 89.2% (86–92%) of 400 two-player games, 85.0%
(81–89%) of 300 three-player games against two of them, and 80.1% (76–84%) of 400 four-player games
against three (the fair shares are 50%, 33% and 25%).

Its style differs most in foxes and blue: solo it takes 68.7 points from foxes and 51.8 from blue,
where `lookahead` takes 42.3 and 34.9. Foxes are worth the weakest area, so it keeps the five areas
level and collects foxes early.

## Search

`neural-search` runs expectimax over the next roll on forks of the game, like `lookahead`, with the
network in place of the heuristic. What mattered:

* **Choosing the best mean outright makes the network worse:** −13.0 ± 4.6 points solo with the
  value head at the leaves, −9.6 ± 4.6 with rollouts to the end of the game (300 games). The
  policy's first choice is usually right, and the best mean of four or five near-equal candidates
  over 16 sampled rolls is mostly noise.
* **A paired test fixes it:** the agent keeps the policy's choice unless another candidate beats it
  on the same dice by more than two standard errors of the paired differences.
* **Then rollouts to the end of the game gain**, the value head does not: +3.7 ± 2.7 against −0.6 ±
  3.4 (300 games). The value head's error (dice luck it cannot know) is larger than the differences
  that matter, so the rollouts play to the end by default.

On 500 solo games, search scores 260.5 against 257.7 (paired difference +2.8 ± 2.1); at two
players it wins 53.2% (48–58%) of 400 games against the plain network. Each searched decision plays
about a hundred rollouts, so it is much slower: 2.6 seconds per solo game on one core against 0.16
for the network alone, and about 5 seconds per two-player game.

## Notes

* Imitation was planned on table games too, but `lookahead`'s table games are slow to record (every
  seat searches), and by the time they would have been ready the PPO network had passed the teacher
  by 40 points, so the recording was stopped. The table play comes from step 4 alone.
* The solo run was still improving slowly when its learning rate reached the end of its decay
  (255 in its last iterations with sampled moves), so longer runs, larger networks and distilling
  the search back into the network are the obvious next steps.
* **How high can a solo score go?** The network's median is 262 and one game in six reaches the
  rulebook's top band (above 280); its best game so far is 301. How far that is from optimal play
  remains open.
