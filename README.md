# PokémonRL

A machine-learning Pokémon battle agent trained to learn from human gameplay and eventually improve through reinforcement learning and self-play.

The project uses **PyTorch**, **poke-env**, and a local **Pokémon Showdown** server to build an end-to-end pipeline from raw battle replays to an autonomous battling agent.

## Overview

Pokémon battles are a difficult reinforcement learning environment: the agent must reason about partial information, team composition, switching, type matchups, status effects, field conditions, and long-term strategy while choosing from a changing set of legal actions.

Rather than training an RL agent entirely from scratch, PokémonRL uses a two-stage approach:

1. **Behavior Cloning** — learn an initial policy from millions of human battle decisions.
2. **Reinforcement Learning / Self-Play** — use the pretrained policy as a starting point and improve it through simulated battles.

The goal is to eventually deploy the trained agent in a **human-vs-AI battle platform** where players can directly challenge the model.

## Current Progress

### Human Replay Dataset Pipeline

The supervised training pipeline processes **2.5M+ state-action pairs** derived from the Metamon Pokémon replay dataset.

Raw battle data is:

* Downloaded and extracted from the replay dataset
* Parsed into individual battle states and player decisions
* Cleaned and encoded into model-ready representations
* Split into sharded files for efficient streaming during training
* Loaded incrementally to support training under limited-memory environments such as Google Colab

This allows the model to train on a dataset substantially larger than available system memory.

### Behavior Cloning

The first version of the agent is trained using **behavior cloning**, treating Pokémon battle decisions as a supervised classification problem.

Given an encoded battle state, the policy network learns to predict the action selected by a human player.

This provides the agent with an initial understanding of concepts such as:

* Move selection
* Pokémon switching
* Type matchups
* Team state
* Opponent information
* HP and status conditions
* Weather and field effects
* Legal action constraints

A trained PyTorch policy checkpoint is included in the project under:

`bot/training/behavior_cloning/best_bc_policy.pt`

### Pokémon Showdown Integration

Battles are executed through **poke-env**, which provides a Python interface to Pokémon Showdown.

The project currently supports interaction with a local Showdown server and exposes battle information including:

* Current Pokémon
* Known opponent Pokémon
* HP
* Status conditions
* Stat boosts
* Moves
* Items and abilities
* Weather
* Field effects
* Side conditions
* Available moves
* Available switches

This interface will serve as the environment layer for reinforcement learning.

## Reinforcement Learning (PPO)

The behavior-cloned policy is refined online with **Proximal Policy Optimization** (`bot/training/ppo/`), using Generalized Advantage Estimation, a learned critic head, and a win/loss reward on `gen9randombattle`.

Training opponents are a mix of frozen snapshots of the learner (self-play) and heuristic bots (random, weakest move, super-effective, setup).

### First training run

800 updates, 140,000 games, about 4.2M decisions. Win rates are from games played during training, not a separate held-out evaluation.

| Opponent | First 20 updates | Last 50 updates |
|----------|------------------|-----------------|
| Random | 94% | 98% |
| Weakest move | 83% | 94% |
| Setup | 64% | 83% |
| Super-effective | 27% | 53% |

### Next steps

* One-turn expectimax search using the critic and poke-engine
* A better-calibrated critic
* Richer move features (base power, STAB, effectiveness)
* A human-vs-AI web platform

## Repository Structure

```text
PokeMonRL/
├── bot/
│   ├── main.py                  # play the bots: list, battle, host
│   ├── training/
│   │   ├── train.py             # train any model: bc, ppo, expectimax
│   │   ├── common/              # code the models share
│   │   ├── behavior_cloning/    # Eevee (and best_bc_policy.pt)
│   │   ├── ppo/                 # Espeon
│   │   └── expectimax/          # SearchBot
│   ├── inference/
│   │   ├── bots/                # one bot per file
│   │   ├── registry.py          # the name of every bot
│   │   └── runner.py            # bot vs bot, or bot vs human
│   ├── data/                    # battle state encoder and dataset loading
│   ├── eval/                    # battle statistics
│   └── models/                  # training runs
│
├── data/
│   ├── download.py
│   ├── extract.py
│   ├── splitData.py
│   ├── parseData.ipynb
│   └── checkData.ipynb
│
├── docs/
│
├── showdown-server/
│
├── tests/
│
├── pyproject.toml
└── README.md
```

## Tech Stack

**Machine Learning**

* Python
* PyTorch
* scikit-learn
* WebDataset

**Battle Environment**

* poke-env
* Pokémon Showdown
* Asyncio

**Data Processing**

* pandas
* LZ4
* Hugging Face
* Sharded datasets

## Project Goals

The long-term goal is to build an agent capable of learning increasingly sophisticated Pokémon strategy rather than relying on manually programmed battle heuristics.

Key milestones:

* [x] Build replay ingestion pipeline
* [x] Parse and encode human battle trajectories
* [x] Process 2.5M+ state-action pairs
* [x] Implement streaming dataset training
* [x] Train initial behavior-cloned policy
* [x] Integrate with Pokémon Showdown through poke-env
* [x] Connect pretrained policy to live battle decisions
* [x] Implement reinforcement learning training loop
* [x] Implement self-play
* [x] Evaluate against baseline agents
* [ ] Develop human-vs-AI battle API
* [ ] Build web battle interface
* [ ] Deploy the trained agent

## Why Behavior Cloning First?

Training purely through reinforcement learning would require the agent to discover basic Pokémon strategy through trial and error.

Instead, behavior cloning provides the agent with a strong initial policy learned from human games.

The intended progression is:

**Human knowledge → imitation → exploration → self-play → stronger policy**

This reduces the amount of exploration required during early RL training and allows reinforcement learning to focus on improving strategy rather than discovering basic gameplay from scratch.

## Status

**Work in progress — December 2026**

Behavior cloning and a first PPO self-play run are complete. Current development is focused on expectimax search and stronger opponents.
## How to run

### One-time Showdown setup (after cloning)

`showdown-server/pokemon-showdown` is a git submodule of the official
[smogon/pokemon-showdown](https://github.com/smogon/pokemon-showdown) repo.
Fetch it, then make one local tweak to its `tsconfig.json`:

```bash
git submodule update --init
```

In `showdown-server/pokemon-showdown/tsconfig.json`, change:

```diff
-        "module": "CommonJS",
-        "moduleResolution": "node",
+        "module": "ES2020",
+        "moduleResolution": "bundler",
```

Then install its dependencies with `npm install` inside that folder.

**Terminal 1** — start the local Showdown server:
```bash
cd C:\Users\omran\code\PokemonRL\showdown-server\pokemon-showdown
node pokemon-showdown --no-security start 8000
```

**Terminal 2** — play the bots or train them:
```bash
cd C:\Users\omran\code\PokemonRL
python bot/main.py list                                          # every bot you can pick
python bot/main.py battle --bot search --vs super-effective -n 20   # bot vs bot
python bot/main.py host --bot search                             # you vs a bot
python bot/training/train.py ppo                                 # train a model: bc, ppo or expectimax
```

`main.py` and every file in `inference` and `training` can be run by its path from any folder, or as a module (`python -m bot.main`).

### Play against a bot

1. Start the Showdown server (Terminal 1).
2. Run `python bot/main.py host --bot search`. It prints the bot's username, for example `search a1b2c`.
3. Open http://localhost:8000 in a browser and choose any name.
4. Type `/challenge search a1b2c, gen9randombattle` in a chat box, with the username it printed.

The bot plays one battle at a time and keeps accepting challenges until you press Ctrl+C (or for `--games N` battles). If someone else challenges it during a battle, the battle timer starts, so a player who left can't block it forever.

### Bots

| Name | How it plays |
|------|--------------|
| `eevee` | Behavior cloning: copies human players |
| `espeon` | PPO: Eevee improved by self-play (newest run in `bot/models/ppo_runs`) |
| `search` | One-turn expectimax search |
| `random` | Any legal action |
| `max-power` | The move with the most base power |
| `heuristics` | poke-env's hand-written strategy |
| `super-effective` | The strongest attack, counting type effectiveness |
| `weakest` | The weakest attack |
| `setup` | Status moves on even turns, random attacks on the others |

### CLI options

`python bot/main.py [list | battle | host | help]`. With no command it runs `battle`.

| Flag | Command | Default | Description |
|------|---------|---------|-------------|
| `--bot <name>` | battle, host | `eevee` | The bot that plays. |
| `--vs <names>` | battle | `eevee` | One or more opponents, played one after the other. |
| `-n <int>` | battle | `100` | Number of games against each opponent. Must be a positive integer. |
| `-o <dir>` | battle | `data/battlesEval` | Output directory. Must be a directory path (no file extension on the last component). Created automatically if it does not exist. |
| `-f <name>` | battle | `battle_eval` | Output file stem — no directory separators and no extension. Produces `<dir>/<name>.csv`. |
| `--concurrent <int>` | battle | `1` | Games to play at the same time. |
| `-b <digits>` | battle | — | Older way to write `--vs`: 1 random, 2 super-effective, 3 weakest, 4 setup, 5 eevee. |
| `--games <int>` | host | until Ctrl+C | Stop after this many games. |
| `--show` | battle, host | off | `search` only: print the score of every action, every turn. |
| `--no-tera` | battle, host | off | `search` only: never use Tera. |
| `--checkpoint <file>` | battle, host | trained model | `.pt` file to play with. `espeon`: a `latest.pt` or `update_XXXX.pt`. `eevee`: a policy such as `espeon_actor_XXXX.pt`. |
| `help` | — | — | Print usage and exit without starting any battles. |

In `battle`, the last three go to `--bot`, or to the opponents if `--bot` can't use them.

**Examples:**
```bash
# defaults: Eevee vs Eevee, 100 games, writes data/battlesEval/battle_eval.csv
python bot/main.py

# 50 games against each of two opponents
python bot/main.py battle --bot espeon --vs random eevee -n 50

# custom output location and name
python bot/main.py -n 200 -o results -f run1

# watch the search think
python bot/main.py battle --bot search --vs eevee -n 1 --show

# show help
python bot/main.py help
```

### Add a new bot

1. Put its class (a poke-env `Player` with a `choose_move`) in its own file in `bot/inference/bots/`.
2. Add a `BotSpec` line for it to `bot/inference/registry.py`: name, file, class, description.
3. Check it loads with `python bot/inference/registry.py`, then play it with `python bot/main.py host --bot <name>`.

### Output files

After the games finish, one file is written:

**`<name>.csv`** — one row per game, with columns for:
- `winner` (`player1`, `player2`, or `tie`), `turns`
- Per-player and total counts: `switches`, `drags`, `moves`, `tera_moves`, `damaging_moves`, `status_moves`, `super_effective`, `not_very_effective`, `immune`, `ohkos`
- `ohkos_detail` — semicolon-separated list of each OHKO (e.g. `player1 Earthquake OHKO Garchomp`)
- Condition flags (0 or 1): weather, terrain, field effects, hazards, and screens — one column per condition type
- Per-player policy stats: `mean_policy_entropy`, `decisions`, `top1_above_90`, `top1_above_90_rate`, `single_option_decisions`

The win/loss record of each pairing is printed in the terminal.
