import argparse
import asyncio
import copy
import json
import logging
import random
import sys
import time
from datetime import datetime
from multiprocessing import freeze_support
from pathlib import Path
import typing
import torch
import torch.nn as nn
import torch.nn.functional as F
from poke_env import AccountConfiguration, LocalhostServerConfiguration
from poke_env.battle import AbstractBattle
from poke_env.player import Player
from tqdm import tqdm
REPO_ROOT = Path(__file__).resolve().parents[2]

# Direct execution puts bot/training on sys.path. Add the package root.
if not __package__:
    sys.path.insert(0, str(REPO_ROOT))

from bot.training.templateBot import TemplateBot, collate_features
from bot.data.encoder import BCPolicy
from bot.inference.hueristics import RandomPlayerYo, SetUp, SuperEffective, WeakestPlayer


"""
NOTES(for my learning)

Using Proximal Policy Optimization (PPO) to train the mode
how it works(from my understanding via chat and a video by Edan Meyer(https://youtu.be/HrapVFNBN64?si=Vq4dwCQpiOWc1x-1) and ai):

Offline method:
uses previously collected data to train the mode,
this causes the model to be biased towards the data it was trained on, and it may not generalize well.

Online method:
agent interacts with the environment and collects new data to train the model
this allows the model to adapt to new situations and improve its performance over time.

Traditionally in RL, it uses an advantage function to figure out whether if the action is good
This works for classical ML since data is fixed, but in RL, once the parameters are updated,
then the entire policy changes, so the old advantages built into the policy are stale 

Basically, traditional ML suffers from distribution shifts. If the bot makes a mistake, then the next state will 
further that mess up and end up in states NOT in the dataset


Proximal Policy Optimizations(online policy) solves this

First it finds the ratio of how much MORE likely a certain action is in
the current policy vs the old policy

Instead of multiplying by the advantage, PPO CLIPS the the range from 1 +- epsilon)

so its either the ratio times advantage or CLIP it with the epsilon, whichever is smaller
 - A big ratio, one update could make the bot go from 0.1% to 99% chance of doing a certain action, which is not good
 - A small ratio, one update could make the bot go from 99% to 0.1% chance of doing a certain action, which is also not good


Do not use argmax for PPO, sinec that would just repeat how Eevee chooses, and no exploration would be done.

Terms(that claude and AI kept using):
Actor: the network that picks actions, state -> action
Critic: answers the question "from this state, how well do I expect to do in the future?" state -> value(-1 to +1 for win/loss). It is a learned network !
    Allows me to measure how good the action was, and then I can use that to update the actor
Value Head: critic's final layer that outputs the value of the state

"""
# =========================================================================================================================

"""
DOCSTRING (notes about the code)

Keep every ActorCritic instance separate, so that each one has its own policy and critic.
The ActorCritic class wraps the BCPolicy and adds a critic head to it. The critic is a separate neural network that predicts the value of a state. The actor and critic are trained together, but they have separate parameters.

ActorCritic always in .eval() since we dont want dropout to be applied since the randomness will make the ratios unstable.
The randomness of dropout will make the ratios unstable, and the ratios are used to update the policy, so we want them to be stable.


I zero the last layer and NOT the first layer because the last layer is the one that outputs the value of the state. If the last layer is not zeroed, then the advantage will be biased towards the initial weights of the last layer, which will push nearly everything up.  
You dont zero the first layer bc the first layer is to extract features from the state, and if you zero it, then the critic will not be able to learn anything.


The fields of one turn record are state(raw feature dictionaries), action, value(critic), log_prob(for the ratio), action_mask, and reward
the two containers (in progress and completed) should be keyed by the battle id, so the bot knows which battle the turn belongs to
whenever _battle_finished_callback is called, i should check battle.won to set the reward to 1 for a win, -1 for a loss, and 0 for a tie. Then I should move the battle from the in progress container to the completed container. The completed container should be cleared after each training run, since the bot will not need to keep track of them anymore. The in progress container should be cleared after each battle finishes, since the bot will not need to keep track of them anymore.


"""

# =========================================================================================================================
# Constants only at module level. Anything that does work (loading files, building
# models) lives in functions so importing this file - including Windows'
# multiprocessing re-imports - has no side effects.
# =========================================================================================================================

BC_CHECKPOINT_PATH = REPO_ROOT / "bot" / "training" / "best_bc_policy.pt"
PPO_CHECKPOINT_PATH = REPO_ROOT / "bot" / "models" / "ppo1.pt"  # where PPO weights will be saved
VOCAB_PATH = REPO_ROOT / "data" / "DefaultObservationSpace-v1.json"
BC_DATA_DIR = REPO_ROOT / "data" / "data" / "processed_data"  # BC shards, used for quick forward() tests
GAMMA = 0.995  # discount factor
LAMBDA = 0.95  # GAE parameter
EPSILON = 0.2  # PPO clip range
GAMES = 300   # games to collect per training run

# ---- PPO update hyperparameters ----
LEARNING_RATE = 3e-4   # changed to Karpathy recommended learning rate 
EPOCHS = 4             # passes over the same batch of games
MINIBATCH_SIZE = 512   # turns per gradient step
C_V = 0.5              # value-loss weight
C_ENTR = 0.01          # entropy-bonus weight
MAX_GRAD_NORM = 0.5

# ---- training loop ----
RUNS_DIR = REPO_ROOT / "bot" / "models" / "ppo_runs"  # one sub-folder per run: checkpoints + logs
BATTLE_FORMAT = "gen9randombattle"
NUM_UPDATES = 300      # collect GAMES games -> 1 PPO update, this many times
MAX_CONCURRENT = 4     # battles in flight at once (set to 1 if Showdown misbehaves)
SNAPSHOT_EVERY = 5     # copy the learner into the self-play opponent every N updates
SAVE_EVERY = 10        # keep a numbered checkpoint every N updates (latest.pt is written every update)
OPPONENT_WEIGHTS = {   # opponent name -> chance a game is played against it
    "Random": 0.05,
    "Weakest": 0.05,
    "Snapshot": 0.4,   # frozen copy of the learner (self-play)
    "SuperEffective": 0.3,
    "SetUp": 0.2,
}

# One stored decision, and one game (= that player's turns in order).
Turn = dict[str, typing.Any]
Game = list[Turn]
Features = dict[str, typing.Any]  # nested dict of tensors from TemplateBot.battle_features

# NOTE: per-battle state (battle_history, policy_decisions) does NOT go here.
# It belongs on each Player instance, so the learner and its frozen copies
# never share/mix their data. See Eevee.__init__ in InitalBCAgent.py.



class ActorCritic(nn.Module):
    def __init__(self, policy: BCPolicy) -> None:
        super().__init__()

        self.actor = policy # save the actor

        self.state_encoder = policy.state_encoder
        self.hidden_dim = policy.hidden_dim
        self.critic = nn.Sequential(
            nn.Linear(policy.state_encoder.output_dimensions, self.hidden_dim), # y = w^T * x + b
            nn.ReLU(), # max(x,0)
            nn.Linear(self.hidden_dim, 1), # regression: predicts how good the state is (≈ win chance), no sigmoid.
        ) 
        nn.init.zeros_(self.critic[-1].weight) # initialize the critic's last layer to 0, so that the critic starts with a neutral value
        if self.critic[-1].bias is not None:
            nn.init.zeros_(self.critic[-1].bias) 

      

    def forward(self, field_feats: Features, mine_active: Features, mine_bench: Features,
                opp_active: Features, opp_revealed: Features,
                action_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        state = self.state_encoder(field_feats, mine_active, mine_bench, opp_active, opp_revealed) 
        logits = self.actor.head(state)
        logits = logits.masked_fill(~action_mask, float("-inf")) 
        # pass the action mask to the actor's head to get the decisions from the network

        value = self.critic(state) # get the "confidence" of the state, how good it is (≈ win chance)

        # squeeze(-1) removes the last one from the shape, so (1,1) -> (1,)
        return logits, value.squeeze(-1)
    
    @torch.no_grad()
    def act(self, field_feats: Features, mine_active: Features, mine_bench: Features,
            opp_active: Features, opp_revealed: Features,
            action_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits, value = self.forward(field_feats, mine_active, mine_bench, opp_active, opp_revealed, action_mask)
        dist = torch.distributions.Categorical(logits=logits)
        actions = dist.sample()
        log_probs = dist.log_prob(actions)

        # print("actions:", actions.shape, " log_probs:", log_probs.shape)
        return actions, log_probs, value


class Espeon(TemplateBot):
    def __init__(self, actor_critic: ActorCritic, *args: typing.Any, **kwargs: typing.Any) -> None:
        super().__init__(*args, **kwargs)

        self.ac = actor_critic # built in main or wherever it is called

        self.in_progress_turns: dict[str, Game] = {}  # battle_tag -> turns of a game still being played
        self.completed_turns: list[Game] = []  # finished games, one list of turns each; emptied after every update

    def select_action(self, battle: AbstractBattle, features: Features, action_mask: torch.Tensor) -> int:
        action, log_prob, value = self.ac.act(**features, action_mask=action_mask)  
        self.in_progress_turns.setdefault(battle.battle_tag, []).append({ 
            "state": features,
            "action": int(action.item()), # convert tensor to int
            "value": value.item(),
            "log_prob": log_prob.item(),
            "action_mask": action_mask,
            "reward": 0.0,  # will be updated in _battle_finished_callback
        })
        return int(action.item())
        
    def _battle_finished_callback(self, battle: AbstractBattle) -> None:
        if battle.won:
            reward = 1.0
        elif battle.lost:
            reward = -1.0
        else:
            reward = 0.0


        turns = self.in_progress_turns.pop(battle.battle_tag, [])
        if turns:
            turns[-1]["reward"] = reward  # update the last turn's reward
            self.completed_turns.append(turns)  # move the completed turns to the completed list
        else:
            print(f"Warning: No turns recorded for battle {battle.battle_tag} in _battle_finished_callback.")
        

def load_vocab(path: Path = VOCAB_PATH) -> dict[str, int]:
    """Token -> embedding-row index mapping used by the feature encoder."""
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)

def compute_advantages(game: Game, gamma: float = GAMMA, lam: float = LAMBDA) -> tuple[list[float], list[float]]: # generalized advantage estimation(GAE)
    game = game[::-1]  # reverse the list of turns to compute advantages from the end of the game
    advantages = []
    returns = []
    gae = 0
    for prev_step, curr_step in zip([{}] + game[:-1], game):
        reward = curr_step['reward']
        value = curr_step['value']
        next_value = prev_step.get('value', 0)
        # print(f"reward={reward}, value={value}, next_value={next_value}")
        delta = reward + gamma * next_value - value # δ_t = r_t + γV(s_{t+1}) - V(s_t)
        gae = delta + gamma * lam * gae # A_t = δ_t + γλA_{t+1}
        # print(f"delta={delta}, gae={gae}")
        advantages.append(gae)
        returns.append(gae+value) # R_t = A_t + V(s_t)
    return advantages[::-1], returns[::-1]  # reverse the list back to the original order

def ppo_update(ac: ActorCritic, 
               optimizer: torch.optim.Optimizer, 
               games: list[Game],
               epochs: int = EPOCHS, # how many times we reuse the same data for training
               minibatch_size: int = MINIBATCH_SIZE, # how many turns go into one update
               c_v: float = C_V,
               c_entr: float = C_ENTR,
               clip: float = EPSILON,
               verbose: bool = False) -> tuple[list[float], ...]:

    """
    questions I had to understand this :)

    more than 1 epoch because playing new games are computational expensive and slow. reuse the same games to extract as much learning and value from them

    not too many epochs(like 50) since that could lead to overfitting as the model will learn to exploit the specific games it was trained on, and not generalize well to new games.

    use minibatches rather than all at once because its better to take multiple small steps than one BIG step

    so in the end it works like this:
    play GAME number of games, each with n turns
    GAMES * n turns = total number of turns
    split the total number of turns into minibatches of size minibatch_size
    for each epoch, shuffle the minibatches and update the model on each minibatch

    after all the epochs are done, throw away the games and start over with new games, since the model has changed and the old games are no longer relevant.

    loss = policy_loss + c_v * value_loss - c_entr * entropy_loss
    3 different losses:
    policy_loss is the loss for the actor. measures how well the actor is doing in terms of selecting actions that lead to high rewards.
    value_loss is the loss for the critic, which is the mse between the predicted and the actual return. It measures how well the critic is doing in terms of predicting the value of a state.
    entropy_loss is the loss for the entropy of the policy, which is the negative of the entropy of the action distribution. It measures how random the policy is, and encourages exploration.

    c_v is the value-loss weight for the CRITIC to better predict when we are gonna win. this is gonna be large at first, so we need a constant to lower it compared to the policy loss
    c_entr is the entropy weight. usually very small because we want to encourage exploration, but not too much since we also want to exploit the best actions.
    """

    # flatten into ONE batch of turns, rather than GAMES batches of n turns
    for g in games:
        advantages, returns = compute_advantages(g, gamma=GAMMA, lam=LAMBDA)
        for turn, adv, ret in zip(g, advantages, returns):
            turn['advantage'] = adv
            turn['return'] = ret
    turns = [turn for g in games for turn in g]  # flatten the list of lists into a single list of turns

    features = collate_features([turn["state"] for turn in turns])  # collate the features into a single batch
    masks = collate_features([turn['action_mask'] for turn in turns])  # collate the action masks into a single batch
    
    actions = torch.tensor([turn["action"] for turn in turns], device=next(ac.parameters()).device)  
    old_log_probs = torch.tensor([turn["log_prob"] for turn in turns], device=next(ac.parameters()).device)  
    ret = torch.tensor([turn["return"] for turn in turns], device=next(ac.parameters()).device)
    adv = torch.tensor([turn["advantage"] for turn in turns], device=next(ac.parameters()).device)

    # Initialize the tensors
    adv = (adv - torch.mean(adv)) / (torch.std(adv) + 1e-8) # normalize the advantages to have mean 0 and std 1

    # update

    policy_loss_list = []
    entropy_loss_list = []
    value_loss_list = []
    clip_frac_list = []
    kl_list = []
    grad_norm_list = []
    for epoch in range(epochs):
        for idx in torch.randperm(len(turns)).split(minibatch_size):
            logits, values = ac(**take_rows(features, idx), action_mask=take_rows(masks, idx))
            dist = torch.distributions.Categorical(logits=logits)
            new_log_probs = dist.log_prob(take_rows(actions, idx))
            entropy = dist.entropy().mean()

            r_t = torch.exp(new_log_probs - take_rows(old_log_probs, idx))  # ratio of new to old policy

            with torch.no_grad():
                # how often the clip is triggered, which is a measure of how much the policy is changing. If the clip is triggered too often, it means the policy is changing too much and we should stop training.
                clip_frac = (r_t > 1 + clip) | (r_t < 1 - clip) # normal is 0.05-0.2

                # measures the KL divergence between the old and new policy, which is a measure of how much the policy has changed. If the KL divergence is too high, it means the policy has changed too much and we should stop training.
                logr = new_log_probs - take_rows(old_log_probs, idx)
                approx_kl = ((logr.exp() -1) - logr).mean().item() # normal is 0.01-0.05

            # PPO loss function: L^{CLIP} = E[min(r_t * A_t, clip(r_t, 1 - ε, 1 + ε) * A_t)]
            policy_loss = -torch.min(r_t * take_rows(adv, idx), torch.clamp(r_t, 1 - clip, 1 + clip) * take_rows(adv, idx)).mean()

            value_loss = F.mse_loss(values, take_rows(ret, idx))   # mean squared error between predicted and actual return
            entropy_loss =  entropy

            policy_loss_list.append(policy_loss.item())
            value_loss_list.append(value_loss.item())
            entropy_loss_list.append(entropy_loss.item())
            clip_frac_list.append(clip_frac.float().mean().item())
            kl_list.append(approx_kl)

            loss = policy_loss + value_loss* c_v - c_entr * entropy_loss

            if verbose:  # per-minibatch debug line; the training loop logs per-update means instead
                print("Approximate KL:", round(approx_kl, 5), "Clip fraction:", round(clip_frac.float().mean().item(), 5), "Policy loss:", round(policy_loss.item(), 5), "Value loss:", round(value_loss.item(), 5), "Entropy loss:", round(entropy_loss.item(), 5))

            optimizer.zero_grad()
            loss.backward()
            
            grad_norm = torch.nn.utils.clip_grad_norm_(ac.parameters(), MAX_GRAD_NORM)  # clip the gradients to prevent exploding gradients
            grad_norm_list.append(grad_norm.item())
            optimizer.step()


    return policy_loss_list, value_loss_list, entropy_loss_list, clip_frac_list, kl_list, grad_norm_list

def take_rows(batch: torch.Tensor | Features,
              idx: torch.Tensor | slice) -> torch.Tensor | Features:
    """Select the same rows (dim 0) from a tensor or from every tensor in a nested feature dict."""
    if isinstance(batch, torch.Tensor):
        return batch[idx]
    else:
        return {k: take_rows(v, idx) for k, v in batch.items()}


# =========================================================================================================================
# Training loop: play GAMES games -> ppo_update -> log + checkpoint -> repeat
# =========================================================================================================================

class SnapshotBot(TemplateBot):
    """Frozen copy of the learner used as the self-play opponent. Samples like Espeon but records nothing."""

    def __init__(self, actor_critic: ActorCritic, *args: typing.Any, **kwargs: typing.Any) -> None:
        super().__init__(*args, **kwargs)
        self.ac = copy.deepcopy(actor_critic).eval()  # own copy: training the learner must not move this one
        self.ac.requires_grad_(False)

    def refresh(self, actor_critic: ActorCritic) -> None:
        """Copy the learner's current weights into the snapshot."""
        self.ac.load_state_dict(actor_critic.state_dict())

    def select_action(self, battle: AbstractBattle, features: Features, action_mask: torch.Tensor) -> int:
        action, _, _ = self.ac.act(**features, action_mask=action_mask)
        return int(action.item())


class TqdmLogHandler(logging.Handler):
    """Print log lines through tqdm so they don't break the progress bars."""

    def emit(self, record: logging.LogRecord) -> None:
        tqdm.write(self.format(record))


def setup_logger(run_dir: Path) -> logging.Logger:
    logger = logging.getLogger("ppo")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%Y-%m-%d %H:%M:%S")
    for handler in (logging.FileHandler(run_dir / "train.log", encoding="utf-8"), TqdmLogHandler()):
        handler.setFormatter(fmt)
        logger.addHandler(handler)
    return logger


def make_player(cls: type[Player], name: str, max_concurrent: int, **kwargs: typing.Any) -> Player:
    """Create a bot connected to the local Showdown server (random suffix so usernames never collide)."""
    return cls(
        account_configuration=AccountConfiguration.generate(name, rand=True),
        battle_format=BATTLE_FORMAT,
        server_configuration=LocalhostServerConfiguration,
        max_concurrent_battles=max_concurrent,
        log_level=logging.ERROR,  # poke-env is chatty at WARNING; real errors still show
        **kwargs,
    )


async def play_games(learner: Espeon, opponents: dict[str, Player], n_games: int,
                     update: int) -> dict[str, dict[str, int]]:
    """Play n_games, each against an opponent sampled from OPPONENT_WEIGHTS.

    Returns opponent name -> {"games", "wins", "losses", "ties"}. The learner's
    completed_turns fills up as a side effect (via _battle_finished_callback).
    """
    names = list(OPPONENT_WEIGHTS)
    picks = random.choices(names, weights=[OPPONENT_WEIGHTS[n] for n in names], k=n_games)
    record: dict[str, dict[str, int]] = {}
    done_before = 0
    with tqdm(total=n_games, desc=f"update {update} | playing", unit="game",
              leave=False, dynamic_ncols=True, colour="cyan") as bar:
        for name in names:
            k = picks.count(name)
            if k == 0:
                continue
            won, lost, tied, finished = (learner.n_won_battles, learner.n_lost_battles,
                                         learner.n_tied_battles, learner.n_finished_battles)
            bar.set_postfix(vs=name)
            task = asyncio.ensure_future(learner.battle_against(opponents[name], n_battles=k))
            while not task.done():  # poll so the bar moves while games run concurrently
                await asyncio.wait({task}, timeout=0.5)
                bar.n = done_before + learner.n_finished_battles - finished
                bar.refresh()
            task.result()  # re-raise anything that went wrong in the battles
            done_before += k
            bar.n = done_before
            bar.refresh()
            record[name] = {
                "games": k,
                "wins": learner.n_won_battles - won,
                "losses": learner.n_lost_battles - lost,
                "ties": learner.n_tied_battles - tied,
            }
    return record


def save_checkpoint(path: Path, ac: ActorCritic, optimizer: torch.optim.Optimizer,
                    update: int, total_games: int) -> None:
    """Full training state (resumable). Write to a temp file first so a crash never leaves a half-written file."""
    tmp = path.with_suffix(".tmp")
    torch.save({
        "model": ac.state_dict(),
        "optimizer": optimizer.state_dict(),
        "update": update,
        "total_games": total_games,
    }, tmp)
    tmp.replace(path)


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else float("nan")


async def train(args: argparse.Namespace) -> None:
    resume = Path(args.resume) if args.resume else None
    run_dir = (resume.parent if resume and not args.run_name
               else Path(args.runs_dir) / (args.run_name or datetime.now().strftime("%Y%m%d-%H%M%S")))
    run_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(run_dir)
    metrics_path = run_dir / "metrics.jsonl"  # one JSON object per update - easy to load with pandas later

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vocab = load_vocab()
    policy = BCPolicy.from_checkpoint(BC_CHECKPOINT_PATH, device=device,
                                      min_vocab_size=max(vocab.values()) + 1)
    ac = ActorCritic(policy).to(device)  # .to(): the critic is created on the CPU
    ac.eval()  # dropout stays off for both acting and training (so log_probs match)
    optimizer = torch.optim.Adam(ac.parameters(), lr=args.lr)

    start_update, total_games = 0, 0
    if resume:
        checkpoint = torch.load(resume, map_location=device, weights_only=True)
        ac.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_update, total_games = checkpoint["update"], checkpoint["total_games"]
        logger.info(f"Resumed from {resume} at update {start_update} ({total_games} games played)")

    logger.info(f"Run dir: {run_dir} | device: {device} | {args.games} games/update | "
                f"{args.updates} updates | lr {args.lr} | concurrent {args.concurrent}")

    learner = make_player(Espeon, "Espeon", args.concurrent, actor_critic=ac, device=device)
    snapshot = make_player(SnapshotBot, "Snapshot", args.concurrent, actor_critic=ac, device=device)
    opponents: dict[str, Player] = {
        "Random": make_player(RandomPlayerYo, "Random", args.concurrent),
        "Weakest": make_player(WeakestPlayer, "Weakest", args.concurrent),
        "Snapshot": snapshot,
        "SuperEffective": make_player(SuperEffective, "SuperEff", args.concurrent),
        "SetUp": make_player(SetUp, "SetUp", args.concurrent),
    }

    updates = tqdm(range(start_update + 1, start_update + args.updates + 1), desc="PPO updates",
                   unit="update", dynamic_ncols=True, colour="magenta")
    for update in updates:
        t0 = time.time()
        record = await play_games(learner, opponents, args.games, update)
        play_time = time.time() - t0

        # Take this update's games and empty the buffer for the next round.
        games, learner.completed_turns = learner.completed_turns, []
        if learner.in_progress_turns:
            logger.warning(f"{len(learner.in_progress_turns)} games never finished - dropping their turns")
            learner.in_progress_turns.clear()
        # poke-env keeps every Battle object forever; free them (all are finished at this point).
        for player in (learner, *opponents.values()):
            player.reset_battles()
        if not games:
            logger.warning(f"update {update}: no games recorded, skipping the PPO step")
            continue

        t1 = time.time()
        pl, vl, ent, cf, kl, gn = ppo_update(ac, optimizer, games, epochs=args.epochs,
                                              minibatch_size=args.minibatch_size)
        update_time = time.time() - t1
        total_games += len(games)

        wins = sum(r["wins"] for r in record.values())
        played = sum(r["games"] for r in record.values())
        row = {
            "update": update,
            "total_games": total_games,
            "turns": sum(len(g) for g in games),
            "win_rate": wins / played,
            "win_rate_by_opp": {n: round(r["wins"] / r["games"], 3) for n, r in record.items()},
            "record_by_opp": record,
            "policy_loss": mean(pl),
            "value_loss": mean(vl),
            "entropy": mean(ent),
            "clip_frac": mean(cf),
            "approx_kl": mean(kl),
            "approx_kl_max": max(kl),
            "grad_norm": mean(gn),
            "play_sec": round(play_time, 1),
            "update_sec": round(update_time, 1),
        }
        with metrics_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")

        by_opp = " ".join(f"{n}={w:.0%}" for n, w in row["win_rate_by_opp"].items())
        logger.info(
            f"update {update:4d} | win {row['win_rate']:.0%} ({by_opp}) | turns {row['turns']} | "
            f"pi {row['policy_loss']:+.4f} v {row['value_loss']:.4f} ent {row['entropy']:.3f} | "
            f"kl {row['approx_kl']:.4f} (max {row['approx_kl_max']:.4f}) clip {row['clip_frac']:.3f} "
            f"gnorm {row['grad_norm']:.2f} | play {play_time:.0f}s upd {update_time:.1f}s"
        )
        updates.set_postfix(win=f"{row['win_rate']:.0%}", kl=f"{row['approx_kl']:.3f}",
                            ent=f"{row['entropy']:.2f}")

        # Checkpoints: latest.pt every update (resume point), numbered copies + a playable actor every SAVE_EVERY.
        save_checkpoint(run_dir / "latest.pt", ac, optimizer, update, total_games)
        if update % SAVE_EVERY == 0:
            save_checkpoint(run_dir / f"update_{update:04d}.pt", ac, optimizer, update, total_games)
            # BCPolicy format: TemplateBot.load_policy(path) can load this as a normal player.
            torch.save(ac.actor.to_dict(), run_dir / f"espeon_actor_{update:04d}.pt")
        if update % SNAPSHOT_EVERY == 0:
            snapshot.refresh(ac)
            logger.info(f"update {update}: self-play snapshot refreshed")

    torch.save(ac.actor.to_dict(), run_dir / "espeon_actor_final.pt")
    logger.info(f"Done. Final actor saved to {run_dir / 'espeon_actor_final.pt'}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PPO training for Espeon (needs a local Showdown server on :8000)")
    parser.add_argument("--updates", type=int, default=NUM_UPDATES, help="number of PPO updates to run")
    parser.add_argument("--games", type=int, default=GAMES, help="games collected per update")
    parser.add_argument("--concurrent", type=int, default=MAX_CONCURRENT, help="battles in flight at once")
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--minibatch-size", type=int, default=MINIBATCH_SIZE)
    parser.add_argument("--resume", type=str, default=None, help="path to a latest.pt / update_XXXX.pt to continue from")
    parser.add_argument("--run-name", type=str, default=None, help="sub-folder name (default: timestamp)")
    parser.add_argument("--runs-dir", type=str, default=str(RUNS_DIR))
    return parser.parse_args()


def main() -> None:
    asyncio.run(train(parse_args()))


if __name__ == "__main__":
    freeze_support()
    main()
