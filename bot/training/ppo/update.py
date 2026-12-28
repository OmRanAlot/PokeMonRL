"""One PPO update: turn a batch of finished games into gradient steps on the actor-critic.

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

The fields of one turn record are state(raw feature dictionaries), action, value(critic), log_prob(for the ratio), action_mask, and reward.
the two containers (in progress and completed) in Espeon (bot/inference/bots/espeon.py) should be keyed by the battle id, so the bot knows which battle the turn belongs to
whenever _battle_finished_callback is called, i should check battle.won to set the reward to 1 for a win, -1 for a loss, and 0 for a tie. Then I should move the battle from the in progress container to the completed container. The completed container should be cleared after each training run, since the bot will not need to keep track of them anymore. The in progress container should be cleared after each battle finishes, since the bot will not need to keep track of them anymore.
"""
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

if not __package__:  # running this file directly
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from bot.data.encoder import BCPolicy
from bot.training.common.actor_critic import ActorCritic
from bot.training.common.features import (
    ACTION_DIM, NUM_BENCH, NUM_OPP_REVEALED, PKMN_NUMERIC_DIM, Features, Game, collate_features, take_rows,
)
from bot.training.common.paths import BC_CHECKPOINT_PATH
from bot.training.ppo.config import C_ENTR, C_V, EPOCHS, EPSILON, GAMMA, LAMBDA, MAX_GRAD_NORM, MINIBATCH_SIZE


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


def blank_features() -> Features:
    """Features of one turn with every value zero, in the shapes TemplateBot.battle_features returns."""
    def pokemon(*slots: int) -> Features:
        names = ("species_idx", "item_idx", "ability_idx", "status_idx", "tera_idx")
        return {
            **{name: torch.zeros(1, *slots, dtype=torch.long) for name in names},
            "type_idxs": torch.zeros(1, *slots, 2, dtype=torch.long),
            "move_idxs": torch.zeros(1, *slots, 4, dtype=torch.long),
            "numeric_feats": torch.zeros(1, *slots, PKMN_NUMERIC_DIM),
        }

    names = ("format_idx", "weather_idx", "terrain_idx", "player_prev_move_idx", "opp_prev_move_idx")
    return {
        "field_feats": {
            **{name: torch.zeros(1, dtype=torch.long) for name in names},
            "hazards": torch.zeros(1, 8),
            "scalars": torch.zeros(1, 3),
        },
        "mine_active": pokemon(),
        "mine_bench": pokemon(NUM_BENCH),
        "opp_active": pokemon(),
        "opp_revealed": pokemon(NUM_OPP_REVEALED),
    }


def example_games(ac: ActorCritic, rewards: tuple[float, ...] = (1.0, 1.0, -1.0), n_turns: int = 4) -> list[Game]:
    """Made-up games (one per final reward) to try ppo_update without a Showdown server."""
    games = []
    for reward in rewards:
        game = []
        for turn in range(n_turns):
            features, mask = blank_features(), torch.ones(1, ACTION_DIM, dtype=torch.bool)
            action, log_prob, value = ac.act(**features, action_mask=mask)
            game.append({
                "state": features,
                "action": int(action.item()),
                "value": value.item(),
                "log_prob": log_prob.item(),
                "action_mask": mask,
                "reward": reward if turn == n_turns - 1 else 0.0,
            })
        games.append(game)
    return games


if __name__ == "__main__":
    model = ActorCritic(BCPolicy.from_checkpoint(BC_CHECKPOINT_PATH)).eval()
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    ppo_update(model, optimizer, example_games(model), epochs=2, minibatch_size=6, verbose=True)
