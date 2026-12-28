"""The actor-critic network PPO trains: a behavior-cloned policy plus a critic head.

Actor: the network that picks actions, state -> action
Critic: answers the question "from this state, how well do I expect to do in the future?"
    state -> value (-1 to +1 for loss/win)

The critic is a separate neural network: the two are trained together, but they have separate
parameters (they only share the state encoder).

Keep every ActorCritic instance separate, so that each one has its own policy and critic.
Always use it in .eval(): the randomness of dropout would make the PPO ratios unstable.

I zero the last layer and NOT the first layer because the last layer is the one that outputs the
value of the state. If it isn't zeroed, the advantage will be biased towards its initial weights.
You don't zero the first layer because it extracts features from the state, and if you zero it,
the critic will not be able to learn anything.
"""
import sys
from pathlib import Path

import torch
import torch.nn as nn

if not __package__:  # running this file directly
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from bot.data.encoder import BCPolicy
from bot.training.common.features import Features
from bot.training.common.paths import BC_CHECKPOINT_PATH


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


if __name__ == "__main__":
    model = ActorCritic(BCPolicy.from_checkpoint(BC_CHECKPOINT_PATH)).eval()
    state = torch.zeros(2, model.state_encoder.output_dimensions)
    print("logits", tuple(model.actor.head(state).shape), "| value of an untrained critic:",
          model.critic(state).squeeze(-1).tolist())
