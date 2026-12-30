import torch

from torch.distributions import Categorical


ACTION_GROUPS = [3, 3, 2, 2, 5, 4]


def get_distributions(logits):

    groups = torch.split(
        logits,
        ACTION_GROUPS,
        dim=-1
    )

    return [
        Categorical(logits=group)
        for group in groups
    ]


def sample_actions(logits):

    distributions = get_distributions(logits)

    actions = torch.stack(
        [dist.sample() for dist in distributions],
        dim=-1
    )

    log_prob = torch.stack(
        [
            dist.log_prob(actions[:, i])
            for i, dist in enumerate(distributions)
        ],
        dim=-1
    ).sum(dim=-1)

    entropy = torch.stack(
        [
            dist.entropy()
            for dist in distributions
        ],
        dim=-1
    ).sum(dim=-1)

    return actions, log_prob, entropy


def evaluate_actions(logits, actions):

    distributions = get_distributions(logits)

    log_prob = torch.stack(
        [
            dist.log_prob(actions[:, i])
            for i, dist in enumerate(distributions)
        ],
        dim=-1
    ).sum(dim=-1)

    entropy = torch.stack(
        [
            dist.entropy()
            for dist in distributions
        ],
        dim=-1
    ).sum(dim=-1)

    return log_prob, entropy


def decode_actions(actions):

    result = torch.zeros(
        (actions.shape[0], 12),
        dtype=torch.int64,
        device=actions.device
    )

    result[:, 0] = actions[:, 0] == 1
    result[:, 1] = actions[:, 0] == 2

    result[:, 2] = actions[:, 1] == 1
    result[:, 3] = actions[:, 1] == 2

    result[:, 4] = actions[:, 2]
    result[:, 5] = actions[:, 3]

    result[:, 9] = actions[:, 4]

    # Индексы 0–3 превращаем в 1–4 тика
    durations = actions[:, 5] + 1

    return (
        result.cpu().numpy(),
        durations.cpu().numpy()
    )


def deterministic_actions(logits):

    groups = torch.split(
        logits,
        ACTION_GROUPS,
        dim=-1
    )

    return torch.stack(
        [
            group.argmax(dim=-1)
            for group in groups
        ],
        dim=-1
    )