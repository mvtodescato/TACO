import torch
import torch.nn.functional as F
import torch.nn as nn


def update_z(gmm_likelihood, y_hat, z, labels=None):

    shots_labels = F.one_hot(labels).float()
    z = torch.cat((z.clone(), shots_labels))

    num_samples = gmm_likelihood.size(0)

    intermediate = gmm_likelihood.clone()
    
    # For numerical stability
    intermediate -= torch.max(intermediate, dim=1, keepdim=True)[0]
    intermediate = (y_hat) * torch.exp(1 / 50 * intermediate)
    z[0:num_samples] = intermediate / torch.sum(intermediate, dim=1, keepdim=True)
    return z


def update_mu(adapter, gamma_value, query_features, z, support_features, labels):
    affinity_unlabeled = z
    n_query = affinity_unlabeled.size(0)
    
    affinity_labeled = torch.nn.functional.one_hot(labels).float()
    n_support = affinity_labeled.size(0)

    weights = (1 / n_query) * affinity_unlabeled

    # Use einsum to compute the new_mu for each class in one pass
    new_mu = torch.einsum('ij,ik->jk', weights, query_features)


    weights = (gamma_value * 50 / n_support) * affinity_labeled
    new_mu += torch.einsum('ij,ik->jk', weights, support_features)

    new_mu /= (1 / n_query * torch.sum(
        affinity_unlabeled, dim=0).unsqueeze(
        -1) + gamma_value * 50 / n_support * torch.sum(
        affinity_labeled, dim=0).unsqueeze(-1))

    new_mu = new_mu.unsqueeze(1)

    new_mu /= new_mu.norm(dim=-1, keepdim=True)

    adapter.mu = new_mu

    return adapter


def update_sigma(adapter, gamma_value, query_features, z, support_features, labels):
    affinity_unlabeled = z
    n_query = affinity_unlabeled.size(0)

    affinity_labeled = torch.nn.functional.one_hot(labels).float()
    n_support = affinity_labeled.size(0)

    std = 0

    chunk_size = 1000  # Iterate over query_features in chunks to avoid large memory consumption

    for start_idx in range(0, n_query, chunk_size):
        end_idx = min(start_idx + chunk_size, n_query)
        query_features_chunk = query_features[start_idx:end_idx]

        # Compute the weighted sum of squared differences for the chunk
        chunk_result = (1 / n_query) * torch.einsum(
            'ij,ijk->k',
            affinity_unlabeled[start_idx:end_idx, :],
            # Use a chunk of affinity_unlabeled
            (query_features_chunk[:, None, :] - adapter.mu[None, :,
                                               0, :]) ** 2)

        # If this is the first chunk, initialize std; otherwise, accumulate
        if start_idx == 0:
            std = chunk_result
        else:
            std += chunk_result

    # Iterate over query_features in chunks
    for start_idx in range(0, n_support, chunk_size):
        end_idx = min(start_idx + chunk_size, n_support)
        support_features_chunk = support_features[
                                    start_idx:end_idx]

        # Compute the weighted sum of squared differences for the chunk
        chunk_result = (gamma_value * 50 / n_support) * torch.einsum(
            'ij,ijk->k',
            affinity_labeled[start_idx:end_idx, :],
            # Use the relevant part of affinity_unlabeled
            (support_features_chunk[:, None, :] - adapter.mu[
                                                    None, :, 0,
                                                    :]) ** 2
        )

        std += chunk_result

    std /= (1 / n_query * torch.sum(
        affinity_unlabeled[:,
        :]) + gamma_value * 50 / n_support * torch.sum(
        affinity_labeled[:, :]))


    adapter.set_std(std)
    return adapter


def init_mu(K, d, support_features, support_labels):
    if support_labels.dim() == 2 and support_labels.size(1) > 1:
        support_labels_one_hot = support_labels.float()
    else:
        support_labels_one_hot = F.one_hot(support_labels.squeeze().long(), num_classes=K).float()
        
    num_shots = support_labels_one_hot.shape[0] // K
    t = support_features.cuda().squeeze().view(num_shots * K, d)
    mu = support_labels_one_hot.t() @ t
    mu = mu.unsqueeze(1)
    mu /= mu.norm(dim=-1, keepdim=True)
    return mu


def init_sigma(d, std_init):
    std = (torch.eye(d).diag() * std_init).cuda()
    return std


def get_parameters(support_labels, shot_features):
    gamma_value = 0.2
    support_labels = support_labels.max(dim=1)[1].cuda()
    support_features = shot_features.squeeze().cuda()


    return gamma_value, support_features, support_labels


class Gaussian(nn.Module):
    def __init__(self, mu, std):
        super().__init__()
        self.mu = mu.clone()

        self.K, self.num_components, self.d = self.mu.shape
        self.std = std.clone()

        self.mixing = torch.ones(self.K, self.num_components, device=self.mu.device) / self.num_components

    def forward(self, x, get_components=False, no_exp=False):
        chunk_size = 2500
        N = x.shape[0]
        M, D = self.mu.shape[0], self.std.shape[0]

        intermediate = torch.empty((N, M), dtype=x.dtype, device=x.device)

        for start_idx in range(0, N, chunk_size):
            end_idx = min(start_idx + chunk_size, N)

            intermediate[start_idx:end_idx] = -0.5 * torch.einsum('ijk,ijk->ij',
                                                                  (x[start_idx:end_idx][:, None, :] - self.mu[None, :,
                                                                                                      0, :]) ** 2,
                                                                  1 / self.std[None, None, :])

        if not no_exp:
            intermediate = torch.exp(intermediate)

        if get_components:
            return torch.ones_like(intermediate.unsqueeze(1))

        return intermediate

    def set_std(self, std):
        self.std = std