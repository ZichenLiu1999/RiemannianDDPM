import torch
import logging
import torch.distributions as D


class MixGaussians:
    def __init__(self, means, stds, weights):
        """
        :param means: (shape: [n_components, dim])
        :param stds: (shape: [n_components, dim])
        :param weights: (shape: [n_components])
        """
        self.means = torch.tensor(means)
        self.stds = torch.tensor(stds)
        self.weights = torch.tensor(weights) / torch.sum(torch.tensor(weights))
        self.n_components = len(weights)
        self.dim = self.means.shape[1]
        
        self.distributions = [
            torch.distributions.Normal(self.means[i], self.stds[i])
            for i in range(self.n_components)
        ]
        self.weight_distribution = torch.distributions.Categorical(self.weights)
    
    def sample(self, num_samples):
        indices = self.weight_distribution.sample((num_samples,))
        samples = torch.zeros((num_samples, self.dim))
        for i in range(self.n_components):
            mask = (indices == i)
            num_selected = mask.sum()
            if num_selected > 0:
                samples[mask] = self.distributions[i].sample((num_selected,))
        return samples
    

class Manifold_Hamilton:
    """
    \sum_{i=1}^{coor_dim} p_i^2 + q_i^2 + \kappa q_i^4 = coor_dim
    x = (q, p)
    """
    
    def __init__(self, coor_dim=10):
        self.kappa = 2.
        self.coor_dim = coor_dim
        self.out_dim = 2 * self.coor_dim
        self.inner_dim = 2 * self.coor_dim - 1
        
        
    def generate_data(self, sample_num):
        prob = torch.tensor([0.5, 0.5])
        ninusplusone = torch.distributions.Categorical(prob).sample((sample_num, self.coor_dim-2)) * 2 - 1
        q_temp = torch.randn(sample_num, self.coor_dim-2) * 0.05 + 0.4
        q_0 = torch.clamp(q_temp * ninusplusone, -0.7, 0.7)
        
        dist1 = MixGaussians(means=[[-0.3], [0.4]], stds=[[0.05], [0.05]], weights=[0.3, 0.7])
        q1 = torch.clamp(dist1.sample(sample_num), -0.7, 0.7)
        
        dist2 = MixGaussians(means=[[-0.4], [0.3]], stds=[[0.05], [0.05]], weights=[0.6, 0.4])
        q2 = torch.clamp(dist2.sample(sample_num), -0.7, 0.7)
        
        q = torch.cat((q1, q2, q_0), dim=1)
        p = torch.sqrt(1 - q ** 2 - self.kappa * q ** 4)
        return torch.cat((q, p), dim=1)

    def constrain_fn(self, samples):
        q, p = samples[:, :self.coor_dim], samples[:, self.coor_dim:]
        return torch.sum(p ** 2 + q ** 2 + self.kappa * q ** 4, dim=1, keepdim=True) - self.coor_dim

    def constrain_grad_fn(self, samples):
        q, p = samples[:, :self.coor_dim], samples[:, self.coor_dim:]
        return torch.cat((2*q + 4*self.kappa*q**3, 2*p), dim=1)

    def project_onto_tangent_space(self, y, base_point):
        norm_vec = self.constrain_grad_fn(base_point)
        coeff = (y*norm_vec).sum(dim=1) / (norm_vec**2).sum(dim=1)
        return y - coeff.reshape(-1, 1) * norm_vec


    @torch.no_grad()
    def project_onto_manifold_with_base(self, y, base_point, threshold=1e-5, n_iters=10, **kwargs):
        """
            Here, y is a tangent vector.
            Find mu such that xi(y + base_point + mu grad xi(base_point)) = 0.
            active_idx: may become shorter
            bad_idx: bool, may become shorter
        """
        keep_quiet = kwargs["keep_quiet"] if "keep_quiet" in kwargs else True
        device = y.device
        grad_vec = self.constrain_grad_fn(base_point)
        mu = torch.zeros(y.shape[0], 1).to(device)
        active_idx = torch.arange(0, y.shape[0], dtype=torch.int64).to(device)
        for i in range(n_iters):
            temp = y[active_idx,:] + base_point[active_idx,:] - grad_vec[active_idx,:] * mu[active_idx,:]
            grad_vec0 = grad_vec[active_idx]
            value = self.constrain_fn(temp)
            bad_idx = (value.abs() >= threshold).squeeze(dim=1)
            if bad_idx.sum() == 0:
                break
            active_idx = active_idx[bad_idx]
            mu_grad = - (self.constrain_grad_fn(temp[bad_idx, :]) * grad_vec0[bad_idx, :]).sum(dim=1, keepdim=True)
            mu[active_idx,:] = mu[active_idx,:] - value[bad_idx, :] / mu_grad

        projected_pt = y + base_point - grad_vec * mu
        value = self.constrain_fn(projected_pt).abs().squeeze()

        non_converged_flag = (value > threshold) | (~torch.isfinite(value))
        non_converged_num = non_converged_flag.sum()
        # restore the previous states if not converged!
        projected_pt[non_converged_flag] = base_point[non_converged_flag]

        if not keep_quiet:
            logging.info(f'total steps: {i}, max_error: {value.max():.3e}, {non_converged_num} states not converged!')
        return projected_pt.detach(), torch.logical_not(non_converged_flag).to(device)



if __name__ == "__main__":
    mani = Manifold_Hamilton(10)


