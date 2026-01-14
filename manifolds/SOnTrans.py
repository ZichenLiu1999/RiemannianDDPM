import torch
import numpy as np
import logging
from .SOn import Manifold_SOn

"""
    xi(x) = xi0(phi(x))
    xi0: SOn constrain
    # phi(x) = x**3
    phi(x) = tan(x * \pi / 4)
"""


class Manifold_SOnTrans:
    def __init__(self, dim=10):

        self.mat_dim = dim
        self.manifold_in = Manifold_SOn(self.mat_dim)

        self.out_dim = self.mat_dim * self.mat_dim
        self.inner_dim = int(self.mat_dim * (self.mat_dim - 1) / 2)

        self.triu_indices = torch.triu_indices(self.mat_dim, self.mat_dim)
        self.constraint_num = self.triu_indices.shape[1]
        self.grad_coeff_matrix_normalized = self.manifold_in.grad_coeff_matrix_normalized
        self.grad_coeff_matrix = self.manifold_in.grad_coeff_matrix
        
        # samples = self.get_out_cord(self.manifold_in.uniform_sample(1000))
        # self.constrain_fn(samples)
        # self.constrain_grad_fn(samples)
        # vec = torch.randn_like(samples) * 0.05
        # vec_tan = self.project_onto_tangent_space(vec, base_point=samples)
        # self.project_onto_manifold_with_base(vec_tan, base_point=samples)

    def get_in_cord(self, samples_out):
        # phi(x)
        return torch.tan(samples_out * torch.pi / 4.)
    
    def get_in_cord_grad(self, samples_out):
        # grad phi(x)
        return (1 / torch.cos(samples_out * torch.pi / 4.)**2) * torch.pi / 4.
    
    def get_out_cord(self, samples_in):
        return torch.atan(samples_in) * 4. / torch.pi
    
    def constrain_fn(self, samples):
        samples_in = self.get_in_cord(samples)
        return self.manifold_in.constrain_fn(samples_in)

    def constrain_grad_fn(self, samples, normalized=False):
        samples_in = self.get_in_cord(samples)
        self.manifold_in.constrain_fn(samples_in)
        grad1 = self.manifold_in.constrain_grad_fn(samples_in, normalized=normalized)
        grad2 = self.get_in_cord_grad(samples).unsqueeze(-2)
        return grad1 * grad2

    def project_onto_tangent_space(self, y, base_point):
        norm_base = self.constrain_grad_fn(base_point, normalized=False)
        A = torch.bmm(norm_base, norm_base.transpose(1, 2))
        b = torch.bmm(norm_base, y.unsqueeze(-1))
        temp = torch.linalg.solve(A, b)
        norm_proj = torch.bmm(norm_base.transpose(1, 2), temp)
        return y - norm_proj.squeeze(-1)
        

    @torch.no_grad()
    def project_onto_manifold_with_base(self, y, base_point, threshold=5e-6, n_iters=10, keep_quiet=False, **kwargs):

        # keep_quiet = kwargs["keep_quiet"] if "keep_quiet" in kwargs else False
        
        grad_vec = self.constrain_grad_fn(base_point, normalized=False)
        mu = torch.zeros((y.shape[0], self.out_dim-self.inner_dim)).to(y)
        active_idx = torch.arange(0, y.shape[0], dtype=torch.int64).to(y.device)

        for i in range(n_iters):
            temp = y[active_idx,:] + base_point[active_idx,:] - torch.einsum('ijk,ij->ik', grad_vec[active_idx,:], mu[active_idx,:])
            # grad_vec0 = grad_vec[active_idx]
            value = self.constrain_fn(temp)
            bad_idx = (value.norm(dim=1, keepdim=True) >= threshold).squeeze(dim=1)
            if bad_idx.sum() == 0:
                break
            active_idx = active_idx[bad_idx]
            # mu_grad = - torch.bmm(self.constrain_grad_fn(temp[bad_idx,:], normalized=False), grad_vec0[bad_idx,:].transpose(1, 2))
            mu_grad = - torch.bmm(self.constrain_grad_fn(temp[bad_idx,:], normalized=False),
                                  grad_vec[active_idx,:].transpose(1, 2))
            mu[active_idx,:] = mu[active_idx,:] - torch.linalg.solve(mu_grad, value[bad_idx, :])
        
        projected_pt = y + base_point - torch.einsum('ijk,ij->ik', grad_vec, mu)
        value = self.constrain_fn(projected_pt).abs().squeeze()

        non_converged_flag = torch.any((value > threshold) | (~torch.isfinite(value)), dim=1)
        non_converged_num = non_converged_flag.sum()

        projected_pt[non_converged_flag, :] = base_point[non_converged_flag, :]

        if not keep_quiet:
            logging.info(f'total steps: {i}, max_error: {value.max():.3e}, {non_converged_num} states not converged!')
        return projected_pt.detach(), torch.logical_not(non_converged_flag).to(y)


if __name__ == "__main__":
    mani = Manifold_SOnTrans()




