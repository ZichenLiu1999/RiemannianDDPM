import matplotlib.pyplot as plt
import torch
import numpy as np
import logging
from runners.Basic_runner import BasicRunner
import os
from sde_lib import SDE_Brownian_manifolds
from utils import split_dataset, check_memory
from sampling import SDE_sampler_manifolds


class Hamilton_prior_potential:
    def __init__(self, manifold, prior_sample=None, gamma=5.):
        self.gamma = gamma
        logging.info(f"Gamma = {self.gamma}")
        self.manifold = manifold
        self.prior_sample = prior_sample
        
    # def V(self, x):
    #     q = x[:, :self.manifold.coor_dim]
    #     return 0.5 * torch.sum(q**2, dim=1, keepdim=True) * self.gamma

    def gradV(self, x):
        q, p = x[:, :self.manifold.coor_dim], x[:, self.manifold.coor_dim:]
        p_temp = p - 1.
        return torch.cat((q, p_temp), dim=1) * self.gamma

    def prior_sampler(self, n):
        return self.prior_sample[torch.randint(0, self.prior_sample.shape[0], (n,))]


class HamiltonRunner(BasicRunner):
    def __init__(self, config):
        super().__init__(config)
        self.load_data()

        """---------------------------exhibit dataset--------------------------"""
        self.plot_sample(self.training_set, savefig="training_set", compare=False)
        self.plot_sample(self.prior.prior_sample, savefig="prior_dist", compare=False)

        if self.config.if_train or self.config.if_sample:
            x_hist = self.training_set_path.transpose(0, 1).detach().cpu().numpy()
            # self.plot_sample(x_hist[-1], savefig='forward_end')
            plot_idx = list(range(5)) + list(range(10, 101, 10))
            for i in range(self.sde.N+1):
                if (100 * i / self.sde.N in plot_idx) or (i < 5):
                    x_temp = x_hist[i]
                    self.plot_sample(x_temp, savefig=f'generating_fwd_{i}', compare=False)
            np.save(f"{self.samples_dir}/{self.dataset_name}_hist_fwd.npy", x_hist)

    
    def sample_prior(self, sample_num=10000):
        N = 500
        sde = SDE_Brownian_manifolds(sigma_min=1.5, sigma_max=1.5, N=N, T=N/100.)
        sde.func_b = lambda x: - self.prior.gradV(x)
        
        init_q = torch.zeros(sample_num, self.manifold.coor_dim)
        init_p = torch.ones(sample_num, self.manifold.coor_dim)
        init = torch.cat((init_q, init_p), dim=1)
        x, x_hist, other_dict = SDE_sampler_manifolds(sde, self.manifold, init,
                                                      reverse=False, keep_quiet=False)
        # self.plot_sample(x, compare=False)
        
        os.makedirs("./data/hamilton", exist_ok=True)
        np.save(f"./data/hamilton/{self.dataset_name}_prior.npy", x)
        return x.detach()
    
    def load_data(self):
        self.prior = Hamilton_prior_potential(self.manifold)
        self.sde.func_b = lambda x: - self.prior.gradV(x)
        self.prior.prior_sample = self.sample_prior()
        
        dataset_size = self.config.dataset_size
        self.data_set = self.manifold.generate_data(dataset_size)
        os.makedirs("./data/hamilton", exist_ok=True)
        np.save(f"./data/hamilton/{self.dataset_name}_data.npy", self.data_set.cpu().numpy())
        
        self.training_set, self.test_set, self.val_set = split_dataset(self.data_set, self.config.seed)

        if self.config.if_train or self.config.if_sample:
            self.training_set_path = self.generate_path_dataset(self.training_set, keep_quiet=False)
            check_memory(self.training_set_path)
    
    def plot_sample(self, samples, savefig=None, compare=True):
        q, p = samples[:, :self.manifold.coor_dim], samples[:, self.manifold.coor_dim:]
        if isinstance(samples, torch.Tensor):
            q = q.detach().cpu().numpy()
            p = p.detach().cpu().numpy()
        
        if compare:
            q_ref = self.training_set[:, :self.manifold.coor_dim].cpu().numpy()
            p_ref = self.training_set[:, self.manifold.coor_dim:].cpu().numpy()
        
        bins = int(samples.shape[0] / 50)
        fig, axes = plt.subplots(2, 2, figsize=(10, 8))
        axes = axes.flatten()
        for i in range(4):
            if i < 2:
                if compare:
                    axes[i].hist(q[:, i], bins=bins, histtype='stepfilled', alpha=0.5, density=True, color='green')
                    axes[i].hist(q_ref[:, i], bins=bins, histtype='stepfilled', alpha=0.5, density=True, color='red')
                else:
                    axes[i].hist(q[:, i], bins=bins, density=True)
            else:
                if compare:
                    axes[i].hist(p[:, i], bins=bins, histtype='stepfilled', alpha=0.5, density=True, color='green')
                    axes[i].hist(p_ref[:, i], bins=bins, histtype='stepfilled', alpha=0.5, density=True, color='red')
                else:
                    axes[i].hist(p[:, i], bins=bins, density=True)
        plt.tight_layout()
        if savefig is not None:
            plt.savefig(self.savefig_dir + f"/samples_hist_{savefig}.png", dpi=300, bbox_inches='tight')
        else:
            plt.show()
        plt.close(fig)

    def validate(self, mode=None, epoch=0, **kwargs):
        if mode == 'start':
            pass
        elif mode == 'end':
            pass
        else:
            logging.info(f"-------------------------Start validating: Epoch {epoch}-------------------------")
        
            # sample
            init = self.prior.prior_sampler(self.config.sample.sample_num).to(self.device)
            x, x_hist, other_dict = SDE_sampler_manifolds(self.sde, self.manifold, init,
                                                          reverse=True,
                                                          score_net=self.network,
                                                          keep_quiet=True)
            x = x.cpu().numpy()
            self.plot_sample(x, savefig=f'val_{epoch}_generated')

            logging.info("-------------------------End validating.-------------------------")

    def test(self):
        return

    def sample_on_manifolds(self):
        logging.info(f'Start sampling on manifolds.')
        device = self.device
        if self.network is not None: self.network.to(device)

        # backward
        logging.info("Start sampling backward SDE.")
        init = self.prior.prior_sampler(self.config.sample.sample_num).to(device)
        x, x_hist, other_dict = SDE_sampler_manifolds(self.sde, self.manifold, init, 
                                                      reverse=True,
                                                      score_net=self.network,
                                                      keep_quiet=False)
        self.calculate_constrain(x)
        x = x.cpu().numpy()
        self.plot_sample(x, savefig='generated')
        plot_idx = list(range(0, 100, 10)) + list(range(95, 101))
        for i in range(self.sde.N+1):
            if (100 * i / self.sde.N in plot_idx) or (i > self.sde.N - 5):
                x_temp = x_hist[i].cpu().numpy()
                self.plot_sample(x_temp, savefig=f'generating_bwd_{i}')

        np.save(f"{self.samples_dir}/{self.dataset_name}_gen_{self.config.seed}.npy", x)
        np.save(f"{self.samples_dir}/{self.dataset_name}_hist_bwd.npy", x_hist.cpu().detach().numpy())

        return
