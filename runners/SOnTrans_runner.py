import matplotlib.pyplot as plt
import torch
import numpy as np
import logging
from runners.Basic_runner import BasicRunner
import os
from sde_lib import SDE_Brownian_manifolds
from utils import split_dataset, check_memory
from sampling import SDE_sampler_manifolds


class SOnTrans_prior_potential:
    def __init__(self, manifold, prior_sample=None):
        self.gamma = 5.
        self.manifold = manifold
        self.prior_sample = prior_sample
    
    # def V(self, x):
    #     Eye_flat = torch.eye(self.manifold.mat_dim).float().reshape(1, -1)
    #     return 0.5 *(x-Eye_flat)
    
    def gradV(self, x):
        Eye_flat = torch.eye(self.manifold.mat_dim).float().reshape(1, -1).to(x.device)
        return (x - Eye_flat) * self.gamma
    
    def prior_sampler(self, n):
        return self.prior_sample[torch.randint(0, self.prior_sample.shape[0], (n,))]


class SOnTransRunner(BasicRunner):
    def __init__(self, config):
        super().__init__(config)
        self.load_data()

        """---------------------------------------exhibit dataset----------------------------------------"""
        test_set_samples = self.data_set[:self.config.sample.sample_num]
        self.test_set_statistics = self.get_statistics(test_set_samples).cpu().numpy()
        self.plot_hist(self.test_set_statistics, savefig="true", compare=False)
        self.plot_hist(self.data_ori, savefig="data_ori", compare=False)
        self.plot_hist(self.prior.prior_sample, savefig="prior_dist", compare=False)

        if self.config.if_train or self.config.if_sample:
            x_hist = self.training_set_path[:self.config.sample.sample_num].clone().transpose(0,1)
            x = self.filter_sample(x_hist[-1])
            statistics = self.get_statistics(x).cpu().numpy()
            # self.plot_hist(statistics, savefig='forward_end')
            plot_idx = list(range(10)) + list(range(10, 101, 10))
            for i in range(self.sde.N+1):
                if (100 * i / self.sde.N in plot_idx) or (i < 5):
                    x_temp = x_hist[i].clone()
                    self.plot_hist(x_temp, savefig=f'generating_fwd_{i}', compare=False)
                    
        return
    
    def sample_prior(self, sample_num=10000):
        
        N = 300
        sde = SDE_Brownian_manifolds(sigma_min=2., sigma_max=2., N=N, T=N / 100.)
        sde.func_b = lambda x: - self.prior.gradV(x)
        
        Eye = torch.eye(self.manifold.mat_dim).float().reshape(1, -1)
        init = Eye.repeat(sample_num, 1).to(self.device)
        x, x_hist, other_dict = SDE_sampler_manifolds(sde, self.manifold, init,
                                                      reverse=False, keep_quiet=False)
        
        np.save(f"./data/SOn/{self.dataset_name}_Trans_prior.npy", x)
        np.save(f"./data/SOn/{self.dataset_name}_Trans_prior_hist.npy", x_hist)
        return x.detach()
    
    def load_data(self):
        self.power_list = [1, 2, 4, 5]
        
        self.prior = SOnTrans_prior_potential(self.manifold)
        self.sde.func_b = lambda x: - self.prior.gradV(x)
        # self.prior.prior_sample = self.sample_prior()
        self.prior.prior_sample = torch.tensor(np.load(f"./data/SOn/{self.dataset_name}_Trans_prior.npy"))
        
        self.data_ori = torch.tensor(np.load(f"./data/SOn/SO10_5w.npy")).reshape(-1, self.manifold.out_dim)
        self.data_set = self.manifold.get_out_cord(self.data_ori).clone()
        np.save(f"./data/SOn/SO10_5w_Trans.npy", self.data_set.cpu().numpy())
        
        self.training_set, self.test_set, self.val_set = split_dataset(self.data_set, self.config.seed)
        self.training_set = self.training_set[:20000]

        if self.config.if_train or self.config.if_sample:
            self.training_set_path = self.generate_path_dataset(self.training_set, keep_quiet=False)
            # self.training_set_path = torch.tensor(np.load("/Users/liuzichen/PycharmProjects/RDDPM/run/SOnTrans/SO10_5w/SO10_5w_Trans_hist.npy"))
            check_memory(self.training_set_path)
        

    def filter_sample(self, samples):
        all_mat = self.manifold.get_in_cord(samples).reshape(-1, self.manifold.mat_dim, self.manifold.mat_dim)
        manifolds_idx = torch.where(torch.linalg.det(all_mat) > 0)[0]
        logging.info(f"The number of samples on the correct connected component: {manifolds_idx.shape[0]}/{samples.shape[0]}, the others are dropped.")
        return samples[manifolds_idx]
    
    def get_statistics(self, samples):
        if not isinstance(samples, torch.Tensor): samples = torch.tensor(samples)
        
        samples = samples.reshape(-1, self.manifold.mat_dim, self.manifold.mat_dim)
        trace_list = []
        for i in range(4):
            samples_pow = torch.matrix_power(samples, self.power_list[i])
            trace = samples_pow.diagonal(dim1=-2, dim2=-1).sum(dim=-1, keepdim=True)
            trace_list.append(trace)
        return torch.cat(trace_list, dim=1)

    def plot_hist(self, statistics, savefig=None, compare=True):
        if statistics.shape[1] == self.manifold.out_dim:
            statistics = self.get_statistics(statistics).cpu().numpy()
        
        bins = int(statistics.shape[0]/100)
        fig = plt.figure(figsize=(10, 10))
        for i in range(4):
            ax = plt.subplot(2, 2, i + 1)
            if compare:
                ax.hist(statistics[:, i], bins=bins, histtype='stepfilled', alpha=0.5, density=True, color='green')
                ax.hist(self.test_set_statistics[:, i], bins=bins, histtype='stepfilled', alpha=0.5, density=True, color='red')
            else:
                ax.hist(statistics[:, i], bins=bins, alpha=1.0, density=True)
            ax.set_title(rf"Histogram of $tr(S^{self.power_list[i]})$")
        
        if savefig is not None:
            plt.savefig(self.savefig_dir + f"/Hist_Statistics_{savefig}.png", dpi=300)
        else:
            plt.show()
        plt.close(fig)

    def validate(self, mode=None, epoch=0, **kwargs):
        if mode == 'start':
            self.best_nll_K_val = torch.inf
        elif mode == 'end':
            pass
        else:
            # if epoch < self.total_epochs * 0.1: return
            logging.info(f"-------------------------Start validating: Epoch {epoch}/{self.total_epochs}-------------------------")
            # sample
            init = self.prior.prior_sampler(self.config.sample.sample_num).to(self.device)
            x, x_hist, other_dict = SDE_sampler_manifolds(self.sde, self.manifold, init,
                                                          reverse=True,
                                                          score_net=self.network,
                                                          keep_quiet=True)
            x = self.filter_sample(x)
            self.plot_hist(x, savefig=f'val_{epoch}_generated')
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
        x = self.filter_sample(x)
        self.plot_hist(x, savefig='generated')
        plot_idx = list(range(0, 100, 10)) + list(range(90, 101))
        for i in range(self.sde.N+1):
            if (100 * i / self.sde.N in plot_idx) or (i > self.sde.N - 5):
                self.plot_hist(x_hist[i], savefig=f'generating_bwd_{i}')

        np.save(f"{self.samples_dir}/{self.dataset_name}_Trans_sample_{self.config.seed}.npy", x.detach().cpu().numpy())

        return


