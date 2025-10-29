import torch


class DiffusionProcess: 
    def __init__(self, max_change=100, binomial_prob=0.5, prob_no_change=0.1, max_count=1000): 
        ''' 
        max_change: the maximum count value change that can occur at each step 
        prob_change: the probability of a cell changing at each step
        '''
        self.max_change = max_change
        self.binomial_prob = binomial_prob
        self.prob_no_change = prob_no_change
        self.max_count = max_count

    def _step(self, x, prob_no_change=None, max_change=None): 
        # TODO: Diffusion process should be log2 scaled, such that large values take larger steps 
        # small values take smaller steps. Little tough, since we have to do this on a count basis. 

        x0 = x.clone()

        if prob_no_change is None:
            prob_no_change = self.prob_no_change
        if max_change is None:
            max_change = self.max_change
        
        n_up = torch.binomial(torch.full(x.shape, max_change, device=x.device, dtype=torch.float32), 
                              torch.tensor(self.binomial_prob, device=x.device, dtype=torch.float32)).long()
        n_down = torch.binomial(torch.full(x.shape, max_change, device=x.device, dtype=torch.float32), 
                                torch.tensor(self.binomial_prob, device=x.device, dtype=torch.float32)).long()
        cumulative_noise = n_up - n_down

        x = x + cumulative_noise

        no_change_mask = torch.rand(x.shape, device=x.device, dtype=torch.float32) < prob_no_change
        x = torch.where(no_change_mask, x0, x)

        x = x.clamp(0, self.max_count)

        return x

    def diffusion(self, x, steps, prob_no_change=None, max_change=None): 
        ''' 
        run a diffusion process for the given number of steps, return the state transition of the final step 
        x_n-1, x_n 

        x: (B, N)
        steps: int
        '''

        if steps == 0:
            return x, x 

        x_last = x 
        for _ in range(steps + 1): 
            x = self._step(x_last, prob_no_change=prob_no_change, max_change=max_change)

        return x_last, x 
