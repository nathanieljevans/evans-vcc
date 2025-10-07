import torch


class Corruptor: 
    def __init__(self, prob=0.25, steps=3, min_val=0, max_val=32, fast_mode=True, prob_no_change=0.0): 
        self.prob = prob 
        self.steps = steps 
        self.min_val = min_val 
        self.max_val = max_val 
        self.fast_mode = fast_mode
        self.prob_no_change = prob_no_change

    def _step(self, x): 
        # Generate noise directly on the same device as x using torch
        rand = torch.rand(x.shape, device=x.device, dtype=torch.float32)
        noise = torch.zeros_like(x, dtype=torch.long)
        noise[rand < self.prob] = -1
        noise[rand > (1 - self.prob)] = 1
        x = x + noise 
        x = x.clamp(self.min_val, self.max_val) 
        return x 

    def corrupt(self, x, steps=None): 
        if steps is None: 
            steps = self.steps 

        # Store original values for masking
        x_original = x.clone()
        x = x.clone()
        
        if self.fast_mode and steps > 5:
            # Fast approximation: sample cumulative noise directly
            # Each step: -1 (prob), 0 (1-2*prob), +1 (prob)
            # After N steps, cumulative = n_up - n_down where n_up, n_down ~ Binomial(N, prob)
            # This ignores boundary clamping but is much faster for large steps
            n_up = torch.binomial(torch.full(x.shape, steps, device=x.device, dtype=torch.float32), torch.tensor(self.prob, device=x.device, dtype=torch.float32)).long()
            n_down = torch.binomial(torch.full(x.shape, steps, device=x.device, dtype=torch.float32), torch.tensor(self.prob, device=x.device, dtype=torch.float32)).long()
            cumulative_noise = n_up - n_down
            x = x + cumulative_noise
            x = x.clamp(self.min_val, self.max_val)
        else:
            # Exact iterative approach for small steps or when fast_mode is off
            for _ in range(steps): 
                x = self._step(x) 
        
        # Apply prob_no_change mask: keep original values with probability prob_no_change
        if self.prob_no_change > 0:
            # Generate binary mask: True where we keep original values
            no_change_mask = torch.rand(x.shape, device=x.device, dtype=torch.float32) < self.prob_no_change
            # Replace corrupted values with original values where mask is True
            x = torch.where(no_change_mask, x_original, x)
            
        return x 
