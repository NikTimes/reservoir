import torch
import torch.nn as nn 

class reservoir(nn.Module):

    def __init__(self, input_size, reservoir_size, output_size, alpha=1.0, sparcity=0.1, spec_rad=0.9):        
        super().__init__()
        
        self.N     = reservoir_size
        self.alpha = alpha

        # Input weights randomly ranging from [-1, 1]. 
        # Note we also add one to the input size to account for bias term [1;u(n)]
        self.Win = torch.rand(reservoir_size, input_size + 1) * 2 - 1


        # Reservoir weights ----------------------------------------
        
        # This eliminates sparcity% of the values in the reservoir for computation
        W = torch.rand(reservoir_size, reservoir_size) * 2 - 1
        mask  = torch.rand(reservoir_size, reservoir_size) < sparcity
        W[~mask] = 0.0

        # This ensures echo state property (aka reservoir independent of initialization)
        eigenvalues = torch.linalg.eigvals(W).abs()
        W *= spec_rad / eigenvalues.max()
        self.Wres = W

        # -----------------------------------------------------------
        # Output Linear layer 
        self.Wout = None # nn.Linear(1 + input_size + reservoir_size, output_size, bias=True)

    def reservoir_forward(self, u, x=None):

        """
        This function takes a time series and computes the
        echo (memory) of the timeseries for all of T
        """

        T = u.shape[0]
        states = []

        if x is None:
            x = torch.zeros(self.N)
        
        for t in range(T):
            
            # Concatenate bias + current input
            u_t     = u[t]
            concat  = torch.cat([torch.ones(1), u_t])  # [1;u(n)]

            # Reservoir update
            x_tilde = torch.tanh(self.Win @ concat + self.Wres @ x) 
            x       = (1 - self.alpha)*x + self.alpha * x_tilde

            # We save the state [1;u(n);x(n)]
            state   = torch.cat([concat, x.clone()])
            states.append(state)
        
        return torch.stack(states)

    def fit_ridge(self, X, Y_target, Beta):

        """
        We are solving: Wout = YX^T(XX^T + BI)^(-1)
        However to do so we multiply call

        A = (XX^T + BI)^(-1)
        B = YX^T

        And we solve for AW = B and we update W based on that 
        solution.
        """
        with torch.no_grad():
            X_t = X.T                          # [D, T]
            D = X.shape[1]                     # reservoir size
            I = torch.eye(D, device=X.device)  # [D, D]

            # Solve (X^T X + Beta*I) W^T = X^T Y
            W = torch.linalg.solve(X_t @ X + Beta * I, X_t @ Y_target)
            self.Wout = W.T   

    def forward(self, u):
        
        """
        This is not a forward pass per se, here we test
        the reservoirs capability to predict a singular time
        step given all previous timesteps

        returns stack of Y given all previous timesteps
        """
        
        x_states = self.reservoir_forward(u)
        y        = []

        for t in range(u.shape[0]):
            
            y_t    = self.Wout @ x_states[t]
            y.append(y_t)
        
        return torch.stack(y)
    
    




    



